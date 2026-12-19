"""Match the noise of a Z-readout SpiderCat circuit to graph-edge probabilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import stim

from spidercat.detector_kernel import DetectorKernel, compute_detector_kernel
from spidercat.distributions import BoundaryDistribution
from spidercat.fault_analysis import build_graph_dem, fold_mask

if TYPE_CHECKING:
    from spidercat.simulate import SimulationInfo


def _cnot_graph(circuit: stim.Circuit, n: int):
    """Follow each live wire until it becomes an output or closes a flag cycle."""
    graph = nx.Graph()
    tree = nx.Graph()
    last_gate = {}
    flag_edges = {}
    measurements = []
    detectors = []

    for op in circuit.without_noise().flattened():
        targets = op.targets_copy()
        if op.name == "CX":
            for control, target in zip(targets[::2], targets[1::2], strict=True):
                if not control.is_qubit_target or not target.is_qubit_target:
                    raise ValueError("Expected a two-qubit CNOT.")
                a, b = control.value, target.value
                vertex = len(graph)
                graph.add_node(vertex)
                tree.add_node(vertex)
                if (vertex and a not in last_gate) or b in flag_edges:
                    raise ValueError("Expected one fanout without reuse of completed flags.")
                if a in last_gate:
                    graph.add_edge(last_gate[a], vertex)
                    tree.add_edge(last_gate[a], vertex)
                last_gate[a] = vertex
                if b not in last_gate:
                    # A new flag can also act as a control before it closes.
                    last_gate[b] = vertex
                elif b < n:
                    raise ValueError("A data target must be fresh.")
                else:
                    previous = last_gate.pop(b)
                    if graph.has_edge(previous, vertex):
                        raise ValueError("Parallel flag edges require a multigraph.")
                    flag_edges[b] = (previous, vertex)
                    graph.add_edge(previous, vertex)
        elif op.name == "M":
            measurements.extend(t.value for t in targets)
        elif op.name == "DETECTOR":
            if len(targets) != 1 or not targets[0].is_measurement_record_target:
                raise ValueError("Expected one measurement per detector.")
            detectors.append(measurements[targets[0].value])
        elif op.name not in {"H", "R", "TICK", "QUBIT_COORDS"}:
            raise ValueError(f"Unsupported preparation instruction {op.name}.")

    if (
        sorted(flag_edges) != sorted(detectors)
        or sorted(last_gate) != list(range(n))
        or measurements[-n:] != list(range(n))
        or sorted(measurements[:-n]) != sorted(flag_edges)
    ):
        raise ValueError("Expected flags followed by distinct data outputs in wire order.")

    wire = {}
    for qubit, vertex in last_gate.items():
        # When both outputs leave the same final gate, add a leaf so each
        # mark still names one leg. Its effect duplicates a boundary fault.
        if vertex in wire:
            leaf = len(graph)
            graph.add_edge(vertex, leaf)
            tree.add_edge(vertex, leaf)
            vertex = leaf
        wire[vertex] = qubit
    nx.set_node_attributes(graph, {v: True for v in wire}, "is_mark")
    dem = build_graph_dem(graph, tree, root=0)
    detector_id = {flag_edges[q]: i for i, q in enumerate(detectors)}
    flags = tuple(detector_id[dem.edges[i]] for i in dem.non_tree_edge_indices)
    return dem, tuple(wire[v] for v in dem.mark_nodes), flags


def _permute(mask: int, destinations: tuple[int, ...]) -> int:
    return sum(1 << j for i, j in enumerate(destinations) if (mask >> i) & 1)


def _events(model: stim.DetectorErrorModel):
    for instruction in model.flattened():
        if instruction.type != "error":
            continue
        detectors = observables = 0
        for target in instruction.targets_copy():
            if target.is_relative_detector_id():
                detectors ^= 1 << target.val
            elif target.is_logical_observable_id():
                observables ^= 1 << target.val
            else:
                raise ValueError("Expected an undecomposed Stim error instruction.")
        yield detectors, observables, instruction.args_copy()[0]


@dataclass(frozen=True)
class MatchedCircuit:
    """The two representations share an acceptance and folded-output law.

    wires[i] is the data wire for bit i of a graph mask. The Stim observables
    are in wire order, each XORed with the last data measurement.
    """

    kernel: DetectorKernel
    rates: np.ndarray
    wires: tuple[int, ...]
    stim_dem: stim.DetectorErrorModel

    def reference_distribution(self, *, max_state_bits: int = 21) -> BoundaryDistribution:
        """Independent small-case check by propagating every Stim DEM state."""
        n = len(self.wires)
        bits = self.stim_dem.num_detectors + n - 1
        if bits > max_state_bits:
            raise ValueError(
                f"Reference requires {bits} bits, exceeding max_state_bits={max_state_bits}."
            )
        index = np.arange(1 << bits)
        mass = np.zeros(len(index))
        mass[0] = 1
        for detectors, outputs, p in _events(self.stim_dem):
            flip = (detectors << (n - 1)) | outputs
            mass = (1 - p) * mass + p * mass[index ^ flip]

        # The first block has all detectors clear. Choose the orientation
        # with the final wire clear, permute to marks and fold as usual.
        marks = tuple(self.wires.index(i) for i in range(n))
        joint = np.zeros(1 << n)
        for mask, p in enumerate(mass[: 1 << (n - 1)]):
            joint[fold_mask(_permute(mask, marks), n)] += p
        return BoundaryDistribution(self.kernel.dem.mark_nodes, joint)


def match_circuit(info: SimulationInfo) -> MatchedCircuit:
    """Match every Stim event by detector and relative output signature.

    Assumes one cat fanout, fresh data targets and two target uses per flag.
    Reject unmatched signatures instead of silently approximating the noise.
    """
    if info.basis != "Z" or info.n < 2:
        raise ValueError("Expected Z readout on at least two data wires.")
    n = info.n
    dem, wires, flags = _cnot_graph(info.circuit, n)
    noisy = info.circuit.copy()
    for i in range(n - 1):
        noisy.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - n), stim.target_rec(-1)], i)
    model = noisy.detector_error_model(approximate_disjoint_errors=False)
    if model.num_detectors != dem.num_detectors or model.num_observables != n - 1:
        raise ValueError("Stim and graph readout widths disagree.")

    edges = {}
    for i, (detectors, outputs) in enumerate(
        zip(dem.det_masks, dem.unfolded_obs_masks, strict=True)
    ):
        wire_mask = _permute(outputs, wires)
        if wire_mask >> (n - 1):
            wire_mask ^= (1 << n) - 1
        edges.setdefault((_permute(detectors, flags), wire_mask), i)

    rates = np.zeros(dem.num_edges)
    for detectors, outputs, p in _events(model):
        if (detectors, outputs) not in edges:
            raise ValueError(f"No graph edge for detectors {detectors:#x}, outputs {outputs:#x}.")
        i = edges[detectors, outputs]
        # Several independent events with identical signatures combine by XOR.
        rates[i] = rates[i] * (1 - p) + (1 - rates[i]) * p
    return MatchedCircuit(compute_detector_kernel(dem), rates, wires, model)
