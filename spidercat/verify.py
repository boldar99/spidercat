"""Check single-tree SpiderCat preparations directly from the saved Stim gates.

For w <= t faults, require a detector event or at most w output X errors
modulo complement. This is the no-spread criterion of arXiv:2603.05391,
not the minimum fault weight for an arbitrary observable flip.

The supported circuit has one initial H, CNOTs into fresh wires or parity
checks, and individual Z flag measurements. X on both outputs of a CNOT
equals X on its input control. A Z component can only contribute a global
cat phase error, representable on one qubit. See Appendix B of the paper.
"""

import argparse
import itertools
from pathlib import Path

import networkx as nx
import stim

from spidercat.nonlocal_cut import has_small_nonlocal_cut


def _check_ideal(circuit, n):
    sim = stim.TableauSimulator()
    sim.do(circuit)
    if sim.peek_observable_expectation(stim.PauliString("X" * n)) != 1:
        raise ValueError("Missing X^n stabilizer")
    for i in range(1, n):
        if sim.peek_observable_expectation(stim.PauliString("Z" + "_" * (i - 1) + "Z")) != 1:
            raise ValueError(f"Missing Z0 Z{i} stabilizer")
    if any(sim.current_measurement_record()):
        raise ValueError("Nonzero ideal flag")


def _wire_graph(circuit, n):
    """Each CNOT is a three-port copy junction. A checked parity joins two ports."""
    graph = nx.Graph()
    active = {}
    closed = set()
    measured = []
    checked = set()

    def connect(u, v):
        if u == v or graph.has_edge(u, v):
            raise ValueError("Unsupported loop or parallel wire")
        graph.add_edge(u, v)

    for i, op in enumerate(circuit.flattened()):
        args = op.targets_copy()
        if op.gate_args_copy() or any(a.is_inverted_result_target for a in args):
            raise ValueError("Expected an ideal circuit without inverted measurements")
        if op.name == "DETECTOR":
            if len(args) != 1 or not args[0].is_measurement_record_target:
                raise ValueError("Expected one flag per detector")
            index = len(measured) + args[0].value
            if not 0 <= index < len(measured):
                raise ValueError("Bad measurement reference")
            checked.add(index)
            continue
        if not all(a.is_qubit_target for a in args):
            raise ValueError("Classical controls are unsupported")
        qubits = [a.value for a in args]
        if i == 0 and op.name == "H" and len(qubits) == 1:
            active[qubits[0]] = None
        elif op.name == "CX":
            for control, target in zip(qubits[::2], qubits[1::2], strict=True):
                if control not in active or target in closed:
                    raise ValueError("Unexpected CNOT wiring")
                vertex = len(graph)
                graph.add_node(vertex)
                if active[control] is not None:
                    connect(active[control], vertex)
                active[control] = vertex
                if target in active:
                    connect(active.pop(target), vertex)
                    closed.add(target)
                else:
                    active[target] = vertex
        elif op.name == "M":
            for q in qubits:
                if q not in closed or q in measured:
                    raise ValueError("Measurement is not a parity check")
                measured.append(q)
        else:
            raise ValueError(f"Unsupported instruction {op}")
    if set(active) != set(range(n)) or set(measured) != set(range(n, circuit.num_qubits)):
        raise ValueError("Expected data on 0..n-1 followed by measured flags")
    if checked != set(range(len(measured))):
        raise ValueError("Not every measured flag has a detector")
    return graph, list(active.values())


def _check_small(circuit, n, t):
    """Enumerate Stim fault signatures for the tiny special cases (at most two faults)."""
    noisy = stim.Circuit()
    noisy.append("X_ERROR", range(circuit.num_qubits), 0.001)
    for op in circuit:
        if op.name == "CX":
            args = op.targets_copy()
            for pair in zip(args[::2], args[1::2], strict=True):
                noisy.append("CX", pair)
                noisy.append("DEPOLARIZE2", pair, 0.001)
        elif op.name == "M":
            noisy.append("M", op.targets_copy(), 0.001)
        else:
            noisy.append(op)
            if op.name == "H":
                noisy.append("DEPOLARIZE1", op.targets_copy(), 0.001)
    # Z_i Z_0 fixes a representative of each output mask modulo X^n.
    noisy.append("M", range(n))
    for i in range(1, n):
        noisy.append("OBSERVABLE_INCLUDE", [stim.target_rec(-n), stim.target_rec(i - n)], i - 1)
    signatures = set()
    for op in noisy.detector_error_model():
        if op.type == "error":
            outputs = flags = 0
            for target in op.targets_copy():
                if target.is_logical_observable_id():
                    outputs ^= 1 << target.val
                elif target.is_relative_detector_id():
                    flags ^= 1 << target.val
            signatures.add((outputs, flags))
    for w in range(1, t + 1):
        for faults in itertools.combinations(signatures, w):
            outputs = flags = 0
            for x, d in faults:
                outputs ^= x
                flags ^= d
            if not flags and min(outputs.bit_count(), n - outputs.bit_count()) > w:
                raise ValueError(f"Undetected spread at weight {w}: {faults}")


def _check_cuts(graph, outputs, t):
    # Suppress the initial H split and the data output junctions. Count
    # each removed output as a mark on the remaining edge.
    for v in [0, *outputs]:
        if v not in graph or graph.degree(v) != 2:
            raise ValueError("Cannot reduce the circuit to a marked cubic graph")
        u, w = graph[v]
        if graph.has_edge(u, w):
            raise ValueError("Parallel edges in reduced graph")
        marks = graph[u][v].get("marks", 0) + graph[v][w].get("marks", 0) + int(v != 0)
        graph.remove_node(v)
        graph.add_edge(u, w, marks=marks)

    if not nx.is_connected(graph) or any(d != 3 for _, d in graph.degree):
        raise ValueError("Expected a connected cubic graph")
    if nx.girth(graph) <= t or has_small_nonlocal_cut(graph, t):
        raise ValueError("Cannot certify by local trees alone")
    weights = {(u, v): graph[u][v].get("marks", 0) for u in graph for v in graph[u]}
    if max(weights.values()) > 2:
        raise ValueError("More than two outputs on one edge")
    # Every cut of size <= t has a forest side. A tree of s vertices
    # has boundary s+2. Charge every incident output to that side, even
    # on cut edges. Disconnected forest components add their bounds.
    trees = {frozenset([v]) for v in graph}
    for size in range(1, t - 1):
        if size > 1:
            trees = {s | {v} for s in trees for u in s for v in graph[u] if v not in s}
        for tree in trees:
            touched = sum(weights[u, v] for u in tree for v in graph[u] if u < v or v not in tree)
            if touched > size + 2:
                raise ValueError(f"Local cut bound failed at {sorted(tree)}")


def verify_preparation(circuit: stim.Circuit, n: int, t: int) -> None:
    """Raise ValueError if the circuit does not pass the sufficient checks.

    Failure of a structural check alone is not a counterexample to fault tolerance.
    Input must be an ideal p=1 preparation with data qubits first.
    """
    if not 3 <= n <= circuit.num_qubits or t < 1:
        raise ValueError("Expected 3 <= n <= num_qubits and t >= 1")
    graph, outputs = _wire_graph(circuit, n)
    _check_ideal(circuit, n)
    # Larger w cannot spread since the output weight is folded at n/2.
    effective = min(t, n // 2 - 1)
    if n <= 6 or effective <= 1:
        _check_small(circuit, n, effective)
    else:
        _check_cuts(graph, outputs, effective)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--t", type=int, required=True)
    args = parser.parse_args()
    verify_preparation(stim.Circuit.from_file(args.path), args.n, args.t)
    print(f"Verified no spread through t={args.t} for n={args.n}")
