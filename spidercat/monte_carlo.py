"""Batch Monte Carlo with the same postselection statistics for circuits and DEMs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from spidercat.fault_analysis import EdgeProbabilities, GraphDEM

if TYPE_CHECKING:
    from spidercat.simulate import SimulationInfo


@dataclass(frozen=True)
class SimulationResult:
    """Accepted counts by folded weight, or by parity for X readout."""

    shots: int
    accepted: int
    weight_counts: dict[int, int]
    threshold: int

    @property
    def failures(self) -> int:
        return sum(count for b, count in self.weight_counts.items() if b > self.threshold)

    @property
    def acceptance_probability(self) -> float:
        return self.accepted / self.shots

    @property
    def failure_probability(self) -> float | None:
        """The conditional estimate is undefined if every shot was rejected."""
        return self.failures / self.accepted if self.accepted else None


def _validate(shots: int, batch_size: int, threshold: int) -> None:
    if not isinstance(shots, int) or shots <= 0:
        raise ValueError("shots must be a positive integer.")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if not isinstance(threshold, int) or threshold < 0:
        raise ValueError("threshold must be a nonnegative integer.")


def simulate_circuit(
    info: SimulationInfo,
    *,
    shots: int,
    batch_size: int = 250_000,
    threshold: int | None = None,
    seed: int | None = None,
) -> SimulationResult:
    """Run exactly shots fresh trials, independently of archived sample counts.

    The default counts b > info.t for Z readout and odd parity for X readout.
    """
    from spidercat.simulate import run_simulation

    if threshold is None:
        threshold = info.t if info.basis == "Z" else 0
    _validate(shots, batch_size, threshold)
    _, accepted, counts = run_simulation(info.with_samples(shots), batch_size=batch_size, seed=seed)
    return SimulationResult(shots, accepted, counts, threshold)


def simulate_dem(
    dem: GraphDEM,
    probabilities: EdgeProbabilities = 0.001,
    *,
    shots: int,
    batch_size: int = 250_000,
    threshold: int = 0,
    seed: int | None = None,
) -> SimulationResult:
    """Sample independent edges, reject detector hits and fold the final XOR.

    The graph does not specify a correction threshold. Pass threshold=t for
    the cat failure rate. Zero counts any nonidentity accepted error.
    """
    _validate(shots, batch_size, threshold)
    sampler = dem.to_stim_dem(probabilities).compile_sampler(seed=seed)
    counts = np.zeros(dem.num_qubits // 2 + 1, dtype=np.int64)
    for start in range(0, shots, batch_size):
        detectors, outputs, _ = sampler.sample(min(batch_size, shots - start))
        weight = outputs[~detectors.any(axis=1)].sum(axis=1)
        # Stim can omit trailing zero-rate observables. Always fold against n.
        folded = np.minimum(weight, dem.num_qubits - weight)
        counts += np.bincount(folded, minlength=len(counts))
    histogram = {i: int(x) for i, x in enumerate(counts) if x}
    return SimulationResult(shots, int(counts.sum()), histogram, threshold)
