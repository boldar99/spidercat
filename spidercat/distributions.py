"""Probability results for the postselected graph model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import stim


def _check_limit(value: int | None, name: str) -> None:
    if value is not None and (not isinstance(value, int) or value < 0):
        raise ValueError(f"{name} must be a nonnegative integer.")


@dataclass(frozen=True)
class WeightDistribution:
    """Joint masses by folded weight, optionally ending in a pooled tail."""

    joint_probabilities: np.ndarray
    threshold: int | None

    @property
    def acceptance_probability(self) -> float:
        return float(self.joint_probabilities.sum())

    @property
    def conditional_probabilities(self) -> np.ndarray:
        if self.acceptance_probability == 0:
            raise ValueError("Cannot condition on zero acceptance probability.")
        return self.joint_probabilities / self.acceptance_probability

    def probability_above(self, t: int) -> float:
        """Return P(b > t | accepted), summing the small tail directly."""
        _check_limit(t, "t")
        if self.threshold is not None and t > self.threshold:
            raise ValueError("Cannot split the pooled tail above the stored threshold.")
        return float(self.conditional_probabilities[t + 1 :].sum())


@dataclass(frozen=True)
class BoundaryDistribution:
    """Joint mass P(all detectors clear, boundary mask = m) indexed by m.

    Bit i names mark_nodes[i]. Entry zero includes every accepted identity
    pattern. Complementary masks share a single representative.
    """

    mark_nodes: tuple[int, ...]
    joint_probabilities: np.ndarray

    @property
    def omitted_probability(self) -> float:
        return 0.0

    @property
    def acceptance_probability(self) -> float:
        return float(self.joint_probabilities.sum())

    @property
    def conditional_probabilities(self) -> np.ndarray:
        """Boundary distribution conditioned on all local detectors clearing."""
        acceptance = self.acceptance_probability
        if acceptance == 0:
            raise ValueError("Cannot condition on zero acceptance probability.")
        return self.joint_probabilities / acceptance

    def to_independent_stim_dem(self) -> stim.DetectorErrorModel:
        """Approximate the accepted distribution by independent error instructions.

        Each nonzero mask gets its conditional probability. Stim can then fire
        several masks together, whereas the exact table is categorical. Keep
        acceptance_probability separately when composing several spiders.
        """
        return independent_dem(len(self.mark_nodes), enumerate(self.conditional_probabilities))


@dataclass(frozen=True)
class SparseBoundaryDistribution:
    """Selected folded classes. All conditional masses use the full acceptance."""

    mark_nodes: tuple[int, ...]
    joint_probabilities: dict[int, float]
    acceptance_probability: float
    omitted_joint_probability: float

    @property
    def conditional_probabilities(self) -> dict[int, float]:
        if not self.acceptance_probability:
            raise ValueError("Cannot condition on zero acceptance probability.")
        return {
            mask: p / self.acceptance_probability for mask, p in self.joint_probabilities.items()
        }

    @property
    def omitted_probability(self) -> float:
        if not self.acceptance_probability:
            raise ValueError("Cannot condition on zero acceptance probability.")
        return self.omitted_joint_probability / self.acceptance_probability

    def to_independent_stim_dem(self) -> stim.DetectorErrorModel:
        """Approximate only the retained nonidentity classes as independent events."""
        return independent_dem(len(self.mark_nodes), self.conditional_probabilities.items())


def independent_dem(n: int, events: Iterable[tuple[int, float]]) -> stim.DetectorErrorModel:
    """Export one independent Stim instruction per nonzero class."""
    dem = stim.DetectorErrorModel()
    for mask, p in events:
        if mask and p:
            targets = [
                stim.target_logical_observable_id(i)
                for i in range(mask.bit_length())
                if mask >> i & 1
            ]
            dem.append("error", float(p), targets)
    if dem.num_observables < n:
        dem.append("logical_observable", [], [stim.target_logical_observable_id(n - 1)])
    return dem
