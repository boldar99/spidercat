import unittest
from dataclasses import replace

import numpy as np

from spidercat import match_circuit, simulate_circuit, simulate_dem
from spidercat.simulate import SimulationInfo


class CircuitMatchTests(unittest.TestCase):
    def test_stim_recurrence_and_mark_order(self):
        for n, t in [(3, 5), (4, 1), (6, 2), (12, 1), (7, 2), (10, 3), (12, 2)]:
            info = SimulationInfo.init("spider-cat", n, t, 0.001, 1, "Z")
            matched = match_circuit(info)
            reference = matched.reference_distribution()
            dense = matched.kernel.evaluate(matched.rates)
            np.testing.assert_allclose(
                dense.joint_probabilities, reference.joint_probabilities, rtol=1e-12, atol=1e-24
            )
            expected = sum(
                p
                for mask, p in enumerate(reference.conditional_probabilities)
                if mask.bit_count() > t
            )
            actual = matched.kernel.failure_probability(matched.rates, threshold=t)
            if expected:
                self.assertAlmostEqual(actual / expected, 1)
            else:
                self.assertEqual(actual, 0)
            with self.assertRaisesRegex(ValueError, "max_state_bits"):
                matched.reference_distribution(max_state_bits=1)

    def test_both_samplers_at_resolvable_noise(self):
        info = SimulationInfo.init("spider-cat", 7, 2, 0.02, 1, "Z")
        matched = match_circuit(info)
        exact = matched.kernel.weight_distribution(matched.rates)
        for result in [
            simulate_circuit(info, shots=100_000, threshold=0, seed=51),
            simulate_dem(matched.kernel.dem, matched.rates, shots=100_000, seed=12),
        ]:
            self.assertAlmostEqual(
                result.acceptance_probability, exact.acceptance_probability, delta=0.01
            )
            self.assertAlmostEqual(
                result.failure_probability, exact.probability_above(0), delta=0.005
            )

    def test_unsupported_basis(self):
        info = SimulationInfo.init("spider-cat", 7, 2, 0, 1, "Z")
        with self.assertRaisesRegex(ValueError, "Z readout"):
            match_circuit(replace(info, basis="X"))
