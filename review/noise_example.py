"""Run the comparison in chapter 5 with 'python -m review.noise_example'."""

from itertools import islice

import numpy as np

from spidercat import (
    compute_boundary_fault_table,
    match_circuit,
    simulate_circuit,
    simulate_dem,
)
from spidercat.simulate import SimulationInfo


def main():
    n, t, p = 12, 2, 0.001
    info = SimulationInfo.init("spider-cat", n, t, p, 1, "Z")
    matched = match_circuit(info)
    kernel, rates = matched.kernel, matched.rates
    dem = kernel.dem
    print("Wire for each mark", matched.wires)
    print(
        "Atomic edges, detectors, kernel dimension",
        dem.num_edges,
        dem.num_detectors,
        kernel.dimension,
    )

    # Independent checks on a spider small enough for both dense tables.
    reference = matched.reference_distribution()
    full = kernel.evaluate(rates)
    np.testing.assert_allclose(full.joint_probabilities, reference.joint_probabilities, rtol=1e-12)
    print("Acceptance", full.acceptance_probability)
    print("First raw support and output pairs", list(islice(kernel.iter_faults(), 4)))

    # Weight-only queries.
    hist = kernel.weight_distribution(rates)
    tail = kernel.weight_distribution(rates, threshold=t)
    print("Conditional weight histogram", hist.conditional_probabilities)
    print("Conditional failure", tail.probability_above(t))
    print(
        "Largest dense and threshold arrays in bytes",
        kernel.dense_factor_bytes(),
        kernel.factor_bytes(t),
    )

    # Exact boundary selection and a truncated atomic expansion.
    selected = kernel.evaluate(rates, max_boundary_weight=t)
    pair = kernel.evaluate(rates, masks=[0b11])
    partial = kernel.evaluate(rates, max_fault_weight=t)
    np.testing.assert_allclose(selected.omitted_probability, hist.probability_above(t), rtol=1e-12)
    print("Conditional probability of class 3", pair.conditional_probabilities[3])
    print("Omitted by boundary limit", selected.omitted_probability)
    print("Omitted by atomic limit", partial.omitted_probability)

    # A cheap independent model and a separate combinatorial score.
    for excess in (None, 0):
        plan = kernel.irreducible_faults(max_excess_fault_weight=excess)
        model = plan.evaluate(rates)
        print(
            "Excess limit, supports, classes, positive rates",
            excess,
            plan.num_supports,
            plan.num_classes,
            model.to_independent_stim_dem().num_errors,
        )
    table = compute_boundary_fault_table(dem.G_exp, dem.F_exp, L=3, root=dem.root)
    print("Weighted counts for unit multiplicities")
    print(table.evaluate_polynomial_matrix(np.ones(dem.num_edges, dtype=int)))

    # Small batches resolve b > 0 more readily than the rare failure b > t.
    options = {"shots": 100_000, "threshold": 0, "seed": 23}
    for name, result in [
        ("circuit", simulate_circuit(info, **options)),
        ("graph", simulate_dem(dem, rates, **options)),
    ]:
        print(name, result.shots, result.accepted, result.failures, result.failure_probability)
    rows = kernel.sample_accepted(rates, shots=100_000, seed=23)
    print("Direct accepted draws, nonidentity rows", len(rows), int(rows.any(axis=1).sum()))


if __name__ == "__main__":
    main()
