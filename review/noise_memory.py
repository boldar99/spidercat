"""Print a CSV of planned factor sizes for archived p1 Z-readout circuits.

Run with 'python -m review.noise_memory' at the repository root. Add --evaluate
to evaluate the cases within the default guards and cross-check the small ones.
"""

import argparse
import csv
import re
import sys

import numpy as np

from spidercat import match_circuit
from spidercat.simulate import SimulationInfo
from spidercat.utils import get_assets_dir


def evaluate(matched, t, dense_bytes, threshold_bytes):
    """Check each feasible threshold sum against the available references."""
    kernel = matched.kernel
    if threshold_bytes > 64 << 20:
        return ["", "", "", ""]
    result = kernel.weight_distribution(matched.rates, threshold=t)
    acceptance = result.acceptance_probability
    failure = result.probability_above(t)
    dense_check = stim_check = ""
    if dense_bytes <= 8 << 22:
        dense = kernel.evaluate(matched.rates)
        tail = sum(
            p for mask, p in enumerate(dense.conditional_probabilities) if mask.bit_count() > t
        )
        np.testing.assert_allclose(
            [acceptance, failure], [dense.acceptance_probability, tail], rtol=1e-11
        )
        dense_check = "pass"
        if matched.stim_dem.num_detectors + len(matched.wires) - 1 <= 21:
            reference = matched.reference_distribution()
            np.testing.assert_allclose(
                dense.joint_probabilities, reference.joint_probabilities, rtol=1e-11
            )
            stim_check = "pass"
    return [acceptance, failure, dense_check, stim_check]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "n",
            "t",
            "status",
            "edges",
            "detectors",
            "dense_factor_bytes",
            "weight_factor_bytes",
            "threshold_factor_bytes",
            "fixed_mask_factor_bytes",
            "acceptance",
            "conditional_failure",
            "dense_check",
            "stim_check",
        ]
    )
    layouts = []
    for path in (get_assets_dir() / "circuits").glob("cat_state_t*_n*_p1.stim"):
        match = re.fullmatch(r"cat_state_t(\d+)_n(\d+)_p1.stim", path.name)
        if match:
            layouts.append(tuple(map(int, match.groups())))

    for t, n in sorted(layouts):
        info = SimulationInfo.init("spider-cat", n, t, 0.001, 1, "Z")
        try:
            matched = match_circuit(info)
        except ValueError as error:
            writer.writerow([n, t, str(error)] + [""] * 10)
            continue
        kernel = matched.kernel
        dense_bytes = kernel.dense_factor_bytes()
        threshold_bytes = kernel.factor_bytes(t)
        checks = evaluate(matched, t, dense_bytes, threshold_bytes) if args.evaluate else [""] * 4
        writer.writerow(
            [
                n,
                t,
                "matched",
                kernel.dem.num_edges,
                kernel.dem.num_detectors,
                dense_bytes,
                kernel.factor_bytes(),
                threshold_bytes,
                kernel.factor_bytes(fixed_mask=True),
                *checks,
            ]
        )


if __name__ == "__main__":
    main()
