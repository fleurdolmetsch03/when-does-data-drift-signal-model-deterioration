# IBDD (Image-Based Drift Detector): mean squared deviation between the
# reference window and the test window, compared with the deviations that
# permutations of the reference window produce against itself.
#
# Method: Souza, Parmezan, Chowdhury & Mueen (2021), "Efficient unsupervised
# drift detector for fast and high-dimensional data streams", Knowledge and
# Information Systems (source as cited in the DFKI code). Evaluated as one of the three
# recommended detectors by Lukats et al. (2025, p. 1, 18).
# Code: re-implementation by Lukats et al., DFKI-NI/unsupervised-concept-drift-detection,
# commit bc66d2c (29 Aug 2024), detectors/ibdd.py, class
# ImageBasedDriftDetector, _calculate_mean_squared_deviation /
# _calculate_initial_thresholds / _detect_drift (BSD 3-Clause, see
# LICENSES/DFKI_BSD-3-Clause.txt). Only the detection step is copied.
# Changes from the original, all marked "CHANGED" below:
#   - plain function of two windows instead of the streaming class: the
#     windows come from the pipeline (reference = 500 rows, test = 500 rows)
#     instead of the class's own buffers (n_samples = 300), so that every
#     detector sees the same windows;
#   - the null deviations come from the n_permutations = 20 permutations of
#     the reference window, as in _calculate_initial_thresholds; the later
#     adaptive threshold updates of the streaming class (_update_thresholds,
#     threshold moves after an alarm) are left out, because every window is
#     tested against the fixed reference window;
#   - returns a score instead of the decision. The original alarms when the
#     deviation leaves mean +- 2 std of the null deviations (upper OR lower
#     threshold, i.e. two-sided). The score is the same quantity in units of
#     that rule: |deviation - mean| / std. The factor 2 is replaced by the
#     pipeline's common calibrated threshold on this score;
#   - seed passed in explicitly (pipeline seed scheme).
#
# Original license: Copyright (c) 2023, Deutsches Forschungszentrum fuer
# Kuenstliche Intelligenz GmbH. All rights reserved. Redistributed under the
# BSD 3-Clause License; full text with conditions and disclaimer in
# LICENSES/DFKI_BSD-3-Clause.txt.

import numpy as np

N_PERMUTATIONS = 20  # default of the original class


def _mean_squared_deviation(reference_data, other_data):
    # _calculate_mean_squared_deviation (row i of the reference vs. row i of the other window)
    if reference_data.shape != other_data.shape:
        raise ValueError(
            f"Shapes of compared data windows do not match: {reference_data.shape} != {other_data.shape}"
        )
    summands = (reference_data - other_data) ** 2
    return float(np.mean(summands))


def ibdd_score(reference, test, seed, n_permutations=N_PERMUTATIONS):  # CHANGED: function of two windows
    """Two-sided standardised deviation |MSD(ref, test) - mean_perm| / std_perm (larger = more drift)."""
    reference = np.asarray(reference, dtype=float)
    test = np.asarray(test, dtype=float)
    rng = np.random.default_rng(seed)  # CHANGED: seed from the pipeline

    # _calculate_initial_thresholds: deviations of permuted reference data
    indices = np.arange(len(reference))
    null_deviations = []
    for _ in range(n_permutations):
        rng.shuffle(indices)
        null_deviations.append(_mean_squared_deviation(reference, reference[indices]))
    null_deviations = np.asarray(null_deviations)

    deviation = _mean_squared_deviation(reference, test)
    # CHANGED: score instead of `deviation >= mean + 2 std or deviation <= mean - 2 std`
    spread = float(np.std(null_deviations))
    return float(abs(deviation - np.mean(null_deviations)) / max(spread, 1e-12))
