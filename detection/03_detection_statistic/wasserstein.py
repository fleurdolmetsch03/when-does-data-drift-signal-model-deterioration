# Wasserstein-1 distance ("earth mover's distance") between reference and
# test window.
#
# Source: SciPy (BSD-3 license), installed scipy==1.17.0, used unchanged
# through its public API: scipy.stats.wasserstein_distance(u_values,
# v_values), the distance between two 1-D samples.
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html
#
# Settings:
#   - one 1-D distance per feature (column), summarised by the
#     maximum over features. The summary step is our own choice (SciPy only
#     provides the per-feature distance); it mirrors the KS detector, which
#     takes the smallest per-feature p-value;
#   - distances are computed on the values as given, so they carry the
#     units of the representation. Whether a representation is standardised
#     first is decided in the pipeline (detectors.py).
#
# This is a distance, not a test: there is no p-value. Its alarm threshold
# is calibrated empirically (04_calibration/empirical_threshold.py).
#
# Input: two numeric representation arrays (n_ref, d) and (n_test, d).
# Returns a dict with the per-feature distances and their maximum.

import numpy as np
from scipy.stats import wasserstein_distance


def wasserstein_test(X, Y):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    per_feature = np.array([wasserstein_distance(X[:, j], Y[:, j]) for j in range(X.shape[1])])
    result = {
        "per_feature": per_feature,
        "statistic": float(per_feature.max()),
    }
    return result
