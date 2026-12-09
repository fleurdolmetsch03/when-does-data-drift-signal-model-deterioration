# Maximum Mean Discrepancy (MMD) with an RBF kernel.
#
# Method: Gretton, Borgwardt, Rasch, Schoelkopf & Smola (2012), "A Kernel
# Two-Sample Test", JMLR 13.
# OWN PYTHON RE-IMPLEMENTATION, not a copy. The authors' reference code
# (https://www.gatsby.ucl.ac.uk/~gretton/mmd/mmd.htm, mmdCode.zip, files
# dated 07/12/08: rbf_dot.m, mmdTestBoot.m, mmdTestGamma.m) is MATLAB and
# comes without a license, so it cannot be reused. The steps below follow
# those files so that the details match:
#   - kernel (rbf_dot.m): k(x, y) = exp(-||x - y||^2 / (2 sigma^2));
#   - bandwidth (median heuristic, both test files): sigma =
#     sqrt(0.5 * median of the positive squared pairwise distances among the
#     first 100 rows of the aggregated sample [X; Y]). With the reference
#     window passed as X, these are reference rows only;
#   - statistic: m * MMD_b, the biased (V-statistic) estimate times the
#     sample size m = 1/m * sum(K + L - KL - KL').
#
# Only the statistic is computed. The reference code's null approximations
# (permutation, Gamma) are not needed here: the alarm threshold is
# calibrated empirically on no-drift data (04_calibration/).
#
# Requires equal sample sizes (as the reference code). Input: two numeric
# representation arrays (m, d). Distances are taken on the values as given,
# so features on large scales dominate unless the representation is
# standardised.

import numpy as np


def median_heuristic_sigma(X, Y):
    Z = np.concatenate([X, Y], axis=0)
    Zmed = Z[:100] if len(Z) > 100 else Z
    G = (Zmed * Zmed).sum(1)
    dists = G[:, None] + G[None, :] - 2 * Zmed @ Zmed.T
    dists = np.triu(dists, k=1)  # = dists - tril(dists) in the reference code
    return float(np.sqrt(0.5 * np.median(dists[dists > 0])))


def rbf_dot(patterns1, patterns2, sig):
    G = (patterns1 * patterns1).sum(1)
    H = (patterns2 * patterns2).sum(1)
    D = G[:, None] + H[None, :] - 2 * patterns1 @ patterns2.T
    return np.exp(-D / 2 / sig ** 2)


def mmd_test(X, Y):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.shape[0] != Y.shape[0]:
        raise ValueError("The reference implementation requires equal sample sizes.")
    m = X.shape[0]

    sig = median_heuristic_sigma(X, Y)
    K = rbf_dot(X, X, sig)
    L = rbf_dot(Y, Y, sig)
    KL = rbf_dot(X, Y, sig)

    # statistic m * MMD_b
    test_stat = float(1 / m * np.sum(K + L - KL - KL.T))
    return {"statistic": test_stat, "sigma": sig}
