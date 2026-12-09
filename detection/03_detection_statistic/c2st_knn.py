# Classifier two-sample test (C2ST) with a k-nearest-neighbour classifier.
#
# Method: Lopez-Paz & Oquab (2017), "Revisiting Classifier Two-Sample Tests",
# ICLR (arXiv:1610.06545).
# OWN PYTHON RE-IMPLEMENTATION, not a copy. The
# authors' reference code (https://github.com/lopezpaz/classifier_tests,
# commit 78ed0fd, code/common/knn.lua) is written in Lua/Torch7 and the
# repository has no license, so its code cannot be reused. The steps below
# follow knn.lua so that the details match the authors' experiments:
#   1. stack reference (label 0) and test (label 1) samples, shuffle, and
#      split: the first floor(n * p_tr) rows train, the rest test (p_tr = 0.5);
#   2. k = sqrt(n_train) nearest training neighbours (squared Euclidean
#      distance) of every test point; predict "test" (1) if more than
#      ceil(k / 2) of them are labelled 1 - exactly the rule in knn.lua,
#      where k is used unrounded for the threshold and truncated to an
#      integer for the number of neighbours;
#   3. statistic = accuracy on the held-out half;
#   4. p-value = 1 - Phi(accuracy; mean 0.5, sd sqrt(0.25 / n_test)), the
#      one-sided normal approximation to the null distribution of the
#      accuracy (chance level), as in knn.lua and the paper.
#
# Input: two representation arrays (n_ref, d) and (n_test, d) with numeric
# values (any representation in this project except bbsdh).
# Randomness: the shuffle/split uses numpy's Generator with random_state.
# Returns (accuracy, p_value).

import numpy as np
from scipy.stats import norm


def make_dataset(p, q, rng, p_tr=0.5):
    x = np.concatenate([p, q], axis=0)
    y = np.concatenate([np.zeros(len(p)), np.ones(len(q))])
    n = len(x)
    perm = rng.permutation(n)
    x, y = x[perm], y[perm]
    n_tr = int(np.floor(n * p_tr))
    return x[:n_tr], y[:n_tr], x[n_tr:], y[n_tr:]


def knn_test(p, q, random_state, p_tr=0.5):
    rng = np.random.default_rng(random_state)
    x_tr, y_tr, x_te, y_te = make_dataset(np.asarray(p, float), np.asarray(q, float), rng, p_tr)

    k = np.sqrt(len(x_tr))
    t = np.ceil(k / 2)

    # squared Euclidean distances, test points x training points
    dist = (
        (x_te ** 2).sum(1)[:, None]
        + (x_tr ** 2).sum(1)[None, :]
        - 2 * x_te @ x_tr.T
    )
    neighbours = np.argsort(dist, axis=1, kind="stable")[:, : int(k)]
    p_te = (y_tr[neighbours].sum(axis=1) > t).astype(float)

    accuracy = float((p_te == y_te).mean())
    p_value = float(1.0 - norm.cdf(accuracy, 0.5, np.sqrt(0.25 / len(x_te))))
    return accuracy, p_value
