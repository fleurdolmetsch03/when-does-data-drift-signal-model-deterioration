# Chi-squared test on class counts (discrete data, e.g. BBSDh predictions).
#
# Source: Rabanser, Guennemann & Lipton (2019), "Failing Loudly", NeurIPS.
# Code: https://github.com/steverab/failing-loudly, commit 42afd11,
# shift_tester.py L33-64, ShiftTester.test_chi2_shift.
#
# What it does: count how often each class 0..nb_classes-1 occurs in the
# reference (X_tr) and test (X_te) window, and test the 2 x nb_classes
# contingency table with scipy.stats.chi2_contingency (default arguments;
# for 2 classes this includes Yates' continuity correction).
#
# Original fallback (kept; how often it
# occurs is recorded via the returned flag): if a class has count 0 in either window, the
# original does NOT run a test - it returns a p-value drawn uniformly from
# [0, 1] (L51-58). The comment there mentions a standard chi-squared test,
# but that code is commented out.
#
# Changes from the original, all marked "CHANGED" below:
#   - plain function instead of a ShiftTester method;
#   - the uniform draw uses a seeded numpy Generator (argument rng) instead
#     of Python's unseeded `random`, so results are reproducible;
#   - also returns the chi-squared statistic (computed but discarded in the
#     original; NaN when the fallback is used) and a flag saying whether the
#     fallback was used.
# Input values must be integer class labels 0..nb_classes-1.
#
# Original license:
#
# MIT License
#
# Copyright (c) 2019 Stephan Rabanser
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np
from scipy.stats import chi2_contingency


def test_chi2_shift(X_tr, X_te, nb_classes, rng):  # CHANGED: function; rng = numpy Generator

    # Calculate observed and expected counts
    freq_exp = np.zeros(nb_classes)
    freq_obs = np.zeros(nb_classes)

    unique_tr, counts_tr = np.unique(X_tr, return_counts=True)
    total_counts_tr = np.sum(counts_tr)
    unique_te, counts_te = np.unique(X_te, return_counts=True)
    total_counts_te = np.sum(counts_te)

    for i in range(len(unique_tr)):
        val = counts_tr[i]
        freq_exp[unique_tr[i]] = val

    for i in range(len(unique_te)):
        freq_obs[unique_te[i]] = counts_te[i]

    chi2_stat = np.nan  # CHANGED
    fallback_used = False  # CHANGED

    if np.amin(freq_exp) == 0 or np.amin(freq_obs) == 0:
        # The chi-squared test using contingency tables is not well defined if zero-element classes exist, which
        # might happen in the low-sample regime. In this case, we calculate the standard chi-squared test.
        #for i in range(len(unique_tr)):
        #    val = counts_tr[i] / total_counts_tr * total_counts_te
        #    freq_exp[unique_tr[i]] = val
        #_, p_val = chisquare(freq_obs, f_exp=freq_exp)
        p_val = rng.uniform(0, 1)  # CHANGED: seeded numpy Generator instead of random.uniform(0, 1)
        fallback_used = True  # CHANGED
    else:
        # In almost all cases, we resort to obtaining a p-value from the chi-squared test's contingency table.
        freq_conc = np.array([freq_exp, freq_obs])
        chi2_stat, p_val, _, _ = chi2_contingency(freq_conc)  # CHANGED: keep the statistic (was `_`)

    return p_val, chi2_stat, fallback_used  # CHANGED: statistic and fallback flag added
