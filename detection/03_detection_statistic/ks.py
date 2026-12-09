# Feature-wise two-sample Kolmogorov-Smirnov test.
#
# Source: Rabanser, Guennemann & Lipton (2019), "Failing Loudly: An Empirical
# Study of Methods for Detecting Dataset Shift", NeurIPS.
# Code: https://github.com/steverab/failing-loudly, commit 42afd11
# (5 Apr 2020), shift_tester.py, ShiftTester.one_dimensional_test, L70-94.
#
# Only the KS branch is copied. Changes from the original, all marked
# "CHANGED" below:
#   - method of ShiftTester -> plain function (no self.ot switch);
#   - the Anderson-Darling branch (AD) is left out;
#   - the KS statistic of each feature (t_val) is collected and returned as
#     a third value. The original computes it but discards it. The p-value
#     logic is unchanged.
# The original imports scipy.stats.ks_2samp with default arguments; it runs
# here on the installed scipy instead of the original scipy 1.4.1.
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
from scipy.stats import ks_2samp


def one_dimensional_test(X_tr, X_te):  # CHANGED: function instead of ShiftTester method
    p_vals = []
    t_vals = []  # CHANGED: also keep the KS statistic per feature

    # For each dimension we conduct a separate KS test
    for i in range(X_tr.shape[1]):
        feature_tr = X_tr[:, i]
        feature_te = X_te[:, i]

        t_val, p_val = None, None

        # Compute KS statistic and p-value
        t_val, p_val = ks_2samp(feature_tr, feature_te)

        p_vals.append(p_val)
        t_vals.append(t_val)  # CHANGED

    # Apply the Bonferroni correction to bound the family-wise error rate. This can be done by picking the minimum
    # p-value from all individual tests.
    p_vals = np.array(p_vals)
    p_val = min(np.min(p_vals), 1.0)

    return p_val, p_vals, np.array(t_vals)  # CHANGED: t_vals added
