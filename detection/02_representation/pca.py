# Representation "PCA": principal components of the numeric features.
#
# Source: Rabanser, Guennemann & Lipton (2019), "Failing Loudly", NeurIPS.
# Code: https://github.com/steverab/failing-loudly, commit 42afd11,
# shift_reductor.py (class ShiftReductor). Copied parts:
#   - L42-46 (__init__): choose the number of components automatically from
#     the variance retention rate var_ret (default 0.8);
#   - L103-106 (principal_components_anaylsis): fit PCA(n_components=dr_amount);
#   - L83-84 (reduce): transform with the fitted PCA.
#
# Changes from the original, all marked "CHANGED" below:
#   - plain functions instead of the ShiftReductor class;
#   - the automatic var_ret option is used instead of the paper's fixed
#     dr_amount=32 (we only have 6 numeric features);
#   - the features are standardised (sklearn StandardScaler) before PCA.
#     Rabanser's image pixels share one scale; our features do not (e.g.
#     systolic BP SD 20 mmHg vs. temperature SD 0.6 degC), so without
#     scaling PCA would be dominated by the large-unit features.
#
# Fitting protocol: fit on Phase A data only (output of
# 02_representation/raw_numeric.py), then transform reference and test windows
# with the fitted scaler and PCA - never refit on reference or test data.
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

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def fit_pca(X, var_ret=0.8):  # CHANGED: function; X = Phase A output of raw_numeric
    scaler = StandardScaler().fit(X)  # CHANGED: standardise before PCA
    X = scaler.transform(X)  # CHANGED

    # shift_reductor.py L42-46 (dr_amount=None branch)
    # We can set the number of dimensions automatically by computing PCA's variance retention rate.
    pca = PCA(n_components=var_ret, svd_solver='full')
    pca.fit(X)
    dr_amount = pca.n_components_  # CHANGED: local variable instead of self.dr_amount

    # shift_reductor.py L103-106
    pca = PCA(n_components=dr_amount)
    pca.fit(X)

    return {"scaler": scaler, "pca": pca}  # CHANGED: return scaler together with the PCA


def pca_transform(model, X):  # CHANGED: function
    # shift_reductor.py L83-84
    return model["pca"].transform(model["scaler"].transform(X))  # CHANGED: scale first
