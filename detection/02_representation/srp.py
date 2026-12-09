# Representation "SRP": sparse random projection of the numeric features.
#
# Source: Rabanser, Guennemann & Lipton (2019), "Failing Loudly", NeurIPS.
# Code: https://github.com/steverab/failing-loudly, commit 42afd11,
# shift_reductor.py (class ShiftReductor). Copied parts:
#   - L42-46 (__init__): number of components from the PCA variance
#     retention rate var_ret (default 0.8) - the same rule Rabanser uses for
#     every reduction method when dr_amount is not given;
#   - L98-101 (sparse_random_projection): fit SparseRandomProjection(n_components=dr_amount);
#   - L83-84 (reduce): transform with the fitted projection.
#
# Changes from the original, all marked "CHANGED" below:
#   - plain functions instead of the ShiftReductor class;
#   - the automatic var_ret option instead of the paper's fixed dr_amount=32
#     (we only have 6 numeric features), as in pca.py;
#   - the features are standardised (sklearn StandardScaler) first, as in
#     pca.py (features have very different units);
#   - random_state is a required argument. The original sets no seed, so
#     every run would draw a different projection.
#
# Fitting protocol: fit on Phase A data only (output of
# 02_representation/raw_numeric.py), then transform reference and test windows
# with the fitted scaler and projection.
#
# Known limitation: with only 6 features the
# sparse projection often gives a feature zero weight in every component,
# making the detector blind to it (checked over 1,000 seeds: at least one
# feature invisible in 38%, at least one relevant feature in 33%). The
# method is kept unchanged; instead, the pipeline draws a new projection
# seed per replicate, so results average over projections, and records
# invisible_features() for every fitted projection.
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
from sklearn.random_projection import SparseRandomProjection


def fit_srp(X, random_state, var_ret=0.8):  # CHANGED: function; random_state required
    scaler = StandardScaler().fit(X)  # CHANGED: standardise first
    X = scaler.transform(X)  # CHANGED

    # shift_reductor.py L42-46 (dr_amount=None branch)
    # We can set the number of dimensions automatically by computing PCA's variance retention rate.
    pca = PCA(n_components=var_ret, svd_solver='full')
    pca.fit(X)
    dr_amount = pca.n_components_  # CHANGED: local variable instead of self.dr_amount

    # shift_reductor.py L98-101
    srp = SparseRandomProjection(n_components=dr_amount, random_state=random_state)  # CHANGED: random_state
    srp.fit(X)

    return {"scaler": scaler, "srp": srp}  # CHANGED: return scaler together with the projection


def srp_transform(model, X):  # CHANGED: function
    # shift_reductor.py L83-84
    return model["srp"].transform(model["scaler"].transform(X))  # CHANGED: scale first


def invisible_features(model, feature_names):
    # Own diagnostic (not in the original): features with zero weight in
    # every component of the fitted projection.
    zero_everywhere = (model["srp"].components_.toarray() == 0).all(axis=0)
    return [f for f, z in zip(feature_names, zero_everywhere) if z]
