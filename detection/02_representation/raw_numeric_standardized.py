# Representation "Raw X (numeric, standardised)": the six numeric features
# (output of raw_numeric.py), each standardised to mean 0 / SD 1 with a
# StandardScaler fitted on Phase A.
#
# Purpose: distance-based statistics (Wasserstein, MMD, C2ST, D3, SPLL,
# IBDD) carry the units of their input, so on raw_numeric the feature
# with the largest unit (systolic BP) dominates. Rank-based tests (KS) are
# unaffected by this scaling and keep using raw_numeric.
#
# Fitting protocol: fit on Phase A only, then transform reference and test
# windows with the fitted scaler.
#
# Own integration code (sklearn StandardScaler, no external method source).

from sklearn.preprocessing import StandardScaler


def fit_raw_numeric_standardized(X):  # X = Phase A output of raw_numeric
    return StandardScaler().fit(X)


def raw_numeric_standardized(scaler, X):
    return scaler.transform(X)
