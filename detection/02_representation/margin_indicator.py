# Representation "margin indicator": 1 if a prediction lies in the frozen
# model's margin (region of uncertainty), else 0. The share of 1s in a
# window is the Margin Density (MD) of MD3.
#
# Source: Sethi, T. S. & Kantardzic, M. (2017), "On the reliable detection of
# concept drift from streaming unlabeled data", Expert Systems with
# Applications (arXiv preprint pages cited):
#   - Definition 1 (S. 9): MD = expected share of samples in the classifier's
#     region of uncertainty;
#   - Section 3.2.1 (S. 10): for probabilistic classifiers, confidence =
#     |p(y=+1|x) - p(y=-1|x)|; samples with confidence below theta_margin
#     contribute to MD;
#   - Eq. 8 (S. 11): signal S(x) = 1 if |p(-1|x) - p(+1|x)| <= theta_margin,
#     "theta_margin (typically taken as 0.5)".
# OWN IMPLEMENTATION (no code from the authors; no public MD3 code found).
#
# Adaptation to this study:
#   - the margin is read from the frozen gradient-boosting model's predicted
#     probabilities (Sethi use an SVM margin or a random-subspace ensemble);
#     with theta_margin = 0.5 this is p(sepsis) in [0.25, 0.75];
#   - MD3's own decision rule (|MD - MD_ref| > theta * sigma_ref, then label
#     confirmation, Alg. 2) is NOT used: the share is compared with a
#     two-sided test and the common calibrated threshold, like every other
#     detector. The label-confirmation step is left out (label-free).

import numpy as np

THETA_MARGIN = 0.5  # Sethi & Kantardzic (2017), S. 11


def margin_indicator(pred, theta_margin=THETA_MARGIN):
    """pred = model predictions (n, 2); returns an int array (n,) with 1 = inside the margin."""
    pred = np.asarray(pred, dtype=float)
    confidence = np.abs(pred[:, 1] - pred[:, 0])
    return (confidence <= theta_margin).astype(int)
