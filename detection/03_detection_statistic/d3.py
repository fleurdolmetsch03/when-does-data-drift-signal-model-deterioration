# D3 (Discriminative Drift Detector): a classifier tries to tell the
# reference window from the test window; the cross-validated ROC-AUC is the
# drift score.
#
# Method: Gozuacik, Buyukcakir, Bonab & Can (2019), "Unsupervised concept
# drift detection with a discriminative classifier", CIKM '19,
# doi:10.1145/3357384.3358144. Evaluated as one of the recommended detectors
# by Lukats et al. (2025).
# Code: re-implementation by Lukats et al., DFKI-NI/unsupervised-concept-drift-detection,
# commit bc66d2c (29 Aug 2024), detectors/d3.py, class
# DiscriminativeDriftDetector2019, _detect_drift / _get_labels / _predict
# (BSD 3-Clause, see LICENSES/DFKI_BSD-3-Clause.txt). Only the detection
# step is copied. Changes from the original, all marked "CHANGED" below:
#   - plain function instead of the streaming class: the two windows come
#     from the pipeline (reference = 500 rows, test = 500 rows) instead of
#     the class's own sliding buffer (n_reference_samples = 100, recent
#     samples = 10 %), so that every detector sees the same windows;
#   - returns the AUC instead of comparing it with the fixed threshold 0.7:
#     the decision is the common calibrated threshold of the pipeline;
#   - seed passed in explicitly (pipeline seed scheme).
#
# Original license: Copyright (c) 2023, Deutsches Forschungszentrum fuer
# Kuenstliche Intelligenz GmbH. All rights reserved. Redistributed under the
# BSD 3-Clause License; full text with conditions and disclaimer in
# LICENSES/DFKI_BSD-3-Clause.txt.

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def d3_auc(reference, test, seed):  # CHANGED: function of two windows
    """Cross-validated ROC-AUC of a logistic regression separating reference (0) from test (1)."""
    data = np.concatenate([np.asarray(reference, float), np.asarray(test, float)], axis=0)
    # _get_labels
    labels = np.zeros(len(data))
    labels[len(reference):] = 1
    # _predict: "kfold testing is not described in the paper, but used in the
    # source code provided by the authors" (comment in the original)
    kfold = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    discriminator = LogisticRegression(solver="liblinear", random_state=seed)
    predictions = np.zeros(len(data))
    for train_index, test_index in kfold.split(data, labels):
        discriminator.fit(data[train_index], labels[train_index])
        predictions[test_index] = discriminator.predict_proba(data[test_index])[:, 1]
    # _detect_drift
    auc_score = roc_auc_score(labels, predictions)
    return float(auc_score)  # CHANGED: was `return auc_score >= self.threshold`
