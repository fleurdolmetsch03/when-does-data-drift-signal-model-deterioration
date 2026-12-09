# SPLL (Semi-Parametric Log-Likelihood): a Gaussian mixture is fitted to the
# reference window with k-means and one shared covariance matrix; the score
# is the mean squared Mahalanobis distance of the test points to their
# closest component.
#
# Method: Kuncheva, L. I. (2013), "Change detection in streaming
# multivariate data using likelihood detectors", IEEE TKDE 25(5). Evaluated
# as one of the recommended detectors by Lukats et al. (2025).
# Code: re-implementation by Lukats et al., DFKI-NI/unsupervised-concept-drift-detection,
# commit bc66d2c (29 Aug 2024), detectors/spll.py, class
# SemiParametricLogLikelihood, _detect_drift / _calculate_closest_centroids /
# _calculate_spll (BSD 3-Clause, see LICENSES/DFKI_BSD-3-Clause.txt). Only
# the detection step is copied. Changes from the original, all marked
# "CHANGED" below:
#   - plain function instead of the streaming class: the two windows come
#     from the pipeline instead of the class's own deques;
#   - returns the SPLL statistic instead of the decision
#     `chi2.ppf(exp(-spll), d) < threshold`; that decision is monotone in
#     SPLL (larger SPLL = drift), so the pipeline's common calibrated
#     threshold on SPLL replaces it;
#   - KMeans(n_init=10) set explicitly: the original ran on scikit-learn
#     1.1.1, whose default was n_init=10; newer versions default to 'auto';
#   - seed passed in explicitly; the per-point loop is vectorised (same values);
#   - np.atleast_2d around the covariance, so one-column inputs work too.
# As in the original, only the reference -> test direction is computed.
#
# Original license: Copyright (c) 2023, Deutsches Forschungszentrum fuer
# Kuenstliche Intelligenz GmbH. All rights reserved. Redistributed under the
# BSD 3-Clause License; full text with conditions and disclaimer in
# LICENSES/DFKI_BSD-3-Clause.txt.

import numpy as np
import scipy.spatial.distance as distance
from sklearn.cluster import KMeans

N_CLUSTERS = 3  # Kuncheva (2013) uses K = 3 in her experiments; Lukats et al. tune it per stream


def spll_statistic(reference, test, seed, n_clusters=N_CLUSTERS):  # CHANGED: function of two windows
    reference = np.asarray(reference, dtype=float)
    test = np.asarray(test, dtype=float)
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)  # CHANGED: n_init explicit
    kmeans.fit(reference)
    # "Kuncheva suggests computing the covariance matrix over the entire
    # dataset instead of over components for improved stability" (original)
    inverse_covariance_matrix = np.linalg.pinv(np.atleast_2d(np.cov(reference.T)))  # CHANGED: atleast_2d
    # _calculate_closest_centroids
    distances_to_centers = distance.cdist(test, kmeans.cluster_centers_, metric="mahalanobis",
                                          VI=inverse_covariance_matrix)
    closest_centroids = kmeans.cluster_centers_[np.argmin(distances_to_centers, axis=1)]
    # _calculate_spll
    centered = test - closest_centroids
    likelihoods = np.einsum("ij,jk,ik->i", centered, inverse_covariance_matrix, centered)  # CHANGED: vectorised
    return float(np.sum(likelihoods) / len(test))
