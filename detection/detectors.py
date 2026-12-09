# The twelve detectors of the study (thesis, Section 3.5 and Table 1).
#
# Every detector is one combination of the five building blocks
# (thesis, Section 2.3), each in its own folder:
#
#   detector        1 information source   2 representation            3 detection statistic
#   --------------  ---------------------  --------------------------  ---------------------
#   KS              input data             raw_numeric                 ks           (per feature, min p)
#   Wasserstein     input data             raw_numeric_standardized    wasserstein  (per feature, max)
#   MMD             input data             raw_numeric_standardized    mmd
#   C2ST            input data             raw_numeric_standardized    c2st_knn
#   D3              input data             raw_numeric_standardized    d3
#   SPLL            input data             raw_numeric_standardized    spll
#   IBDD            input data             raw_numeric_standardized    ibdd
#   PCA + KS        input data             pca                         ks
#   SRP + KS        input data             srp                         ks
#   BBSDs           model predictions      bbsds (P(sepsis))           ks
#   BBSDh           model predictions      bbsdh (predicted class)     chi_square
#   Margin Density  model predictions      margin_indicator            chi_square
#
#   4 calibration:   the same for all: empirical threshold on no-drift data
#                    (04_calibration/empirical_threshold.py)
#   5 decision rule: the same for all: alarm iff score > threshold, every
#                    window on its own (05_decision_rule/threshold_decision.py)
#
# The information source follows from the representation (registry.py).
#
# All twelve detectors run together on the same streams. Statistics that
# need randomness (C2ST, D3, SPLL, IBDD, the chi-squared fallback) get
# their own random generator per detector and stream, seeded from the
# detector's name (streams.statistic_seed), so a detector's results do not
# depend on which other detectors run with it or in which order.

from dataclasses import dataclass


@dataclass(frozen=True)
class Detector:
    name: str            # as in the thesis
    group: str           # grouping of Table 1
    representation: str  # file in 02_representation/
    statistic: str       # file in 03_detection_statistic/


DETECTORS = [
    Detector("KS",             "Raw inputs, univariate",   "raw_numeric",              "ks"),
    Detector("Wasserstein",    "Raw inputs, univariate",   "raw_numeric_standardized", "wasserstein"),
    Detector("MMD",            "Raw inputs, multivariate", "raw_numeric_standardized", "mmd"),
    Detector("C2ST",           "Raw inputs, multivariate", "raw_numeric_standardized", "c2st_knn"),
    Detector("D3",             "Raw inputs, multivariate", "raw_numeric_standardized", "d3"),
    Detector("SPLL",           "Raw inputs, multivariate", "raw_numeric_standardized", "spll"),
    Detector("IBDD",           "Raw inputs, multivariate", "raw_numeric_standardized", "ibdd"),
    Detector("PCA + KS",       "Projection",               "pca",                      "ks"),
    Detector("SRP + KS",       "Projection",               "srp",                      "ks"),
    Detector("BBSDs",          "Model-based",              "bbsds",                    "ks"),
    Detector("BBSDh",          "Model-based",              "bbsdh",                    "chi_square"),
    Detector("Margin Density", "Model-based",              "margin_indicator",         "chi_square"),
]

DECISION_RULE = "empirical_threshold"


def build_configurations():
    """All twelve detectors. The id (representation__statistic__decision_rule)
    is the key in all result files."""
    return [{
        "id": f"{d.representation}__{d.statistic}__{DECISION_RULE}",
        "name": d.name,
        "group": d.group,
        "representation": d.representation,
        "statistic": d.statistic,
        "decision_rule": DECISION_RULE,
    } for d in DETECTORS]
