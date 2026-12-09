# Registry: connects the names used in detectors.py to the building blocks
# in 01_information_source/ ... 05_decision_rule/, and describes each block
# with the properties validate.py checks (data type, units, ...). The
# building blocks themselves are called unchanged; this file only adapts
# their inputs and outputs to one common shape:
#
#   information source: window DataFrame -> source output (features never
#                       include labels: everything starts from
#                       input_data.get_input_data)
#   representation:     fit(phase_a_source_output, seed) -> state
#                       transform(state, source_output) -> array
#   statistic:          compute(ref_array, test_array, rng) -> StatResult
#
# Every statistic returns a common "score" where LARGER = more drift, which
# the empirical threshold is calibrated on:
#   - KS and chi-squared: score = -log10(minimum p-value over columns),
#     i.e. the same ordering as the minimum p-value (p clipped at 1e-300 so
#     the score stays finite);
#   - Wasserstein: score = maximum distance over columns;
#   - MMD: score = m * MMD_b (the statistic itself);
#   - C2ST (kNN): score = -log10(p-value), same ordering as the held-out accuracy;
#   - D3: score = cross-validated ROC-AUC;
#   - SPLL: score = mean squared Mahalanobis distance to the closest component;
#   - IBDD: score = |MSD(reference, test) - mean| / std of the permutation
#     deviations of the reference (two-sided, as the original's two thresholds).
# Statistics that need randomness (C2ST split, D3 folds, SPLL k-means, IBDD
# permutations, chi-squared fallback) draw their seed from the statistic rng
# the pipeline passes in.

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

DETECTION_DIR = Path(__file__).resolve().parents[1]
for folder in ("01_information_source", "02_representation", "03_detection_statistic", "04_calibration",
               "05_decision_rule"):
    path = str(DETECTION_DIR / folder)
    if path not in sys.path:
        sys.path.insert(0, path)

import input_data  # noqa: E402
import model_predictions  # noqa: E402
import raw_numeric as _raw  # noqa: E402
import raw_numeric_standardized as _raw_std  # noqa: E402
import pca as _pca  # noqa: E402
import srp as _srp  # noqa: E402
import bbsds as _bbsds  # noqa: E402
import bbsdh as _bbsdh  # noqa: E402
import margin_indicator as _margin  # noqa: E402
import ks as _ks  # noqa: E402
import chi_square as _chi2  # noqa: E402
import wasserstein as _ws  # noqa: E402
import mmd as _mmd  # noqa: E402
import c2st_knn as _c2st  # noqa: E402
import d3 as _d3  # noqa: E402
import spll as _spll  # noqa: E402
import ibdd as _ibdd  # noqa: E402


# ------------------------------------------------- 1 information sources

class SourceContext:
    """Loads the frozen model once for all windows."""

    def __init__(self):
        self.model = model_predictions.load_frozen_model()

    def get(self, source, window_df):
        X = input_data.get_input_data(window_df)  # the only door to the data: 8 features, no labels
        if source == "input_data":
            return X
        if source == "model_predictions":
            return model_predictions.get_model_predictions(X, self.model)
        raise KeyError(f"Unknown information source: {source}")


# ------------------------------------------------- 2 representations

@dataclass(frozen=True)
class Representation:
    name: str
    source: str
    transform: Callable          # (state, source_output) -> array
    output: str                  # "continuous" | "discrete"
    units: str                   # "mixed" | "standardised" | "unequal_spread" | "shared"
    fit: Optional[Callable] = None   # (phase_a_source_output, seed) -> state
    duplicate_of: Optional[str] = None  # identical to this representation for scale-invariant tests
    seeded: bool = False


REPRESENTATIONS = {r.name: r for r in [
    Representation("raw_numeric", "input_data",
                   transform=lambda st, X: _raw.raw_numeric(X),
                   output="continuous", units="mixed"),
    Representation("raw_numeric_standardized", "input_data",
                   fit=lambda A, seed: _raw_std.fit_raw_numeric_standardized(_raw.raw_numeric(A)),
                   transform=lambda st, X: _raw_std.raw_numeric_standardized(st, _raw.raw_numeric(X)),
                   output="continuous", units="standardised", duplicate_of="raw_numeric"),
    Representation("pca", "input_data",
                   fit=lambda A, seed: _pca.fit_pca(_raw.raw_numeric(A)),
                   transform=lambda st, X: _pca.pca_transform(st, _raw.raw_numeric(X)),
                   output="continuous", units="unequal_spread"),
    Representation("srp", "input_data",
                   fit=lambda A, seed: _srp.fit_srp(_raw.raw_numeric(A), random_state=seed),
                   transform=lambda st, X: _srp.srp_transform(st, _raw.raw_numeric(X)),
                   output="continuous", units="unequal_spread", seeded=True),
    Representation("bbsds", "model_predictions",
                   transform=lambda st, P: _bbsds.bbsds(P),
                   output="continuous", units="shared"),
    Representation("bbsdh", "model_predictions",
                   transform=lambda st, P: _bbsdh.bbsdh(P),
                   output="discrete", units="shared"),
    Representation("margin_indicator", "model_predictions",
                   transform=lambda st, P: _margin.margin_indicator(P),
                   output="discrete", units="shared"),
]}


# ------------------------------------------------- 3 detection statistics

@dataclass
class StatResult:
    score: float                 # larger = more drift
    details: dict = field(default_factory=dict)


def _score_from_p(p_min):
    return float(-np.log10(max(p_min, 1e-300)))


def _seed(rng):
    return int(rng.integers(2**31 - 1))


def _compute_ks(ref, test, rng):
    p_min, p, d = _ks.one_dimensional_test(ref, test)
    return StatResult(_score_from_p(p_min), {"p_min": float(p_min), "p": p.tolist(), "D": d.tolist()})


def _compute_chi_square(ref, test, rng):
    p, stat, fallback = _chi2.test_chi2_shift(ref, test, 2, rng)
    return StatResult(_score_from_p(p), {"p": float(p), "chi2": float(stat), "fallback_used": bool(fallback)})


def _compute_wasserstein(ref, test, rng):
    r = _ws.wasserstein_test(ref, test)
    return StatResult(r["statistic"], {"per_feature": r["per_feature"].tolist()})


def _compute_mmd(ref, test, rng):
    r = _mmd.mmd_test(ref, test)
    return StatResult(r["statistic"], {"sigma": r["sigma"]})


def _compute_c2st_knn(ref, test, rng):
    accuracy, p = _c2st.knn_test(ref, test, random_state=_seed(rng))
    return StatResult(_score_from_p(p), {"p": float(p), "accuracy": accuracy})


def _compute_d3(ref, test, rng):
    auc = _d3.d3_auc(ref, test, seed=_seed(rng))
    return StatResult(auc, {"auc": auc})


def _compute_spll(ref, test, rng):
    value = _spll.spll_statistic(ref, test, seed=_seed(rng))
    return StatResult(value, {"spll": value})


def _compute_ibdd(ref, test, rng):
    value = _ibdd.ibdd_score(ref, test, seed=_seed(rng))
    return StatResult(value, {"ibdd": value})


@dataclass(frozen=True)
class Statistic:
    name: str
    compute: Callable            # (ref, test, rng) -> StatResult
    input: str                   # "continuous" | "discrete"
    scale_invariant: bool        # result unchanged by per-column linear rescaling
    distance_based: bool         # result carries the units of the input


STATISTICS = {s.name: s for s in [
    Statistic("ks", _compute_ks, "continuous", scale_invariant=True, distance_based=False),
    Statistic("chi_square", _compute_chi_square, "discrete", scale_invariant=True, distance_based=False),
    Statistic("wasserstein", _compute_wasserstein, "continuous", scale_invariant=False, distance_based=True),
    # Multivariate statistics: all depend on the units of the input (kernel
    # distances, k-NN distances, regularised logistic regression, k-means),
    # so they run on the standardised representation.
    Statistic("mmd", _compute_mmd, "continuous", scale_invariant=False, distance_based=True),
    Statistic("c2st_knn", _compute_c2st_knn, "continuous", scale_invariant=False, distance_based=True),
    Statistic("d3", _compute_d3, "continuous", scale_invariant=False, distance_based=True),
    Statistic("spll", _compute_spll, "continuous", scale_invariant=False, distance_based=True),
    Statistic("ibdd", _compute_ibdd, "continuous", scale_invariant=False, distance_based=True),
]}
