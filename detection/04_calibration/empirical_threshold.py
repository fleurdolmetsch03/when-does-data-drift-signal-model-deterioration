# Calibration "Empirical threshold": an alarm threshold estimated from the
# detector's own statistic on no-drift data, instead of an analytical
# p-value. It puts every detector on the same false-positive rate on
# no-drift data, which the analytical p-values do not guarantee: they can
# be conservative (Bonferroni with correlated features, discrete statistics,
# the C2ST normal approximation) or anti-conservative (if the data were
# serially correlated; here the rows are independent).
#
# The alarm decision itself (statistic beyond the threshold) is in
# 05_decision_rule/threshold_decision.py.
#
# Calibration:
#   - Input: the detector's statistic T on no-drift windows, ideally as an
#     array (n_replicates, n_windows) from independent no-drift replicates.
#     Producing these values is the pipeline's job, not this script's.
#   - Target: false-positive rate per window alpha (default 0.05).
#   - Threshold: with the null values sorted, t* is the value at position
#     k = floor(alpha * N) (0-based) from the alarming end. Alarm iff T is
#     strictly beyond t* (T < t* when small values alarm, e.g. p-values;
#     T > t* when large values alarm, e.g. distances). At most k of the N
#     null values are strictly beyond t*, so the FPR on the calibration
#     data is <= alpha, also with ties.
#   - Precision: a bootstrap over whole replicates (cluster bootstrap) gives
#     a confidence interval for t*, because the windows of one replicate
#     share a reference window and are therefore not independent.
#
# Own code (no external source supplied for this rule).

import numpy as np

from threshold_decision import _check_direction, empirical_threshold_decision


def _threshold(values, alpha, alarm_when):
    ordered = np.sort(values) if alarm_when == "low" else np.sort(values)[::-1]
    return ordered[int(np.floor(alpha * len(ordered)))]


def fit_empirical_threshold(null_statistics, alpha=0.05, alarm_when="low"):
    _check_direction(alarm_when)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    values = np.ravel(np.asarray(null_statistics, dtype=float))
    if len(values) < np.ceil(1 / alpha):
        raise ValueError(f"Need at least {int(np.ceil(1 / alpha))} null statistics for alpha={alpha}.")

    threshold = _threshold(values, alpha, alarm_when)
    return {
        "threshold": float(threshold),
        "alpha": alpha,
        "alarm_when": alarm_when,
        "n_null": int(len(values)),
        "fpr_on_calibration_data": float(empirical_threshold_decision(values, threshold, alarm_when).mean()),
    }


def bootstrap_threshold_ci(null_statistics, alpha=0.05, alarm_when="low", n_boot=1000, level=0.95, seed=None):
    # null_statistics: (n_replicates, n_windows). Whole replicates are
    # resampled with replacement, keeping each replicate's windows together.
    _check_direction(alarm_when)
    null_statistics = np.asarray(null_statistics, dtype=float)
    if null_statistics.ndim != 2:
        raise ValueError("Pass null statistics as an array (n_replicates, n_windows).")
    rng = np.random.default_rng(seed)
    n_rep = null_statistics.shape[0]
    boot = np.array([
        _threshold(null_statistics[rng.integers(0, n_rep, n_rep)].ravel(), alpha, alarm_when)
        for _ in range(n_boot)
    ])
    tail = (1 - level) / 2
    return {
        "ci_low": float(np.quantile(boot, tail)),
        "ci_high": float(np.quantile(boot, 1 - tail)),
        "level": level,
        "n_boot": n_boot,
        "seed": seed,
    }
