# Decision rule "Calibrated threshold": alarm iff the detector's statistic
# lies strictly beyond the threshold estimated on no-drift data
# (04_calibration/empirical_threshold.py). Used by every detector in the
# main comparison, at window level and at stream level.
#
# Own code (no external source supplied for this rule).

import numpy as np


def _check_direction(alarm_when):
    if alarm_when not in ("low", "high"):
        raise ValueError('alarm_when must be "low" (e.g. p-values) or "high" (e.g. distances).')


def empirical_threshold_decision(statistic, threshold, alarm_when="low"):
    _check_direction(alarm_when)
    statistic = np.asarray(statistic)
    return statistic < threshold if alarm_when == "low" else statistic > threshold
