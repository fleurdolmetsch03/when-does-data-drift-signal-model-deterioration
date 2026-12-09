# Stream-level calibration and validation, for the temporal analysis
# (episode recall, detection delay). A separate protocol next to the
# window-level calibration (run_1_calibration.py), which remains the main
# benchmark.
#
# Goal: a common stream-level false-alarm budget: under no drift, at most
# 5 % of streams have >= 1 alarm within the fixed horizon of 10 windows.
#
# Design (same stream construction as the evaluation, so the fixed
# reference window and the dependence between the windows of a stream are
# kept):
#   - every stream: own Phase A (fits the representations), fixed reference
#     window, Phase C of the no-drift scenario C00 cut into 20 windows; the
#     horizon is windows 10-19 (the windows after the drift point in the
#     evaluation); every window is tested against the same reference window;
#   - per stream and detector: M = maximum score over the 10 horizon
#     windows. "At least one alarm in the horizon" <=> M > threshold;
#   - calibration: 1,000 independent no-drift streams; threshold = empirical
#     95 % quantile of M (04_calibration/empirical_threshold.py), with a
#     bootstrap CI over streams;
#   - validation: 1,000 further independent no-drift streams, never used
#     for the threshold; achieved stream-level FPR = share with
#     M > threshold, with a Wilson 95 % interval.
# None of these streams overlaps with the window calibration or the
# evaluation (checked with check_seeds_unique).
#
# Usage:   python3 run_3_stream_calibration.py     (about 10 minutes)
#          needs run_1_calibration.py and run_2_evaluation.py first (for the seed check)
# Output:  data/02_detection_results/calibration_stream/
#            horizon_scores.npz, thresholds_stream.json, calibration_stream_run.json
#          data/02_detection_results/validation_stream/
#            horizon_scores.npz, fpr_validation.json, validation_stream_run.json

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))  # engine, registry, streams, ...

from detectors import build_configurations  # noqa: E402
from engine import evaluate_stream, needed_pairs
from registry import SourceContext
from run_utils import RESULTS_DIR, package_versions, progress, wilson
from streams import (DRIFT_WINDOW, N_WINDOWS, Stream, check_seeds_unique, data_seed, derive_seed,
                     representation_seed, statistic_seed)
from validate import validate_all

import empirical_threshold as et

ALPHA_STREAM = 0.05
HORIZON = list(range(DRIFT_WINDOW, N_WINDOWS))  # windows 10-19


def horizon_scores(purpose, n_streams, pairs):
    """Window scores (n_streams x 10) per detector on the horizon of independent no-drift streams."""
    ctx = SourceContext()
    scores = {p: np.full((n_streams, len(HORIZON)), np.nan) for p in pairs}
    started = time.perf_counter()
    for r in range(n_streams):
        stream = Stream(data_seed(purpose, r))
        windows, _ = stream.windows("C00_no_drift")
        results, _ = evaluate_stream(ctx, stream.phase_a, stream.reference, [windows[k] for k in HORIZON], pairs,
                                     representation_seed(purpose, r), lambda name: statistic_seed(purpose, r, name))
        for pair, res in results.items():
            scores[pair][r] = [x.score for x in res]
        progress(purpose, r, n_streams, started, every=50)
    return scores, time.perf_counter() - started


def main(n_calibration=1000, n_validation=1000, n_boot=2000, out_root=RESULTS_DIR):
    out_cal, out_val = Path(out_root) / "calibration_stream", Path(out_root) / "validation_stream"
    for folder in (out_cal, out_val):
        if folder.exists():
            raise SystemExit(f"{folder} exists already; nothing is overwritten.")
    configurations = validate_all(build_configurations())
    pairs = needed_pairs(configurations)
    keys = {(c["representation"], c["statistic"]): c["id"] for c in configurations}

    window_calib_seeds = json.loads((Path(out_root) / "calibration" / "calibration_run.json").read_text())["data_seeds"]
    eval_seeds = json.loads((Path(out_root) / "evaluation" / "evaluation_run.json").read_text())["data_seeds"]
    cal_seeds = [data_seed("calibration_stream", r) for r in range(n_calibration)]
    val_seeds = [data_seed("validation_stream", r) for r in range(n_validation)]
    check_seeds_unique(window_calib_seeds + eval_seeds + cal_seeds + val_seeds)

    # 1. calibration
    cal_scores, cal_seconds = horizon_scores("calibration_stream", n_calibration, pairs)
    thresholds = {}
    for i, (pair, name) in enumerate(pairs.items()):
        M = cal_scores[pair].max(axis=1)
        fit = et.fit_empirical_threshold(M, alpha=ALPHA_STREAM, alarm_when="high")
        ci = et.bootstrap_threshold_ci(M[:, None], alpha=ALPHA_STREAM, alarm_when="high", n_boot=n_boot,
                                       seed=derive_seed(31, i))
        thresholds[keys[pair]] = {
            "name": name, "threshold": fit["threshold"], "n_calibration_streams": fit["n_null"],
            "stream_fpr_on_calibration_data": fit["fpr_on_calibration_data"],
            "threshold_ci_bootstrap": {"low": ci["ci_low"], "high": ci["ci_high"], "level": ci["level"],
                                       "n_boot": ci["n_boot"], "resampling_unit": "calibration stream"},
        }
    out_cal.mkdir(parents=True)
    np.savez_compressed(out_cal / "horizon_scores.npz", **{keys[p]: a for p, a in cal_scores.items()})
    (out_cal / "thresholds_stream.json").write_text(json.dumps(thresholds, indent=2))
    (out_cal / "calibration_stream_run.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "alpha_stream": ALPHA_STREAM,
        "horizon_windows": HORIZON, "scenario": "C00_no_drift", "n_streams": n_calibration,
        "data_seeds": cal_seeds, "package_versions": package_versions(), "runtime_seconds": cal_seconds,
    }, indent=2))

    # 2. validation on independent streams
    val_scores, val_seconds = horizon_scores("validation_stream", n_validation, pairs)
    fpr = {}
    for pair, name in pairs.items():
        threshold = thresholds[keys[pair]]["threshold"]
        k = int((val_scores[pair].max(axis=1) > threshold).sum())
        fpr[keys[pair]] = {"name": name, "threshold": threshold, "n_validation_streams": n_validation,
                           "streams_with_false_alarm": k, "achieved_stream_fpr": k / n_validation,
                           "achieved_stream_fpr_ci_wilson95": wilson(k, n_validation)}
    out_val.mkdir(parents=True)
    np.savez_compressed(out_val / "horizon_scores.npz", **{keys[p]: a for p, a in val_scores.items()})
    (out_val / "fpr_validation.json").write_text(json.dumps(fpr, indent=2))
    (out_val / "validation_stream_run.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "target_stream_fpr": ALPHA_STREAM,
        "horizon_windows": HORIZON, "scenario": "C00_no_drift", "n_streams": n_validation,
        "data_seeds": val_seeds, "package_versions": package_versions(), "runtime_seconds": val_seconds,
    }, indent=2))
    print(f"Saved stream-level thresholds to {out_cal} and validation to {out_val}")
    return thresholds, fpr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stream-level calibration and validation of all detectors.")
    parser.add_argument("--calibration", type=int, default=1000)
    parser.add_argument("--validation", type=int, default=1000)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="results folder (default: data/02_detection_results)")
    args = parser.parse_args()
    main(args.calibration, args.validation, args.boot, args.out)
