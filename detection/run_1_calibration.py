# Window-level calibration: estimates the alarm threshold of every detector.
#
# For each calibration stream (own seeds, never reused for evaluation):
# generate a no-drift stream (scenario C00), fit the representations on its
# Phase A, and compute every detector's score for the 20 Phase C windows
# against the fixed reference window. The resulting null scores (streams x
# windows) give, per detector, the threshold for a 5 % false-alarm rate per
# window (04_calibration/empirical_threshold.py), with a cluster-bootstrap
# confidence interval over streams.
#
# Usage:   python3 run_1_calibration.py                 (200 streams, about 2 minutes)
# Output:  data/02_detection_results/calibration/
#            null_scores.npz       scores (streams x windows) per detector
#            thresholds.json       threshold, bootstrap CI, FPR on the calibration data
#            calibration_run.json  seeds, package versions, runtime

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
from run_utils import RESULTS_DIR, package_versions, progress
from streams import (N_WINDOWS, Stream, check_seeds_unique, data_seed, derive_seed, representation_seed,
                     statistic_seed)
from validate import validate_all

import empirical_threshold as et

ALPHA = 0.05


def main(n_streams=200, n_boot=1000, out_root=RESULTS_DIR):
    out = Path(out_root) / "calibration"
    if out.exists():
        raise SystemExit(f"{out} exists already; nothing is overwritten.")
    configurations = validate_all(build_configurations())
    pairs = needed_pairs(configurations)

    seeds = [data_seed("calibration", r) for r in range(n_streams)]
    check_seeds_unique(seeds)

    ctx = SourceContext()
    null = {pair: np.full((n_streams, N_WINDOWS), np.nan) for pair in pairs}
    chi2_fallbacks, started = 0, time.perf_counter()
    for r, seed in enumerate(seeds):
        stream = Stream(seed)
        windows, _ = stream.windows("C00_no_drift")
        results, _ = evaluate_stream(ctx, stream.phase_a, stream.reference, windows, pairs,
                                     representation_seed("calibration", r),
                                     lambda name: statistic_seed("calibration", r, name))
        for pair, res in results.items():
            null[pair][r] = [x.score for x in res]
            chi2_fallbacks += sum(x.details.get("fallback_used", False) for x in res)
        progress("stream", r, n_streams, started)

    thresholds = {}
    for i, c in enumerate(configurations):
        scores = null[(c["representation"], c["statistic"])]
        fit = et.fit_empirical_threshold(scores, alpha=ALPHA, alarm_when="high")
        ci = et.bootstrap_threshold_ci(scores, alpha=ALPHA, alarm_when="high", n_boot=n_boot, seed=derive_seed(30, i))
        thresholds[c["id"]] = {"name": c["name"], **fit, "ci": ci}

    out.mkdir(parents=True)
    np.savez_compressed(out / "null_scores.npz", **{f"{r}__{s}": a for (r, s), a in null.items()})
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (out / "calibration_run.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "n_streams": n_streams, "n_windows": N_WINDOWS,
        "alpha": ALPHA, "n_boot": n_boot, "scenario": "C00_no_drift", "data_seeds": seeds,
        "configurations": configurations, "chi_square_fallbacks": int(chi2_fallbacks),
        "package_versions": package_versions(), "runtime_seconds": time.perf_counter() - started,
    }, indent=2))
    print(f"Saved {len(thresholds)} thresholds to {out}")
    return thresholds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Window-level calibration of all detectors.")
    parser.add_argument("--streams", type=int, default=200)
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="results folder (default: data/02_detection_results)")
    args = parser.parse_args()
    main(args.streams, args.boot, args.out)
