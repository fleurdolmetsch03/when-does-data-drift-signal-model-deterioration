# Evaluation: applies every detector, with its frozen window-level
# threshold, to new streams of all scenarios.
#
# Per evaluation stream (seeds never used for calibration): one Phase A and
# reference window, shared by all scenarios (paired comparison: identical
# data before the drift point and identical representation fits); for every
# scenario the 20 Phase C windows are tested against the fixed reference
# window. Alarm iff score > threshold (05_decision_rule/threshold_decision.py).
# The ground truth (drift taxonomy) is attached for the analysis only; the
# detectors never see it.
#
# Usage:   python3 run_2_evaluation.py               (100 streams x 34 scenarios, about 30 minutes)
#          needs run_1_calibration.py first
# Output:  data/02_detection_results/evaluation/
#            window_results.csv.gz  one row per detector x scenario x stream x window
#            summary.csv            alarm rates per detector x scenario
#            evaluation_run.json    seeds, package versions, runtime

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))  # engine, registry, streams, ...

from detectors import build_configurations  # noqa: E402
from engine import evaluate_stream, needed_pairs
from registry import SourceContext
from run_utils import RESULTS_DIR, package_versions, progress
from streams import DRIFT_WINDOW, SCENARIOS, Stream, check_seeds_unique, data_seed, representation_seed, statistic_seed
from validate import validate_all

import threshold_decision as td


def summarise(df):
    """Alarm rates per detector x scenario, before and after the drift point."""
    df = df.assign(phase=np.where(df["post_drift"], "post", "pre"))
    per_window = df.pivot_table(index=["config_id", "scenario"], columns="phase", values="alarm", aggfunc="mean")
    per_stream = (df.groupby(["config_id", "scenario", "replicate", "phase"])["alarm"].any()
                  .groupby(["config_id", "scenario", "phase"]).mean().unstack("phase"))
    out = pd.DataFrame({
        "alarm_rate_window_pre": per_window["pre"],
        "alarm_rate_window_post": per_window["post"],
        "stream_any_alarm_pre": per_stream["pre"],
        "stream_any_alarm_post": per_stream["post"],
    }).reset_index()
    names = df.drop_duplicates("config_id").set_index("config_id")["detector"]
    taxonomy = df.drop_duplicates("scenario").set_index("scenario")["drift_taxonomy"]
    return out.join(names, on="config_id").join(taxonomy, on="scenario")


def main(n_streams=100, scenarios=SCENARIOS, out_root=RESULTS_DIR):
    out = Path(out_root) / "evaluation"
    if out.exists():
        raise SystemExit(f"{out} exists already; nothing is overwritten.")
    calib_dir = Path(out_root) / "calibration"
    thresholds = json.loads((calib_dir / "thresholds.json").read_text())
    calib_seeds = json.loads((calib_dir / "calibration_run.json").read_text())["data_seeds"]

    configurations = validate_all(build_configurations())
    pairs = needed_pairs(configurations)
    seeds = [data_seed("eval_drift", r) for r in range(n_streams)]
    check_seeds_unique(seeds + calib_seeds)  # evaluation never reuses calibration data

    ctx = SourceContext()
    rows, started = [], time.perf_counter()
    for r, seed in enumerate(seeds):
        stream = Stream(seed)
        for scenario in scenarios:
            windows, drift_gt = stream.windows(scenario)
            results, _ = evaluate_stream(ctx, stream.phase_a, stream.reference, windows, pairs,
                                         representation_seed("eval_drift", r),
                                         lambda name: statistic_seed("eval_drift", r, name))
            for c in configurations:
                threshold = thresholds[c["id"]]["threshold"]
                for k, x in enumerate(results[(c["representation"], c["statistic"])]):
                    rows.append({
                        "config_id": c["id"], "detector": c["name"],
                        "scenario": scenario, "drift_taxonomy": drift_gt["drift_taxonomy"],
                        "replicate": r, "window": k, "post_drift": k >= DRIFT_WINDOW,
                        "score": x.score, "threshold": threshold,
                        "alarm": bool(td.empirical_threshold_decision(x.score, threshold, "high")),
                        "chi2_fallback": x.details.get("fallback_used", False),
                    })
        progress("stream", r, n_streams, started, every=1)

    df = pd.DataFrame(rows)
    out.mkdir(parents=True)
    df.to_csv(out / "window_results.csv.gz", index=False)
    summarise(df).to_csv(out / "summary.csv", index=False)
    (out / "evaluation_run.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "n_streams": n_streams, "scenarios": list(scenarios),
        "drift_window_index": DRIFT_WINDOW, "data_seeds": seeds, "configurations": configurations,
        "chi_square_fallbacks": int(df["chi2_fallback"].sum()),
        "package_versions": package_versions(), "runtime_seconds": time.perf_counter() - started,
    }, indent=2))
    print(f"Saved {len(df)} window results to {out}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluation of all detectors on all scenarios.")
    parser.add_argument("--streams", type=int, default=100)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR, help="results folder (default: data/02_detection_results)")
    args = parser.parse_args()
    main(args.streams, args.scenarios, args.out)
