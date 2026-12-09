# True harm to the frozen model on the evaluation streams.
#
# The detectors never see labels; the harm is computed only afterwards, from
# the simulated ground truth, as the yardstick. The evaluation streams are
# rebuilt from the data seeds in evaluation_run.json (same generator, same
# seeds), so the harm belongs to exactly the streams the alarm rates come
# from. Per stream and scenario, on the post-drift rows (Phase C rows
# 5,000-9,999):
#   excess log loss  = mean of KL(p_sepsis || model probability), i.e. the
#                      expected log loss of the model minus that of the true
#                      risk (primary harm measure, no label noise);
#   AUC              = ROC-AUC of the model against the drawn labels y
#                      (secondary harm measure);
# and their change against the no-drift scenario C00 on the same stream
# (d_excess, d_auc). Both are measured under each scenario's own P(X).
#
# Usage:   python3 compute_harm.py        (after run_2_evaluation.py; about 1 minute)
# Output:  data/03_analysis/harm_per_stream.csv

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "detection" / "core"))

from registry import SourceContext  # noqa: E402  (puts the building-block folders on the path)
import input_data  # noqa: E402
from run_utils import RESULTS_DIR  # noqa: E402
from streams import DRIFT_WINDOW, SCENARIOS, Stream, c as config  # noqa: E402

OUT = ROOT / "data" / "03_analysis" / "harm_per_stream.csv"


def excess_log_loss(p_true, p_model):
    q = np.clip(p_model, 1e-15, 1 - 1e-15)
    p = np.clip(p_true, 1e-15, 1 - 1e-15)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists already; nothing is overwritten.")
    seeds = json.loads((RESULTS_DIR / "evaluation" / "evaluation_run.json").read_text())["data_seeds"]
    model = SourceContext().model
    drift_row = DRIFT_WINDOW * config.WINDOW_SIZE
    rows, started = [], time.perf_counter()
    for r, seed in enumerate(seeds):
        stream = Stream(seed)
        for sid in SCENARIOS:
            windows, _ = stream.windows(sid)
            post = pd.concat(windows, ignore_index=True).iloc[drift_row:]
            proba = model.predict_proba(input_data.get_input_data(post))[:, 1]
            rows.append({"replicate": r, "scenario": sid,
                         "excess_log_loss_post": float(excess_log_loss(post["p_sepsis"].to_numpy(), proba).mean()),
                         "auc_post": float(roc_auc_score(post["y"], proba))})
        if (r + 1) % 10 == 0:
            print(f"  stream {r + 1}/{len(seeds)}  ({time.perf_counter() - started:.0f} s)")
    harm = pd.DataFrame(rows)
    c00 = harm[harm.scenario == "C00_no_drift"].set_index("replicate")
    harm["excess_log_loss_post_c00"] = harm.replicate.map(c00.excess_log_loss_post)
    harm["auc_post_c00"] = harm.replicate.map(c00.auc_post)
    harm["d_excess"] = harm.excess_log_loss_post - harm.excess_log_loss_post_c00
    harm["d_auc"] = harm.auc_post - harm.auc_post_c00
    OUT.parent.mkdir(parents=True, exist_ok=True)
    harm.to_csv(OUT, index=False)
    print(f"Saved {len(harm)} rows to {OUT}")


if __name__ == "__main__":
    main()
