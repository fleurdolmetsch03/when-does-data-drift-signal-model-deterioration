# STEP 3: Phase C (monitoring) for every scenario in config.SCENARIOS,
# scored with the frozen model from step 2. All scenarios share the seed
# SEED_C (common random numbers), so they differ only by their mechanism.
#
# Reads:  data/01_data_generation/model/sepsis_model.joblib
# Writes: data/01_data_generation/03_phase_c/{scenario_id}.csv    one row per patient
#         data/01_data_generation/03_phase_c/{scenario_id}.json   parameters + ground truth + true harm
#         data/01_data_generation/03_phase_c_overview.csv         one row per scenario (key numbers)

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

import config as c
import dgp


def excess_log_loss(p_true, p_model):
    # Expected log loss of the model minus that of the true risk, per row
    # (= KL(p_true || p_model)). Uses p_sepsis instead of the drawn y, so
    # it has no label noise. This is the primary harm measure.
    q = np.clip(p_model, 1e-15, 1 - 1e-15)
    p = np.clip(p_true, 1e-15, 1 - 1e-15)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


model = joblib.load(c.MODEL_DIR / "sepsis_model.joblib")
c.PHASE_C_DIR.mkdir(parents=True, exist_ok=True)

overview = []
for scenario_id, scenario in c.SCENARIOS.items():
    df, drift_info = dgp.generate_stream(c.PHASE_C_SIZE, c.PHASE_C_START, c.PHASE_C_END, c.SEED_C,
                                         scenario=scenario)
    df["y_pred_proba"] = model.predict_proba(df[c.FEATURE_NAMES])[:, 1]
    df["y_pred"] = (df["y_pred_proba"] >= c.DECISION_THRESHOLD).astype(int)
    df.to_csv(c.PHASE_C_DIR / f"{scenario_id}.csv", index=False)

    # True harm to the frozen model, before/after the drift point and per window
    excess = excess_log_loss(df["p_sepsis"].to_numpy(), df["y_pred_proba"].to_numpy())
    dp = drift_info["drift_point"]
    harm = {
        "excess_log_loss_before": float(excess[:dp].mean()),
        "excess_log_loss_after": float(excess[dp:].mean()),
        "excess_log_loss_per_window": excess.reshape(-1, c.WINDOW_SIZE).mean(axis=1).round(6).tolist(),
        "note": "expected log loss of the frozen model minus that of the true risk p_sepsis",
    }

    metadata = {
        "scenario_id": scenario_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "synthetic_data_notice": "Synthetic, clinically inspired data. Not for clinical decision-making.",
        "seed": c.SEED_C,
        "observable_feature_columns": c.FEATURE_NAMES,
        "ground_truth_columns": c.GROUND_TRUTH_COLUMNS + c.SCENARIO_GROUND_TRUTH_COLUMNS,
        "model_output_columns": c.MODEL_OUTPUT_COLUMNS,
        "drift": drift_info,
        "model_harm": harm,
        "ground_truth": dgp.ground_truth(),
    }
    with open(c.PHASE_C_DIR / f"{scenario_id}.json", "w") as f:
        json.dump(metadata, f, indent=2)

    dec = drift_info["P_y_decomposition"]
    overview.append({
        "scenario_id": scenario_id, **scenario, "taxonomy": drift_info["drift_taxonomy"],
        "mechanism_description": next((e["description"] for e in drift_info["drift_events"]
                                       if e["kind"].startswith("virtual_")), ""),
        "share_treated_after": drift_info["shares_after_drift"]["treated"],
        "P_y_before": dec["P_y_before_drift_point"], "P_y_after": dec["P_y_after"],
        "dP_y_from_P_X": dec["dP_y_from_P_X"], "dP_y_from_P_y_given_X": dec["dP_y_from_P_y_given_X"],
        "excess_loss_before": harm["excess_log_loss_before"], "excess_loss_after": harm["excess_log_loss_after"],
    })

overview = pd.DataFrame(overview)
overview.to_csv(c.DATA_DIR / "03_phase_c_overview.csv", index=False)

# Check
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(overview.drop(columns=["coupling", "temporal", "mechanism", "target", "strength", "kl", "parameter_from",
                                "mechanism_description"]).round(4).to_string(index=False))
