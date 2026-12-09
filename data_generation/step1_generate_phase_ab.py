# STEP 1: Phase A (training) and Phase B (drift-free reference).
# Generated as ONE no-drift stream of 10,000 rows and split afterwards.
#
# Writes: data/01_data_generation/01_phase_a_training.csv, data/01_data_generation/02_phase_b_reference.csv,
#         data/01_data_generation/phase_ab.json (parameters, ground truth)

import json
from datetime import datetime, timezone

import pandas as pd

import config as c
import dgp

df, _ = dgp.generate_stream(c.PHASE_A_SIZE + c.PHASE_B_SIZE, c.PHASE_AB_START, c.PHASE_AB_END, c.SEED_AB)
df = df[["timestamp"] + c.FEATURE_NAMES + c.GROUND_TRUTH_COLUMNS]  # scenario columns are empty without drift

phase_a = df.iloc[:c.PHASE_A_SIZE].reset_index(drop=True)
phase_b = df.iloc[c.PHASE_A_SIZE:].reset_index(drop=True)

c.DATA_DIR.mkdir(parents=True, exist_ok=True)
phase_a.to_csv(c.DATA_DIR / "01_phase_a_training.csv", index=False)
phase_b.to_csv(c.DATA_DIR / "02_phase_b_reference.csv", index=False)

metadata = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "synthetic_data_notice": "Synthetic, clinically inspired data. Not for clinical decision-making.",
    "seed": c.SEED_AB,
    "phases": {
        "phase_a_training": {"file": "01_phase_a_training.csv", "n": len(phase_a),
                             "period": [str(phase_a["timestamp"].min()), str(phase_a["timestamp"].max())]},
        "phase_b_reference": {"file": "02_phase_b_reference.csv", "n": len(phase_b),
                              "period": [str(phase_b["timestamp"].min()), str(phase_b["timestamp"].max())]},
    },
    "ground_truth": dgp.ground_truth(),
    "observable_feature_columns": c.FEATURE_NAMES,
    "ground_truth_columns": c.GROUND_TRUTH_COLUMNS,
    "model_output_columns": c.MODEL_OUTPUT_COLUMNS,
}
with open(c.DATA_DIR / "phase_ab.json", "w") as f:
    json.dump(metadata, f, indent=2)

# Check
print(f"Phase A: {len(phase_a)} rows, Phase B: {len(phase_b)} rows")
print(f"beta_0 = {dgp.beta_0():.4f} (target prevalence {c.TARGET_PREVALENCE})")
print(f"Sepsis rate A: {phase_a['y'].mean():.3f}  B: {phase_b['y'].mean():.3f}")
print()
print("Correlation of numeric features, Phase A (relevant block correlated, height ~0):")
print(phase_a[c.NUMERIC_FEATURES].corr().round(2).to_string())
print()
print("Sepsis rate by tercile, Phase A (respiratory_rate should rise, height should be flat):")
for f in ["respiratory_rate", "height"]:
    tercile = pd.qcut(phase_a[f], 3, labels=["low", "mid", "high"])
    print(f"  {f:<17}", phase_a.groupby(tercile, observed=True)["y"].mean().round(3).to_dict())
