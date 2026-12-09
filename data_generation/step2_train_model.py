# STEP 2: train the production model once on Phase A and freeze it.
# The model gets all eight features and has to learn by itself which ones
# matter. It is never retrained: Phase B and every Phase C scenario are
# scored with this exact model.
#
# Reads:  data/01_data_generation/01_phase_a_training.csv, data/01_data_generation/02_phase_b_reference.csv
# Writes: data/01_data_generation/model/sepsis_model.joblib, data/01_data_generation/model/sepsis_model.json,
#         y_pred_proba / y_pred added to both CSVs

import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import config as c


def build_model():
    preprocess = ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), c.CATEGORICAL_FEATURES),
         ("numeric", "passthrough", c.NUMERIC_FEATURES)],
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocess", preprocess),
                     ("classifier", GradientBoostingClassifier(random_state=c.MODEL_SEED))])


def score(df, model):
    df = df.copy()
    df["y_pred_proba"] = model.predict_proba(df[c.FEATURE_NAMES])[:, 1]
    df["y_pred"] = (df["y_pred_proba"] >= c.DECISION_THRESHOLD).astype(int)
    return df


def feature_importances(model):
    # One-hot importances summed back onto their source feature.
    encoded = model.named_steps["preprocess"].get_feature_names_out()
    raw = model.named_steps["classifier"].feature_importances_
    totals = dict.fromkeys(c.FEATURE_NAMES, 0.0)
    for name, imp in zip(encoded, raw):
        source = name if name in totals else next(f for f in c.CATEGORICAL_FEATURES if name.startswith(f + "_"))
        totals[source] += float(imp)
    return totals


phase_a = pd.read_csv(c.DATA_DIR / "01_phase_a_training.csv", parse_dates=["timestamp"])
phase_b = pd.read_csv(c.DATA_DIR / "02_phase_b_reference.csv", parse_dates=["timestamp"])
phase_a = phase_a.drop(columns=c.MODEL_OUTPUT_COLUMNS, errors="ignore")  # in case step 2 is re-run
phase_b = phase_b.drop(columns=c.MODEL_OUTPUT_COLUMNS, errors="ignore")

model = build_model()
model.fit(phase_a[c.FEATURE_NAMES], phase_a["y"])
phase_a, phase_b = score(phase_a, model), score(phase_b, model)

reference_metrics = {
    "auc": roc_auc_score(phase_b["y"], phase_b["y_pred_proba"]),
    "log_loss": log_loss(phase_b["y"], phase_b["y_pred_proba"]),
    "accuracy": accuracy_score(phase_b["y"], phase_b["y_pred"]),
    "brier_score": brier_score_loss(phase_b["y"], phase_b["y_pred_proba"]),
    "auc_true_probability": roc_auc_score(phase_b["y"], phase_b["p_sepsis"]),  # Bayes reference
}

c.MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, c.MODEL_DIR / "sepsis_model.joblib")
metadata = {
    "model_type": "Pipeline(OneHotEncoder for categoricals -> GradientBoostingClassifier)",
    "sklearn_params": model.named_steps["classifier"].get_params(),
    "decision_threshold": c.DECISION_THRESHOLD,
    "frozen_at": datetime.now(timezone.utc).isoformat(),
    "trained_on": {"file": "01_phase_a_training.csv", "n": len(phase_a), "prevalence": float(phase_a["y"].mean())},
    "reference": {"file": "02_phase_b_reference.csv", "n": len(phase_b)},
    "feature_importances": feature_importances(model),
    "reference_metrics": reference_metrics,
}
with open(c.MODEL_DIR / "sepsis_model.json", "w") as f:
    json.dump(metadata, f, indent=2)

phase_a.to_csv(c.DATA_DIR / "01_phase_a_training.csv", index=False)
phase_b.to_csv(c.DATA_DIR / "02_phase_b_reference.csv", index=False)

# Check
print("Phase B (out-of-sample) metrics:")
for k, v in reference_metrics.items():
    print(f"  {k:<22} {v:.4f}")
print()
print("Feature importances (relevant features should rank above irrelevant ones):")
for name, imp in sorted(metadata["feature_importances"].items(), key=lambda kv: -kv[1]):
    print(f"  {name:<20} {imp:.3f}  ({'relevant' if name in c.RELEVANT_FEATURES else 'irrelevant'})")
