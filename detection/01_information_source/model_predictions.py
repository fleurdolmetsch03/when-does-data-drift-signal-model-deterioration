# Information source "Model Predictions": the frozen sepsis model's predicted
# class probabilities for a window.
#
# The model only ever receives the output of input_data.get_input_data, i.e.
# the eight observable features - never labels. Predictions are recomputed
# from the frozen model rather than read from the y_pred_proba column, so
# this also works for newly generated replicates that have no such column.
#
# Returns the full probability vector (column 0: P(no sepsis), column 1:
# P(sepsis)); turning it into a representation (BBSDs, BBSDh, entropy, ...)
# is the job of the representation scripts.
#
# Own integration code (no external source).

from pathlib import Path

import joblib

from input_data import FEATURE_NAMES

MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "01_data_generation" / "model" / "sepsis_model.joblib"


def load_frozen_model(path=MODEL_PATH):
    return joblib.load(path)


def get_model_predictions(X, model):
    if list(X.columns) != FEATURE_NAMES:
        raise ValueError("Pass the output of input_data.get_input_data (the eight feature columns only).")
    return model.predict_proba(X)
