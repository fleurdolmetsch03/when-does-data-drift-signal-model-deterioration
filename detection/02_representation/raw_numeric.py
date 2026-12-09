# Representation "Raw X (numeric)": the numeric observable features of a
# window, unchanged.
#
# Corresponds to Rabanser et al.'s "NoRed" option (failing-loudly, commit
# 42afd11, shift_reductor.py L90-91: `return X`): no scaling, no fitting, no
# dimensionality reduction. Additionally, only the six numeric features are
# kept (age, heart_rate, respiratory_rate, systolic_bp, temperature, height);
# the categorical features eye_color and administrative_code are dropped,
# because tests such as KS need continuous inputs.
#
# Input: the output of 01_information_source/input_data.get_input_data.
# Output: numpy array (n_rows, 6), columns in NUMERIC_FEATURES order.
#
# Own integration code (no fitting step, so no Phase A data needed).

import importlib.util
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]

# Feature lists come from the data generation config (single definition). Loaded by
# path under a unique name, since several files in the project are called
# config.py.
_spec = importlib.util.spec_from_file_location(
    "data_generation_config", CODE_DIR / "data_generation" / "config.py"
)
_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_config)

NUMERIC_FEATURES = _config.NUMERIC_FEATURES


def raw_numeric(X):
    missing = [f for f in NUMERIC_FEATURES if f not in X.columns]
    if missing:
        raise ValueError(f"Missing numeric feature columns: {missing}")
    return X[NUMERIC_FEATURES].to_numpy(dtype=float)
