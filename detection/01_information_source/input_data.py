# Information source "Input Data (X)": the observable patient features of a
# window, exactly as a detector in deployment would see them.
#
# Only the eight feature columns are returned. Ground-truth columns
# (p_sepsis, y, treated, new_group, p_sepsis_old_function) and model outputs are never passed
# on, so a detector built on this source cannot access labels.
#
# Own integration code (no external source).

import importlib.util
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[2]

# The data generation config is the single definition of the feature set. Loaded by
# path under a unique name, since several files in the project are called
# config.py.
_spec = importlib.util.spec_from_file_location(
    "data_generation_config", CODE_DIR / "data_generation" / "config.py"
)
_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_config)

FEATURE_NAMES = _config.FEATURE_NAMES  # 5 relevant + 3 irrelevant, in this order


def get_input_data(df):
    missing = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return df[FEATURE_NAMES].reset_index(drop=True).copy()
