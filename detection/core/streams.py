# Data streams for calibration and evaluation: one stream per replicate,
# generated with the data generator in data_generation/ (dgp.py, config.py)
# - only the seed is overridden. Nothing in the generator or its
# configuration is changed.
#
# Seeds: numpy SeedSequence with one fixed root
# entropy. Every seed is derived directly from its "address"
# (purpose, replicate), so it does not depend on the order in which seeds
# are requested:
#   purpose 0 = calibration data, 1 = evaluation data (no drift),
#           2 = evaluation data (drift scenarios, shared by all scenarios
#               within a replicate -> paired comparison),
#           10 + purpose = representation fitting (SRP projection),
#           20 + purpose = randomness inside statistics (C2ST, D3, SPLL, IBDD,
#                          chi-squared fallback), one seed per detector,
#           3 = stream-level calibration data, 4 = stream-level validation data
#               (independent no-drift streams, stream-level calibration),
#           30 = bootstrap of the calibrated thresholds,
#           31 = bootstrap of the stream-level thresholds.
# The data generator uses seed s for Phase A+B (internally also s + 1, and it
# draws s + 4, s + 5 without using them) and s + 100 for Phase C (internally
# s + 100 ... s + 106: regime, group, treatment, heart-rate cut and the noise
# of the dependency mechanism, see dgp.py).
#
# Window layout:
#   Phase A (rows 0-5,999)       -> fitting representations
#   reference = Phase B rows 0-499 (fixed reference window)
#   test windows = Phase C in 20 non-overlapping windows of 500 rows;
#   windows 0-9 lie before the drift point, 10-19 after it.

import sys
from pathlib import Path

import numpy as np

GENERATION_DIR = Path(__file__).resolve().parents[2] / "data_generation"
sys.path.insert(0, str(GENERATION_DIR))

import config as c  # noqa: E402
import dgp  # noqa: E402

PHASE_A_SIZE = c.PHASE_A_SIZE
REFERENCE_SIZE = 500
WINDOW_SIZE = c.WINDOW_SIZE
WINDOW_STRIDE = 500
N_WINDOWS = c.PHASE_C_SIZE // WINDOW_STRIDE
DRIFT_WINDOW = int(round(c.DRIFT_POINT_FRACTION * c.PHASE_C_SIZE)) // WINDOW_STRIDE
SCENARIOS = list(c.SCENARIOS)
PHASE_C_OFFSET = c.SEED_C - c.SEED_AB  # 100

ROOT_ENTROPY = 20261019
PURPOSES = {"calibration": 0, "eval_no_drift": 1, "eval_drift": 2,
            "calibration_stream": 3, "validation_stream": 4}  # 3, 4: stream-level calibration
GENERATOR_SEED_OFFSETS = (0, 1, 4, 5) + tuple(PHASE_C_OFFSET + k for k in range(7))
MAIN_DATASET_SEEDS = {c.SEED_AB + k for k in GENERATOR_SEED_OFFSETS}


def derive_seed(*address):
    """63-bit integer seed for a given address, e.g. derive_seed(0, 17)."""
    state = np.random.SeedSequence(ROOT_ENTROPY, spawn_key=tuple(address)).generate_state(1, dtype=np.uint64)[0]
    return int(state >> np.uint64(1))


def data_seed(purpose, replicate):
    return derive_seed(PURPOSES[purpose], replicate)


def representation_seed(purpose, replicate):
    # 32-bit, because scikit-learn (SRP) only accepts seeds in [0, 2**32 - 1]
    address = (10 + PURPOSES[purpose], replicate)
    return int(np.random.SeedSequence(ROOT_ENTROPY, spawn_key=address).generate_state(1, dtype=np.uint32)[0])


def statistic_seed(purpose, replicate, detector_name):
    # One seed per detector, derived from its name, so that a detector's
    # random draws do not depend on the other detectors.
    return derive_seed(20 + PURPOSES[purpose], replicate, *detector_name.encode())


def check_seeds_unique(seeds):
    """All generator seeds (s + GENERATOR_SEED_OFFSETS) must be distinct and not the main dataset's."""
    used = [s + k for s in seeds for k in GENERATOR_SEED_OFFSETS]
    if len(used) != len(set(used)):
        raise ValueError("Generator seeds collide between replicates.")
    if MAIN_DATASET_SEEDS & set(used):
        raise ValueError("A replicate seed collides with the main dataset's seed.")


class Stream:
    """One replicate: Phase A, the fixed reference window and Phase C per scenario."""

    def __init__(self, seed):
        self.seed = seed
        ab, _ = dgp.generate_stream(c.PHASE_A_SIZE + c.PHASE_B_SIZE, c.PHASE_AB_START, c.PHASE_AB_END, seed)
        self.phase_a = ab.iloc[:PHASE_A_SIZE].reset_index(drop=True)
        phase_b = ab.iloc[PHASE_A_SIZE:].reset_index(drop=True)
        self.reference = phase_b.iloc[:REFERENCE_SIZE].reset_index(drop=True)

    def windows(self, scenario_id):
        phase_c, drift_gt = dgp.generate_stream(c.PHASE_C_SIZE, c.PHASE_C_START, c.PHASE_C_END,
                                                self.seed + PHASE_C_OFFSET, scenario=c.SCENARIOS[scenario_id])
        windows = [
            phase_c.iloc[start:start + WINDOW_SIZE].reset_index(drop=True)
            for start in range(0, len(phase_c) - WINDOW_SIZE + 1, WINDOW_STRIDE)
        ]
        return windows, drift_gt
