# Checks of the methodological guarantees of the experiment (thesis,
# Chapter 3), on a mini run in a temporary folder (about 10 seconds).
#
# Needs the frozen model, i.e. run data_generation/step1-step2 first.
# Usage (from the repository root):   python3 -m unittest discover tests -v

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "detection"), str(ROOT / "detection" / "core")]

from detectors import build_configurations  # noqa: E402
from registry import SourceContext  # noqa: E402
from streams import (DRIFT_WINDOW, N_WINDOWS, Stream, c, data_seed, representation_seed,  # noqa: E402
                     statistic_seed)
from validate import check, validate_all  # noqa: E402

# Small scenario set for the mini evaluation: no drift, pure concept drift,
# both twin pairs and one pure covariate shift.
MINI_SCENARIOS = ["C00_no_drift", "C_concept_t0.6", "V_treatment_shift", "M_coupled_t0.3",
                  "V_population_shift", "M_separated_t0.3", "V_location_relevant_s2"]


def cfg(rep, stat):
    return {"id": f"{rep}__{stat}", "representation": rep, "statistic": stat}


class TestDetectors(unittest.TestCase):

    def test_twelve_valid_detectors(self):
        configurations = validate_all(build_configurations())  # raises if any is invalid
        self.assertEqual(len(configurations), 12)

    def test_rules_reject_invalid_combinations(self):
        # thesis, Section 3.5: rule 1 data type, rule 2 redundancy, rule 3 units
        expected = {("bbsdh", "ks"): "rule 1",
                    ("raw_numeric_standardized", "ks"): "rule 2",
                    ("raw_numeric", "wasserstein"): "rule 3"}
        for (rep, stat), rule in expected.items():
            self.assertTrue(any(r.startswith(rule) for r in check(cfg(rep, stat))), (rep, stat))

    def test_detectors_never_see_labels(self):
        X = SourceContext().get("input_data", Stream(data_seed("calibration", 0)).reference)
        for col in ("y", "p_sepsis", "y_pred", "y_pred_proba", "timestamp"):
            self.assertNotIn(col, X.columns)


class TestStreams(unittest.TestCase):

    def test_seeds_depend_only_on_their_address(self):
        later_first = [data_seed("eval_drift", r) for r in (3, 2, 1)]
        self.assertEqual(later_first[::-1], [data_seed("eval_drift", r) for r in (1, 2, 3)])
        self.assertNotEqual(statistic_seed("calibration", 0, "C2ST"), statistic_seed("calibration", 0, "D3"))
        self.assertNotEqual(representation_seed("calibration", 0), representation_seed("eval_drift", 0))

    def test_drift_starts_at_window_10(self):
        windows, drift_gt = Stream(data_seed("calibration", 0)).windows("V_population_shift")
        self.assertEqual((len(windows), DRIFT_WINDOW), (N_WINDOWS, 10))
        self.assertEqual(drift_gt["drift_events"][0]["change_point_index"] // 500, DRIFT_WINDOW)


class TestMiniRun(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from run_1_calibration import main as calibrate
        from run_2_evaluation import main as evaluate
        cls.tmp = tempfile.TemporaryDirectory()
        calibrate(n_streams=2, n_boot=20, out_root=cls.tmp.name)
        cls.df = evaluate(n_streams=2, scenarios=MINI_SCENARIOS, out_root=cls.tmp.name)
        cls.scores = cls.df.pivot_table(index=["detector", "replicate", "window"], columns="scenario", values="score")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_scenarios_identical_before_drift(self):
        pre = self.scores[self.scores.index.get_level_values("window") < DRIFT_WINDOW]
        for s in MINI_SCENARIOS:
            np.testing.assert_array_equal(pre[s], pre["C00_no_drift"], err_msg=s)

    def test_pure_concept_drift_and_twins_are_invisible(self):
        # identical P(X) -> identical scores in every window (thesis, Sections 4.1 and 4.3)
        for a, b in [("C00_no_drift", "C_concept_t0.6"), ("V_treatment_shift", "M_coupled_t0.3"),
                     ("V_population_shift", "M_separated_t0.3")]:
            np.testing.assert_array_equal(self.scores[a], self.scores[b], err_msg=f"{a} vs {b}")

    def test_alarm_is_score_above_threshold(self):
        self.assertTrue((self.df["alarm"] == (self.df["score"] > self.df["threshold"])).all())

    def test_evaluation_never_reuses_calibration_data(self):
        out = Path(self.tmp.name)
        calib = json.loads((out / "calibration" / "calibration_run.json").read_text())["data_seeds"]
        evaluation = json.loads((out / "evaluation" / "evaluation_run.json").read_text())["data_seeds"]
        self.assertFalse(set(calib) & set(evaluation))

    def test_taxonomy_follows_the_scenario_definition(self):
        taxonomy = self.df.drop_duplicates("scenario").set_index("scenario")["drift_taxonomy"]
        names = {(False, False): "no_drift", (True, False): "virtual_drift",
                 (False, True): "real_concept_drift", (True, True): "mixed_drift"}
        for sid in MINI_SCENARIOS:
            s = c.SCENARIOS[sid]
            feature_drift = s["coupling"] != "none" or bool(s["mechanism"])
            self.assertEqual(taxonomy[sid], names[(feature_drift, s["theta"] > 0)], sid)


if __name__ == "__main__":
    unittest.main()
