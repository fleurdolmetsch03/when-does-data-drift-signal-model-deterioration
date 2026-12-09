# STEP 4: checks that the generated data does what the design says.
# Reads the files from steps 1-3; changes nothing. Prints one line per check.

import json

import numpy as np
import pandas as pd

import config as c
import dgp

failures = []


def check(name, ok):
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}")
    if not ok:
        failures.append(name)


def load(scenario_id):
    return pd.read_csv(c.PHASE_C_DIR / f"{scenario_id}.csv")


def info(scenario_id):
    with open(c.PHASE_C_DIR / f"{scenario_id}.json") as f:
        return json.load(f)["drift"]


phase_a = pd.read_csv(c.DATA_DIR / "01_phase_a_training.csv")
phase_b = pd.read_csv(c.DATA_DIR / "02_phase_b_reference.csv")
base = load("C00_no_drift")
dp = int(round(c.DRIFT_POINT_FRACTION * c.PHASE_C_SIZE))
pre, post = slice(0, dp), slice(dp, None)
F = c.FEATURE_NAMES

print("Phase A / B")
check("sizes 6,000 / 4,000", len(phase_a) == c.PHASE_A_SIZE and len(phase_b) == c.PHASE_B_SIZE)
check("sepsis rate A and B within 0.13-0.17", all(0.13 < d["y"].mean() < 0.17 for d in (phase_a, phase_b)))
check("model columns present", all(col in d for d in (phase_a, phase_b) for col in c.MODEL_OUTPUT_COLUMNS))

print("No drift (C00)")
# "treated" marks who falls under the protocol after the drift point; in C00
# the protocol has no effect (theta = 0, no heart-rate cut), so nothing changes.
check("nobody in the new group", base["new_group"].sum() == 0)
check("p_sepsis == original risk function", np.array_equal(base["p_sepsis"], base["p_sepsis_old_function"]))

print("All scenarios (common random numbers)")
for sid in c.SCENARIOS:
    df = load(sid)
    s = c.SCENARIOS[sid]
    if s["temporal"] == "abrupt":
        check(f"{sid}: rows before the drift point identical to C00", df.iloc[pre].equals(base.iloc[pre]))
    else:
        check(f"{sid}: nobody treated before the drift point", df["treated"].iloc[pre].sum() == 0)
    untreated = df["treated"] == 0
    check(f"{sid}: untreated patients keep the original risk function",
          np.array_equal(df.loc[untreated, "p_sepsis"], df.loc[untreated, "p_sepsis_old_function"]))
    if s["theta"] == 0:
        check(f"{sid}: theta = 0 -> no P(y|X) change",
              np.array_equal(df["p_sepsis"], df["p_sepsis_old_function"]))
    if s["coupling"] == "none" and not s["mechanism"]:
        check(f"{sid}: features identical to C00 (no P(X) change)", df[F].equals(base[F]))
    if s["mechanism"]:
        feature = c.MECHANISM_TARGETS[s["target"]]
        others = [f for f in F if f != feature]
        check(f"{sid}: only {feature} differs from C00", df[others].equals(base[others])
              and not df[feature].iloc[post].equals(base[feature].iloc[post]))
        event = info(sid)["drift_events"][0]
        if s.get("parameter_from"):  # Block 4: same parameter as the relevant scenario
            matched = info(f"V_{s['mechanism']}_relevant_s{s['strength']}")["drift_events"][0]["parameter"]
            check(f"{sid}: parameter {event['parameter']:.4f} = heart-rate parameter {matched:.4f}",
                  event["parameter"] == matched)
        else:
            check(f"{sid}: latent KL {event['latent_kl_check']:.4f} = target {s['kl']}",
                  abs(event["latent_kl_check"] - s["kl"]) < 1e-4)
        before, after = base[feature].iloc[post], df[feature].iloc[post]
        if s["mechanism"] == "location":
            check(f"{sid}: mean shift close to the parameter",
                  abs((after.mean() - before.mean()) / c.NUMERIC_SPECS[feature]["std"] - event["parameter"]) < 0.02)
        if s["mechanism"] == "scale":
            check(f"{sid}: SD ratio close to the parameter", abs(after.std() / before.std() - event["parameter"]) < 0.05)
        if s["mechanism"] == "dependency":
            check(f"{sid}: marginal of {feature} unchanged (mean, SD within 5 %)",
                  abs(after.mean() - before.mean()) < 0.05 * c.NUMERIC_SPECS[feature]["std"]
                  and abs(after.std() / before.std() - 1) < 0.05)
        if s["mechanism"] == "mixture":
            g = df["new_group"] == 1
            check(f"{sid}: subgroup share ~{c.MIXTURE_SHARE:.0%} and only the subgroup changed",
                  abs(g.iloc[post].mean() - c.MIXTURE_SHARE) < 0.03
                  and df.loc[~g, feature].equals(base.loc[~g, feature]))
    if s["coupling"] == "coupled":
        t = df["treated"] == 1
        cut = base.loc[t, "heart_rate"] - df.loc[t, "heart_rate"]
        check(f"{sid}: treated heart rate lowered by {c.DELTA_BPM_MIN:g}-{c.DELTA_BPM_MAX:g} bpm, all else as C00",
              cut.between(c.DELTA_BPM_MIN - 1e-9, c.DELTA_BPM_MAX + 1e-9).all()
              and df.loc[t, F].drop(columns="heart_rate").equals(base.loc[t, F].drop(columns="heart_rate"))
              and df.loc[~t, F].equals(base.loc[~t, F]))
        check(f"{sid}: mean cut close to the distribution mean ({dgp.delta_hr_distribution().mean():.2f} bpm)",
              abs(cut.mean() - dgp.delta_hr_distribution().mean()) < 0.2)
    if s["coupling"] == "separated":
        g = df["new_group"] == 1
        mu = dgp.new_group_shift()
        hr_shift = mu[F.index("heart_rate")] * c.NUMERIC_SPECS["heart_rate"]["std"]
        sbp_shift = mu[F.index("systolic_bp")] * c.NUMERIC_SPECS["systolic_bp"]["std"]
        check(f"{sid}: only the new group differs from C00; heart rate ~{hr_shift:.1f} bpm, "
              f"systolic BP ~{sbp_shift:+.1f} mmHg",
              df.loc[~g, F].equals(base.loc[~g, F])
              and abs(df.loc[g, "heart_rate"].mean() - base.loc[g, "heart_rate"].mean() - hr_shift) < 1.5
              and abs(df.loc[g, "systolic_bp"].mean() - base.loc[g, "systolic_bp"].mean() - sbp_shift) < 2.0)
    d = info(sid)["P_y_decomposition"]
    check(f"{sid}: dP(y) decomposition adds up",
          np.isclose(d["dP_y_from_P_X"] + d["dP_y_from_P_y_given_X"], d["P_y_after"] - d["P_y_after_without_change"]))

print("Treatment assignment")
# Treatment probability follows sigmoid((HR before - center) / scale): compare
# the share treated per heart-rate bin with the mean probability in the bin
# (pure concept drift: observed heart rate = heart rate before treatment).
cd = load(f"C_concept_t{max(c.CONCEPT_THETAS):.1f}").iloc[post]
bins = pd.qcut(cd["heart_rate"], 10)
observed = cd.groupby(bins, observed=True)["treated"].mean()
expected = dgp.treatment_probability(cd["heart_rate"]).groupby(bins, observed=True).mean()
n_bin = cd.groupby(bins, observed=True).size()
se = np.sqrt(expected * (1 - expected) / n_bin)
check("share treated per heart-rate decile within 4 standard errors of P(treated)",
      ((observed - expected).abs() < 4 * se).all())

print("Relevance of the Block 2 mechanisms (true harm, for information)")
ov = pd.read_csv(c.DATA_DIR / "03_phase_c_overview.csv").set_index("scenario_id")
for sid, s in c.SCENARIOS.items():
    if s["mechanism"] and s["strength"] == len(c.STRENGTH_LEVELS_KL):
        print(f"  {sid:32s} excess log loss before {ov.loc[sid, 'excess_loss_before']:.4f}  "
              f"after {ov.loc[sid, 'excess_loss_after']:.4f}")

print("Gradual drift")
if "gradual" not in c.TEMPORAL_FORMS:
    print("  skipped (gradual not in TEMPORAL_FORMS)")
else:
    g = load("M_coupled_gradual_t0.6")  # only if a gradual variant is added
    share = g["treated"].iloc[post].to_numpy().reshape(-1, c.WINDOW_SIZE).mean(axis=1)
    check("share treated rises over the transition and then stays",
          share[0] < share[1] < share[2] < share[3] <= share[4] + 0.05)

print()
print(f"{len(failures)} failed" if failures else "All checks passed.")
