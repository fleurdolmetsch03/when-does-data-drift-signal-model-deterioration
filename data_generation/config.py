# Single source of truth for every parameter of the data generation.
# All scripts in this folder read from here; nothing is set anywhere else.
# ALL DATA IS SYNTHETIC: the risk process is clinically inspired, not a
# validated sepsis definition, and not meant for clinical decision-making.

from pathlib import Path

# Repository root (this file is in data_generation/). data/ sits at that
# level so that the detection stage can use it too.
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "01_data_generation"
PHASE_C_DIR = DATA_DIR / "03_phase_c"
MODEL_DIR = DATA_DIR / "model"

# ---------------------------------------------------------------------------
# 1. Features
# ---------------------------------------------------------------------------
# Eight observable features in two groups. RELEVANT_FEATURES enter the risk
# function and are correlated through a shared severity factor.
# IRRELEVANT_FEATURES are structurally independent of everything else and
# never enter the risk function.
RELEVANT_FEATURES = ["age", "heart_rate", "respiratory_rate", "systolic_bp", "temperature"]
IRRELEVANT_FEATURES = ["height", "eye_color", "administrative_code"]
FEATURE_NAMES = RELEVANT_FEATURES + IRRELEVANT_FEATURES

CATEGORICAL_FEATURES = ["eye_color", "administrative_code"]
NUMERIC_FEATURES = ["age", "heart_rate", "respiratory_rate", "systolic_bp", "temperature", "height"]

# Numeric features: value = clip(mean + std * z, clip). mean/std are also the
# fixed reference used to standardise the features inside the risk function.
NUMERIC_SPECS = {
    "age": dict(mean=60.0, std=15.0, clip=[18.0, 105.0], unit="years"),
    "heart_rate": dict(mean=85.0, std=15.0, clip=[30.0, 220.0], unit="bpm"),
    "respiratory_rate": dict(mean=18.0, std=4.0, clip=[6.0, 60.0], unit="breaths/min"),
    "systolic_bp": dict(mean=125.0, std=20.0, clip=[50.0, 250.0], unit="mmHg"),
    "temperature": dict(mean=37.0, std=0.6, clip=[33.0, 42.5], unit="degC"),
    "height": dict(mean=170.0, std=10.0, clip=[130.0, 215.0], unit="cm"),
}

# Categorical features: baseline category probabilities, read off a
# standard-normal latent via inverse-CDF cut points (Gaussian copula).
CATEGORICAL_SPECS = {
    "eye_color": dict(
        categories=["brown", "blue", "hazel", "green", "gray"],
        probabilities=[0.45, 0.27, 0.13, 0.10, 0.05],
    ),
    "administrative_code": dict(
        categories=["ADM01", "ADM02", "ADM03", "ADM04", "ADM05", "ADM06"],
        probabilities=[1 / 6] * 6,
    ),
}

# Signed loadings on the shared severity factor. Latent correlation of two
# relevant features = product of their loadings (e.g. HR/RR 0.70 * 0.65).
SEVERITY_LOADINGS = {
    "age": 0.30,
    "heart_rate": 0.70,
    "respiratory_rate": 0.65,
    "systolic_bp": -0.55,
    "temperature": 0.45,
}

# ---------------------------------------------------------------------------
# 2. Risk function P(y=1|X)
# ---------------------------------------------------------------------------
# p_sepsis = sigmoid(beta_0 + 0.3*age + 0.6*heart_rate + 0.7*respiratory_rate
#                    - 0.5*systolic_bp + 0.35*temperature^2)
# on the reference-standardised scale. beta_0 is not set by hand: dgp.py
# calibrates it so that the no-drift prevalence equals TARGET_PREVALENCE
# (resolves to about -2.768).
BETAS = [0.3, 0.6, 0.7, -0.5, 0.35]  # in RELEVANT_FEATURES order
TARGET_PREVALENCE = 0.15

# Fixed Monte Carlo sample for the beta_0 calibration, separate from every
# phase seed, so all phases and scenarios share the same intercept.
CALIBRATION_SEED = 20260101
CALIBRATION_SAMPLES = 400_000

# ---------------------------------------------------------------------------
# 3. Phases
# ---------------------------------------------------------------------------
# A = training (6,000), B = drift-free reference (4,000), C = monitoring
# (10,000; the drift starts at its midpoint). A and B are generated as one
# stream and split afterwards; C continues it with its own seed.
PHASE_A_SIZE = 6000
PHASE_B_SIZE = 4000
PHASE_AB_START, PHASE_AB_END = "2025-01-01", "2025-12-31"
SEED_AB = 42

PHASE_C_SIZE = 10000
PHASE_C_START, PHASE_C_END = "2026-01-01", "2026-12-31"
# Distinct from SEED_AB, but shared by ALL scenarios (common random
# numbers): every scenario sees the same patients up to its own mechanism.
SEED_C = SEED_AB + 100
DRIFT_POINT_FRACTION = 0.5  # drift starts at row 5,000 of Phase C

# Window layout used by the detection pipeline (20 windows of 500 rows,
# windows 10-19 after the drift point). Only used here to report the
# true harm per window.
WINDOW_SIZE = 500

# ---------------------------------------------------------------------------
# 4. Frozen model
# ---------------------------------------------------------------------------
MODEL_SEED = 42
DECISION_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# 5. Drift scenarios
# ---------------------------------------------------------------------------
# 5a. Treatment story (Blocks 1 and 3)
# From the drift point on, patients are treated with probability
# P(treated) = sigmoid((heart rate BEFORE treatment - TREATMENT_CENTER_BPM)
# / TREATMENT_SCALE_BPM), i.e. 50 % at 90 bpm, smoothly rising with the heart
# rate (no hard cut-off).
TREATMENT_CENTER_BPM = 90.0
TREATMENT_SCALE_BPM = 10.0

# Protective effect theta (concept drift): the treated patients' risk logit
# falls by theta * max(z_HR(before treatment), 0). theta = 0.6 removes their
# heart-rate-related excess risk completely. The max(., 0) is needed since
# treatment is probabilistic: a treated patient with a below-average heart
# rate (z < 0) has no heart-rate excess risk, so the treatment must not
# raise their risk.
CONCEPT_THETAS = [0.3, 0.6]  # Block 1: pure concept drift
TWIN_THETA = 0.3             # Block 3: mixed drift vs. its virtual twin

# Coupled: the treatment also lowers each treated patient's heart rate by an
# individual amount Delta_HR ~ TruncatedNormal(loc, sd) on [min, max] bpm
# (P(X) change, one cause). Assumption (A): the lowered
# heart rate lowers the true risk via the unchanged risk function, so this
# part changes P(X) but not P(y|X). loc = 12 so that the heart-rate shift is
# clearly visible; the bounds [0, 24] = loc +- 4 sd barely truncate, so the
# mean is ~12 bpm.
DELTA_BPM_LOC = 12.0
DELTA_BPM_SD = 3.0
DELTA_BPM_MIN, DELTA_BPM_MAX = 0.0, 24.0

# Separated: the treatment changes no feature (same protective effect theta).
# Independently, a share PI_NEW of patients comes from a less severely ill
# group: drawn like everyone else, but with a lower severity factor, i.e.
# latent mean shifted along -loadings by Mahalanobis distance NEW_GROUP_D
# (lower heart rate, respiratory rate, temperature and age, higher systolic
# BP; correlations as in the original generation). NEW_GROUP_D gives the
# same KL(new || old) of the latent
# distribution as the coupled shift (0.097).
PI_NEW = 0.2
NEW_GROUP_D = 1.645

# 5b. Virtual-drift mechanisms (Block 2, the empirical core): pure P(X)
# changes, P(y|X) unchanged (theta = 0, no treatment effect). Each mechanism
# acts on ONE feature of the latent state, so the four forms are directly
# comparable:
#   relevant   -> heart_rate (enters the risk function; model gets worse)
#   irrelevant -> height     (never enters the risk function)
# Forms:
#   location   - the feature's mean moves up by a (latent SD units)
#   scale      - the feature's spread grows by the factor s (> 1)
#   dependency - the feature's correlations change, its marginal stays
#                N(0, 1): z' = r z + sqrt(1 - r^2) e, where e is independent
#                noise (relevant: heart rate decouples from the severity
#                factor, r < 0 flips the sign) or the latent of
#                DEPENDENCY_PARTNER (irrelevant: height becomes correlated
#                with age; the relevant features themselves stay unchanged)
#   mixture    - a share MIXTURE_SHARE of patients comes from a subgroup whose
#                feature mean is higher by d (latent SD units)
# Strength: each level is a target KL(new || old) of the 8-dim latent
# distribution, the same yardstick as the coupled / separated arms
# (KL 0.097). dgp.virtual_parameter() solves for a, s, r or d.
MECHANISMS = ["location", "scale", "dependency", "mixture"]
MECHANISM_TARGETS = {"relevant": "heart_rate", "irrelevant": "height"}
DEPENDENCY_PARTNER = {"irrelevant": "age"}
STRENGTH_LEVELS_KL = [0.025, 0.05, 0.10]  # levels s1, s2, s3
MIXTURE_SHARE = 0.2                       # same share as PI_NEW

# Gradual drift (Gama et al. 2014): a patient falls under the new regime
# with probability q(t), rising linearly from 0 to 1 over TRANSITION_ROWS.
# Not used in this study (abrupt drift only); kept so that a gradual variant
# can be added later.
TRANSITION_ROWS = 2000
TEMPORAL_FORMS = ["abrupt"]


# 5c. Sensitivity analysis (Block 4): marginal matching instead of KL
# matching. At equal latent KL, height (independent of everything) gets a
# larger marginal shift than heart rate (correlated with the severity
# factor), e.g. location s2: 0.316 vs. 0.265 SD. In Block 4, height gets
# exactly the heart-rate parameter of the s2 scenario (same standardised
# marginal change); its latent KL is then below 0.05.
MARGINAL_CONTROL_MECHANISMS = ["location", "scale", "mixture"]
MARGINAL_CONTROL_STRENGTH = 2


def _scenario(block, coupling="none", theta=0.0, mechanism=None, target=None, strength=None,
              parameter_from=None):
    # parameter_from = "relevant": take the mechanism parameter of the
    # relevant feature at this strength instead of solving for the target KL.
    return dict(block=block, coupling=coupling, theta=theta, temporal="abrupt", mechanism=mechanism,
                target=target, strength=strength,
                kl=STRENGTH_LEVELS_KL[strength - 1] if strength and not parameter_from else None,
                parameter_from=parameter_from)


def build_scenarios():
    # Block 1, control (Part A): no drift + pure concept drift
    scenarios = {"C00_no_drift": _scenario("1_control")}
    for theta in CONCEPT_THETAS:
        scenarios[f"C_concept_t{theta:.1f}"] = _scenario("1_control", theta=theta)
    # Block 2, main part (Part B): 4 mechanisms x relevant/irrelevant x 3 strengths
    for mechanism in MECHANISMS:
        for target in MECHANISM_TARGETS:
            for level in range(1, len(STRENGTH_LEVELS_KL) + 1):
                scenarios[f"V_{mechanism}_{target}_s{level}"] = _scenario(
                    "2_mechanisms", mechanism=mechanism, target=target, strength=level)
    # Block 3, counter-check (Part C): mixed drift and its virtual twin
    # (identical P(X), theta = 0) for both causal arms
    scenarios["V_treatment_shift"] = _scenario("3_twins", coupling="coupled")
    scenarios[f"M_coupled_t{TWIN_THETA:.1f}"] = _scenario("3_twins", coupling="coupled", theta=TWIN_THETA)
    scenarios["V_population_shift"] = _scenario("3_twins", coupling="separated")
    scenarios[f"M_separated_t{TWIN_THETA:.1f}"] = _scenario("3_twins", coupling="separated", theta=TWIN_THETA)
    # Block 4, sensitivity analysis: height with the heart-rate parameter
    for mechanism in MARGINAL_CONTROL_MECHANISMS:
        s = MARGINAL_CONTROL_STRENGTH
        scenarios[f"V_{mechanism}_irrelevant_mmatch_s{s}"] = _scenario(
            "4_marginal_matching", mechanism=mechanism, target="irrelevant", strength=s, parameter_from="relevant")
    return scenarios


SCENARIOS = build_scenarios()

# ---------------------------------------------------------------------------
# 6. Column roles
# ---------------------------------------------------------------------------
# A detector may only read FEATURE_NAMES (and timestamp). The other columns
# exist only because the data is simulated, or are the model's output.
GROUND_TRUTH_COLUMNS = ["p_sepsis", "y"]
# new_group marks the separated arm's new group AND the subgroup of the
# mixture mechanism (Block 2).
SCENARIO_GROUND_TRUTH_COLUMNS = ["treated", "new_group", "p_sepsis_old_function"]
MODEL_OUTPUT_COLUMNS = ["y_pred_proba", "y_pred"]
