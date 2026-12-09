# The data-generating process: ONE generator for every phase and scenario.
# Phase A+B is generate_stream(...) without a scenario; Phase C is the same
# call with a scenario from config.SCENARIOS. All parameters come from
# config.py. ALL DATA IS SYNTHETIC.
#
# Per row t:
#   1. latent state Z_t (8-dim, N(0, R), independent over rows)
#   2. [scenario] who is under the new regime (abrupt / gradual), who
#      belongs to the less severely ill new group (separated), who is treated (probability
#      rising smoothly with the heart rate BEFORE treatment), and each
#      treated patient's individual heart-rate cut (coupled)
#   3. observable features from the latent state
#   3b. [Block 2] virtual-drift mechanism on one latent feature (location,
#      scale, dependency or mixture; sized by a target KL, section 6)
#   4. true risk p_sepsis = sigmoid(risk function - theta * max(z_HR, 0))
#      for the treated; y ~ Bernoulli(p_sepsis)
#
# Common random numbers: latent process (seed), outcome draws (seed + 1),
# regime draws (seed + 2), group and mixture-subgroup draws (seed + 3),
# treatment draws (seed + 4), heart-rate-cut draws (seed + 5) and the
# independent noise of the dependency mechanism (seed + 6) depend only on
# the seed, so scenarios with the same seed differ only by their mechanism.

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import integrate, optimize
from scipy.special import ndtr, ndtri
from scipy.stats import norm, truncnorm

import config as c

FEATURE_ORDER = c.FEATURE_NAMES
HR = FEATURE_ORDER.index("heart_rate")


# ---------------------------------------------------------------------------
# 1. Latent state
# ---------------------------------------------------------------------------
def latent_correlation():
    # Block-diagonal R: relevant block from the one-factor severity model,
    # R = l l^T + diag(1 - l^2); irrelevant block = identity; zero covariance
    # between the blocks (irrelevant features structurally independent).
    n_rel, n = len(c.RELEVANT_FEATURES), len(FEATURE_ORDER)
    loadings = np.array([c.SEVERITY_LOADINGS[f] for f in c.RELEVANT_FEATURES])
    R = np.eye(n)
    R[:n_rel, :n_rel] = np.outer(loadings, loadings)
    np.fill_diagonal(R, 1.0)
    return R


def latent_process(n_samples, seed):
    # One independent draw Z_t ~ N(0, R) per row (patient).
    return np.random.default_rng(seed).multivariate_normal(np.zeros(len(FEATURE_ORDER)), latent_correlation(),
                                                           size=n_samples)


# ---------------------------------------------------------------------------
# 2. Latent state -> observable features
# ---------------------------------------------------------------------------
def latent_to_features(Z):
    columns = {}
    for j, f in enumerate(FEATURE_ORDER):
        if f in c.NUMERIC_SPECS:
            spec = c.NUMERIC_SPECS[f]
            columns[f] = np.clip(spec["mean"] + spec["std"] * Z[:, j], *spec["clip"])
        else:
            # Gaussian copula: Phi(z) ~ U(0, 1); cutting it at the cumulative
            # probabilities reproduces the configured category frequencies.
            spec = c.CATEGORICAL_SPECS[f]
            cuts = np.cumsum(spec["probabilities"])[:-1]
            codes = np.searchsorted(cuts, ndtr(Z[:, j]), side="right")
            columns[f] = np.asarray(spec["categories"], dtype=object)[codes]
    return pd.DataFrame(columns, columns=FEATURE_ORDER)


def category_probabilities(feature, latent_shift=0.0):
    # Exact category probabilities when the latent is N(latent_shift, 1).
    cuts = np.cumsum(c.CATEGORICAL_SPECS[feature]["probabilities"])[:-1]
    z_cuts = np.concatenate([[-np.inf], ndtri(cuts), [np.inf]])
    return np.round(np.diff(ndtr(z_cuts - latent_shift)), 6).tolist()


# ---------------------------------------------------------------------------
# 3. Risk function
# ---------------------------------------------------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def standardise(values, feature):
    # On the fixed reference mean/std from config, not on sample statistics.
    spec = c.NUMERIC_SPECS[feature]
    return (values - spec["mean"]) / spec["std"]


def risk_terms(X):
    # One column per relevant feature; temperature as squared deviation
    # (fever and hypothermia both raise risk). Irrelevant features are never read.
    terms = []
    for f in c.RELEVANT_FEATURES:
        x = standardise(np.asarray(X[f], dtype=float), f)
        terms.append(x**2 if f == "temperature" else x)
    return np.column_stack(terms)


@lru_cache(maxsize=1)
def beta_0():
    # Bisection so that the no-drift prevalence E[sigmoid(risk)] equals
    # TARGET_PREVALENCE, on a large fixed Monte Carlo sample.
    rng = np.random.default_rng(c.CALIBRATION_SEED)
    Z = rng.multivariate_normal(np.zeros(len(FEATURE_ORDER)), latent_correlation(), size=c.CALIBRATION_SAMPLES)
    linear = risk_terms(latent_to_features(Z)) @ np.asarray(c.BETAS)
    low, high = -15.0, 15.0
    for _ in range(100):
        mid = (low + high) / 2
        if sigmoid(mid + linear).mean() < c.TARGET_PREVALENCE:
            low = mid
        else:
            high = mid
    return round((low + high) / 2, 6)


def risk_logit(X):
    # The ORIGINAL risk function (before any treatment effect).
    return beta_0() + risk_terms(X) @ np.asarray(c.BETAS)


# ---------------------------------------------------------------------------
# 4. Drift mechanisms
# ---------------------------------------------------------------------------
def new_group_shift():
    # Latent mean of the new group: a lower severity factor, i.e. direction
    # -loadings on the relevant block (irrelevant block unchanged), scaled
    # to Mahalanobis distance NEW_GROUP_D. The group keeps the correlation R.
    R = latent_correlation()
    v = np.zeros(len(FEATURE_ORDER))
    v[:len(c.RELEVANT_FEATURES)] = [-c.SEVERITY_LOADINGS[f] for f in c.RELEVANT_FEATURES]
    return c.NEW_GROUP_D * v / np.sqrt(v @ np.linalg.inv(R) @ v)


def treatment_probability(hr_before):
    # P(treated | heart rate before treatment), smooth in the heart rate.
    return sigmoid((hr_before - c.TREATMENT_CENTER_BPM) / c.TREATMENT_SCALE_BPM)


def delta_hr_distribution():
    # Individual heart-rate cut of a treated patient (coupled), in bpm.
    a = (c.DELTA_BPM_MIN - c.DELTA_BPM_LOC) / c.DELTA_BPM_SD
    b = (c.DELTA_BPM_MAX - c.DELTA_BPM_LOC) / c.DELTA_BPM_SD
    return truncnorm(a, b, loc=c.DELTA_BPM_LOC, scale=c.DELTA_BPM_SD)


# ---------------------------------------------------------------------------
# 4b. Virtual-drift mechanisms (Block 2): size from a target KL
# ---------------------------------------------------------------------------
# All sizes refer to the 8-dim latent distribution N(0, R) before the drift
# and the latent distribution after it, as for the coupled / separated arms.
# KL(new || old) is exact (closed form or 1-dim quadrature), no sampling.

def gaussian_kl(cov_new, cov_old, mean_new=None):
    # KL( N(mean_new, cov_new) || N(0, cov_old) )
    k = len(cov_old)
    inv_old = np.linalg.inv(cov_old)
    mean_term = 0.0 if mean_new is None else float(mean_new @ inv_old @ mean_new)
    _, logdet_old = np.linalg.slogdet(cov_old)
    _, logdet_new = np.linalg.slogdet(cov_new)
    return 0.5 * (np.trace(inv_old @ cov_new) + mean_term - k + logdet_old - logdet_new)


def _dependency_covariance(r, j, partner):
    # Covariance after z_j' = r z_j + sqrt(1 - r^2) w, with w = independent
    # noise (partner None) or w = z_partner. The marginal of z_j stays N(0, 1)
    # as long as z_j and z_partner are uncorrelated (true for height and age).
    R = latent_correlation()
    A = np.eye(len(R))
    A[j, j] = r
    if partner is None:
        cov = A @ R @ A.T
        cov[j, j] += 1 - r**2
        return cov
    A[j, partner] = np.sqrt(1 - r**2)
    return A @ R @ A.T


def _mixture_kl(delta, share):
    # KL((1 - share) N(0, 1) + share N(delta, 1) || N(0, 1)) along the
    # whitened direction of the shifted feature; equals the 8-dim latent KL
    # because only that direction differs.
    def integrand(v):
        p = (1 - share) * norm.pdf(v) + share * norm.pdf(v - delta)
        return p * np.log((1 - share) + share * np.exp(delta * v - delta**2 / 2))
    value, _ = integrate.quad(integrand, -12, 12 + delta, limit=200)
    return value


def mechanism_kl(mechanism, target, value):
    """Latent KL(new || old) of a virtual-drift mechanism with parameter value."""
    R = latent_correlation()
    j = FEATURE_ORDER.index(c.MECHANISM_TARGETS[target])
    inv_jj = np.linalg.inv(R)[j, j]
    if mechanism == "location":
        mean = np.zeros(len(R))
        mean[j] = value
        return gaussian_kl(R, R, mean)
    if mechanism == "scale":
        D = np.eye(len(R))
        D[j, j] = value
        return gaussian_kl(D @ R @ D, R)
    if mechanism == "dependency":
        partner = c.DEPENDENCY_PARTNER.get(target)
        p = FEATURE_ORDER.index(partner) if partner else None
        return gaussian_kl(_dependency_covariance(value, j, p), R)
    if mechanism == "mixture":
        return _mixture_kl(value * np.sqrt(inv_jj), c.MIXTURE_SHARE)
    raise ValueError(f"Unknown mechanism: {mechanism}")


@lru_cache(maxsize=None)
def virtual_parameter(mechanism, target, kl):
    """Solves for the mechanism's parameter (a, s, r or d) that gives the target latent KL."""
    bracket = {"location": (0.0, 5.0), "scale": (1.0, 5.0), "mixture": (0.0, 10.0),
               "dependency": (-1.0, 1.0) if target == "relevant" else (1e-6, 1.0)}[mechanism]
    lo, hi = bracket
    f = lambda v: mechanism_kl(mechanism, target, v) - kl  # noqa: E731
    if mechanism == "dependency":  # KL falls as r rises towards 1
        if f(lo) < 0:
            raise ValueError(f"KL {kl} not reachable with dependency/{target} (max {f(lo) + kl:.3f}).")
        return round(float(optimize.brentq(f, lo, hi - 1e-12, xtol=1e-12)), 6)
    return round(float(optimize.brentq(f, lo, hi, xtol=1e-12)), 6)


def describe_mechanism(mechanism, target, value):
    # The parameter in the units of the observed feature, for the metadata.
    feature = c.MECHANISM_TARGETS[target]
    sd = c.NUMERIC_SPECS[feature]["std"]
    unit = c.NUMERIC_SPECS[feature]["unit"]
    if mechanism == "location":
        return f"{feature} mean +{value * sd:.2f} {unit} ({value:.3f} SD)"
    if mechanism == "scale":
        return f"{feature} SD x {value:.3f}"
    if mechanism == "dependency":
        if target == "relevant":
            return f"{feature} correlations with the other relevant features x {value:.3f}"
        return f"{feature} correlated with {c.DEPENDENCY_PARTNER[target]} (latent r = {np.sqrt(1 - value**2):.3f})"
    if mechanism == "mixture":
        return (f"{c.MIXTURE_SHARE:.0%} of patients from a subgroup with {feature} mean "
                f"+{value * sd:.2f} {unit} ({value:.3f} SD)")
    raise ValueError(mechanism)


def regime_probability(n_samples, drift_point, temporal):
    # q(t): probability that row t is under the new regime.
    t = np.arange(n_samples)
    if temporal == "abrupt":
        return (t >= drift_point).astype(float)
    if temporal == "gradual":
        return np.clip((t - drift_point + 1) / c.TRANSITION_ROWS, 0.0, 1.0)
    raise ValueError('temporal must be "abrupt" or "gradual".')


# ---------------------------------------------------------------------------
# 5. The generator
# ---------------------------------------------------------------------------
def generate_stream(n_samples, start_date, end_date, seed, scenario=None):
    """Returns (df, drift_info). scenario = None means no drift;
    otherwise a dict with coupling ("none" / "coupled" / "separated"),
    theta and temporal ("abrupt" / "gradual"), see config.SCENARIOS."""
    Z = latent_process(n_samples, seed)
    timestamps = pd.date_range(start=start_date, end=end_date, periods=n_samples)
    drift_point = int(round(c.DRIFT_POINT_FRACTION * n_samples))

    coupling = scenario["coupling"] if scenario else "none"
    theta = scenario["theta"] if scenario else 0.0
    temporal = scenario["temporal"] if scenario else "abrupt"
    mechanism = scenario.get("mechanism") if scenario else None
    if coupling not in ("none", "coupled", "separated"):
        raise ValueError('coupling must be "none", "coupled" or "separated".')
    if mechanism and (coupling != "none" or theta != 0):
        raise ValueError("A virtual-drift mechanism needs coupling 'none' and theta 0 (pure P(X) change).")

    # (a) new regime and new-group membership (separated arm, or the
    #     subgroup of the mixture mechanism)
    if scenario:
        q = regime_probability(n_samples, drift_point, temporal)
        active = np.random.default_rng(seed + 2).uniform(size=n_samples) < q
        u_group = np.random.default_rng(seed + 3).uniform(size=n_samples)
        if coupling == "separated":
            new_group = u_group < c.PI_NEW * q
        elif mechanism == "mixture":
            new_group = u_group < c.MIXTURE_SHARE * q
        else:
            new_group = np.zeros(n_samples, dtype=bool)
    else:
        active = np.zeros(n_samples, dtype=bool)
        new_group = np.zeros(n_samples, dtype=bool)
    mu = new_group_shift() if coupling == "separated" else np.zeros(len(FEATURE_ORDER))
    Z_before = Z + np.where(new_group[:, None], mu, 0.0)  # patients before any treatment effect

    # (b) treatment: drawn with a probability that rises smoothly with the
    #     heart rate BEFORE treatment. Draws exist for every row (common
    #     random numbers) but only matter for rows under the new regime.
    hr_before = latent_to_features(Z_before)["heart_rate"].to_numpy(dtype=float)
    u_treat = np.random.default_rng(seed + 4).uniform(size=n_samples)
    treated = active & (u_treat < treatment_probability(hr_before))
    z_hr_before = standardise(hr_before, "heart_rate")

    # (c) observed features: coupled -> the treatment lowers each treated
    #     patient's heart rate by an individual amount delta_hr (bpm)
    u_delta = np.random.default_rng(seed + 5).uniform(size=n_samples)
    delta_hr = delta_hr_distribution().ppf(u_delta)
    Z_obs = Z_before.copy()
    if coupling == "coupled":
        Z_obs[treated, HR] -= delta_hr[treated] / c.NUMERIC_SPECS["heart_rate"]["std"]

    # (c2) Block 2: virtual-drift mechanism on one latent feature, for the
    #      rows under the new regime (no treatment effect: theta = 0)
    mechanism_value = None
    if mechanism:
        target = scenario["target"]
        j = FEATURE_ORDER.index(c.MECHANISM_TARGETS[target])
        if scenario.get("parameter_from"):  # Block 4: parameter of the other target at this strength
            mechanism_value = virtual_parameter(mechanism, scenario["parameter_from"],
                                                c.STRENGTH_LEVELS_KL[scenario["strength"] - 1])
        else:
            mechanism_value = virtual_parameter(mechanism, target, scenario["kl"])
        if mechanism == "location":
            Z_obs[active, j] += mechanism_value
        elif mechanism == "scale":
            Z_obs[active, j] *= mechanism_value
        elif mechanism == "dependency":
            partner = c.DEPENDENCY_PARTNER.get(target)
            w = (Z[:, FEATURE_ORDER.index(partner)] if partner
                 else np.random.default_rng(seed + 6).standard_normal(n_samples))
            r = mechanism_value
            Z_obs[active, j] = r * Z_obs[active, j] + np.sqrt(1 - r**2) * w[active]
        elif mechanism == "mixture":
            Z_obs[new_group, j] += mechanism_value
    X = latent_to_features(Z_obs)

    # (d) true risk: original function on the observed values (assumption A),
    #     minus the protective effect theta for the treated (only on the
    #     heart-rate excess risk, so never harmful)
    linear = risk_logit(X)
    p_old_function = sigmoid(linear)
    p_sepsis = sigmoid(linear - theta * np.maximum(z_hr_before, 0.0) * treated)
    y = (np.random.default_rng(seed + 1).uniform(size=n_samples) < p_sepsis).astype(int)

    df = X.copy()
    df.insert(0, "timestamp", timestamps)
    df["p_sepsis"] = p_sepsis
    df["y"] = y
    df["treated"] = treated.astype(int)
    df["new_group"] = new_group.astype(int)
    df["p_sepsis_old_function"] = p_old_function

    drift_info = _drift_info(scenario, Z, X, p_sepsis, p_old_function, treated, new_group, mu, drift_point,
                             timestamps, active, mechanism_value) if scenario else None
    return df, drift_info


def _drift_info(scenario, Z, X, p_sepsis, p_old_function, treated, new_group, mu, drift_point, timestamps,
                active, mechanism_value):
    coupling, theta, temporal = scenario["coupling"], scenario["theta"], scenario["temporal"]
    mechanism = scenario.get("mechanism")
    post = slice(drift_point, None)
    feature_drift = (coupling == "coupled" and c.DELTA_BPM_MAX > 0 and bool(treated.any())) or \
                    (coupling == "separated" and c.PI_NEW > 0 and bool(new_group.any())) or \
                    (bool(mechanism) and bool(active.any()))
    concept_drift = theta > 0 and bool(treated.any())

    # dP(y) decomposition against the same post-drift patients without any
    # change (same latent draws, no group, no treatment).
    p_no_change = sigmoid(risk_logit(latent_to_features(Z)))
    decomposition = {
        "P_y_before_drift_point": float(p_sepsis[:drift_point].mean()),
        "P_y_after_without_change": float(p_no_change[post].mean()),
        "P_y_after": float(p_sepsis[post].mean()),
        "dP_y_from_P_X": float((p_old_function[post] - p_no_change[post]).mean()),
        "dP_y_from_P_y_given_X": float((p_sepsis[post] - p_old_function[post]).mean()),
    }

    events = []
    if feature_drift and coupling == "coupled":
        events.append({"kind": "treatment_lowers_heart_rate",
                       "delta_bpm": {"distribution": "truncated_normal", "loc": c.DELTA_BPM_LOC,
                                     "sd": c.DELTA_BPM_SD, "min": c.DELTA_BPM_MIN, "max": c.DELTA_BPM_MAX,
                                     "mean": float(delta_hr_distribution().mean())},
                       "applies_to": "treated patients"})
    if feature_drift and coupling == "separated":
        events.append({"kind": "less_severe_group_joins", "share": c.PI_NEW, "mahalanobis_distance": c.NEW_GROUP_D,
                       "latent_mean": mu.tolist()})
    if mechanism:
        events.append({"kind": f"virtual_{mechanism}", "target": scenario["target"],
                       "feature": c.MECHANISM_TARGETS[scenario["target"]],
                       "strength_level": scenario["strength"], "latent_kl": scenario["kl"],
                       "parameter": mechanism_value,
                       "latent_kl_check": round(float(mechanism_kl(mechanism, scenario["target"], mechanism_value)), 6),
                       "description": describe_mechanism(mechanism, scenario["target"], mechanism_value),
                       "applies_to": "mixture subgroup" if mechanism == "mixture" else "all patients after the drift point"})
    if concept_drift:
        events.append({"kind": "treatment_protective_effect", "theta": theta, "applies_to": "treated patients",
                       "formula": "logit - theta * max(z_HR(before treatment), 0)"})
    for e in events:
        e.update({"change_type": temporal, "change_point_index": drift_point,
                  "change_point_timestamp": timestamps[drift_point].isoformat(),
                  "transition_rows": c.TRANSITION_ROWS if temporal == "gradual" else 0})

    taxonomy = {(False, False): "no_drift", (True, False): "virtual_drift",
                (False, True): "real_concept_drift", (True, True): "mixed_drift"}
    return {
        "feature_drift": bool(feature_drift),
        "concept_drift": bool(concept_drift),
        "drift_taxonomy": taxonomy[(bool(feature_drift), bool(concept_drift))],
        "scenario": dict(scenario),
        "drift_point": drift_point,
        "shares_after_drift": {
            "treated": float(treated[post].mean()),
            "new_group": float(new_group[post].mean()),
            "observed_heart_rate_ge_90": float(
                (X["heart_rate"].to_numpy()[post] >= c.TREATMENT_CENTER_BPM).mean()),
        },
        "P_y_decomposition": decomposition,
        "drift_events": events,
    }


def ground_truth():
    # Everything that defines the DGP, for the metadata JSON files.
    return {
        "feature_order": FEATURE_ORDER,
        "relevant_features": c.RELEVANT_FEATURES,
        "irrelevant_features": c.IRRELEVANT_FEATURES,
        "numeric_specs": c.NUMERIC_SPECS,
        "categorical_specs": c.CATEGORICAL_SPECS,
        "severity_loadings": c.SEVERITY_LOADINGS,
        "latent_correlation_matrix": latent_correlation().tolist(),
        "target_prevalence": c.TARGET_PREVALENCE,
        "beta_0": beta_0(),
        "betas": dict(zip(c.RELEVANT_FEATURES, c.BETAS)),
        "risk_function": (
            "p_sepsis = sigmoid(beta_0 + sum_j beta_j * g_j(x_j) - theta * max(z_HR(before treatment), 0) * treated), "
            "x_j standardised on the reference mean/std, g_j(x) = x except g_temperature(x) = x^2; "
            "irrelevant features have coefficient 0; y = 1[u < p_sepsis], u ~ U(0, 1)."
        ),
        "treatment": {
            "assignment": "P(treated) = sigmoid((heart_rate_before - center) / scale)",
            "center_bpm": c.TREATMENT_CENTER_BPM,
            "scale_bpm": c.TREATMENT_SCALE_BPM,
            "delta_bpm_coupled": {"distribution": "truncated_normal", "loc": c.DELTA_BPM_LOC,
                                  "sd": c.DELTA_BPM_SD, "min": c.DELTA_BPM_MIN, "max": c.DELTA_BPM_MAX},
            "new_group_share_separated": c.PI_NEW,
            "new_group_mahalanobis_distance": c.NEW_GROUP_D,
            "new_group_latent_mean": new_group_shift().tolist(),
            "transition_rows_gradual": c.TRANSITION_ROWS,
        },
        "virtual_mechanisms": {
            "targets": c.MECHANISM_TARGETS,
            "dependency_partner": c.DEPENDENCY_PARTNER,
            "mixture_share": c.MIXTURE_SHARE,
            "strength_levels_latent_kl": c.STRENGTH_LEVELS_KL,
            "parameters": {f"{m}_{t}_s{i + 1}": virtual_parameter(m, t, kl)
                           for m in c.MECHANISMS for t in c.MECHANISM_TARGETS
                           for i, kl in enumerate(c.STRENGTH_LEVELS_KL)},
        },
    }
