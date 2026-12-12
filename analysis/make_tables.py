# All result tables of the thesis, as CSV files ready to copy into the text.
# One function per table; the docstring names the table it belongs to. Values
# are formatted as in the thesis (rates in %, harm scaled, CIs in brackets).
#
# Inputs (run these first):
#   data_generation/  step1-step3            (generator, frozen model)
#   detection/        run_1_calibration.py, run_2_evaluation.py, run_3_stream_calibration.py
#   analysis/         compute_harm.py
#
# Common definitions:
#   window alarm rate   share of the 10 post-drift windows (10-19) with an alarm,
#                       window-level threshold (alpha = 0.05 per window), mean over
#                       the 100 evaluation streams;
#   paired bootstrap    resampling of the 100 evaluation streams (the same streams
#                       for every scenario and detector), 10,000 resamples,
#                       percentile 95 % CI;
#   Wilson interval     95 % score interval for a share of independent streams.
#
# Usage:   python3 make_tables.py
# Output:  results/tables/*.csv  (see results/README.md for the table numbers)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "detection"), str(ROOT / "detection" / "core")]

from detectors import DETECTORS  # noqa: E402
from run_utils import wilson  # noqa: E402
from streams import DRIFT_WINDOW, WINDOW_SIZE, c as config, dgp  # noqa: E402

RESULTS = ROOT / "data" / "02_detection_results"
HARM = ROOT / "data" / "03_analysis" / "harm_per_stream.csv"
OUT = ROOT / "results" / "tables"
N_BOOT = 10_000
NO_DRIFT = "C00_no_drift"

# Detector order of all tables (grouped by what the detector monitors)
ORDER = ["KS", "Wasserstein", "PCA + KS", "SRP + KS", "MMD", "IBDD", "C2ST", "D3", "SPLL",
         "BBSDs", "BBSDh", "Margin Density"]
TWINS = [("Coupled V", "V_treatment_shift"), ("Coupled M", f"M_coupled_t{config.TWIN_THETA:.1f}"),
         ("Separated V", "V_population_shift"), ("Separated M", f"M_separated_t{config.TWIN_THETA:.1f}")]


# ----------------------------------------------------------------- loading

def load():
    ev = RESULTS / "evaluation"
    wr = pd.read_csv(ev / "window_results.csv.gz",
                     usecols=["detector", "scenario", "replicate", "window", "score", "alarm"])
    post = wr[wr.window >= DRIFT_WINDOW]
    rate = post.groupby(["detector", "scenario", "replicate"])["alarm"].mean().unstack("replicate")
    return {
        "windows": wr,
        "rate_per_stream": rate,                       # (detector, scenario) x stream
        "rate": rate.mean(axis=1),                     # mean window alarm rate
        "harm": pd.read_csv(HARM),
        "thr_stream": json.loads((RESULTS / "calibration_stream" / "thresholds_stream.json").read_text()),
        "fpr_validation": json.loads((RESULTS / "validation_stream" / "fpr_validation.json").read_text()),
        "thr_window": json.loads((RESULTS / "calibration" / "thresholds.json").read_text()),
        "val_scores": np.load(RESULTS / "validation_stream" / "horizon_scores.npz"),
    }


def config_id(name):
    d = next(d for d in DETECTORS if d.name == name)
    return f"{d.representation}__{d.statistic}__empirical_threshold"


def paired_ci(diff, seed):
    diff = np.asarray(diff, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(N_BOOT, len(diff)))
    boot = diff[idx].mean(axis=1)
    return diff.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(f"  {name}.csv")


# ----------------------------------------------------------------- tables

def detectors_table(d):
    """Table 1: detectors, monitored representations and detection scores."""
    text = {
        "KS": ("individual features", "-log10 min_j p_j (KS test)"),
        "Wasserstein": ("individual features", "max_j W1_j"),
        "MMD": ("joint feature vector", "m * MMD^2 (RBF kernel)"),
        "C2ST": ("joint feature vector", "-log10 p of k-NN accuracy"),
        "D3": ("joint feature vector", "AUC of logistic regression"),
        "SPLL": ("joint feature vector", "mean Mahalanobis^2 to nearest cluster"),
        "IBDD": ("joint feature vector", "standardized mean squared deviation"),
        "PCA + KS": ("principal components", "-log10 min_k p_k (KS test)"),
        "SRP + KS": ("sparse random projection", "-log10 min_k p_k (KS test)"),
        "BBSDs": ("predicted probability", "-log10 p (KS test)"),
        "BBSDh": ("predicted class", "-log10 p (chi-squared test)"),
        "Margin Density": ("share with 0.25 <= p <= 0.75", "-log10 p (chi-squared test)"),
    }
    save(pd.DataFrame([{"group": x.group, "detector": x.name, "monitored_representation": text[x.name][0],
                        "detection_score": text[x.name][1]} for x in DETECTORS]), "detectors")


def control_scenarios(d):
    """Table 2: window alarm rates (%) of the control scenarios."""
    rows = [("No drift", NO_DRIFT)] + [(f"Concept (theta = {t})", f"C_concept_t{t:.1f}")
                                        for t in config.CONCEPT_THETAS] + TWINS
    table = pd.DataFrame([{"scenario": label, **{n: pct(d["rate"][(n, sid)]) for n in ORDER}} for label, sid in rows])
    save(table, "control_scenarios")
    # check behind the note of the table: identical scores window by window
    w = d["windows"].pivot_table(index=["detector", "replicate", "window"], columns="scenario", values="score")
    for a, b in [(NO_DRIFT, "C_concept_t0.3"), (NO_DRIFT, "C_concept_t0.6"), (TWINS[0][1], TWINS[1][1]),
                 (TWINS[2][1], TWINS[3][1])]:
        print(f"    max |score difference| {a} vs {b}: {(w[a] - w[b]).abs().max():.1g}")


def mechanism_rates(d):
    """Table 3: window alarm rate under pure virtual drift by mechanism, strength and target
    feature, with the change in excess log loss (x 1e-3) per scenario."""
    shown = ORDER
    d_ell = d["harm"].groupby("scenario")["d_excess"].mean()
    for target in config.MECHANISM_TARGETS:
        cols = [(f"{m}_s{s}", f"V_{m}_{target}_s{s}") for m in config.MECHANISMS
                for s in range(1, len(config.STRENGTH_LEVELS_KL) + 1)]
        rows = [{"detector": n, **{c: f"{d['rate'][(n, sid)]:.2f}" for c, sid in cols}} for n in shown]
        rows.append({"detector": "Delta ELL (x1e-3)", **{c: f"{1e3 * d_ell[sid]:.1f}" for c, sid in cols}})
        save(pd.DataFrame(rows), f"mechanism_rates_{target}")


def twin_pairs_harm(d):
    """Table 4: twin pairs with identical P(X): change in model performance (paired bootstrap
    95 % CI against no drift) and range of the window alarm rate over the 12 detectors."""
    h = d["harm"]
    rows = []
    for i, (label, sid) in enumerate(TWINS):
        g = h[h.scenario == sid].sort_values("replicate")
        m, lo, hi = paired_ci(g.d_excess, seed=4000 + i)
        ma, loa, hia = paired_ci(g.d_auc, seed=4100 + i)
        rates = [d["rate"][(n, sid)] for n in ORDER]
        rows.append({"scenario": label, "P(Y|X) changed": "yes" if config.SCENARIOS[sid]["theta"] > 0 else "no",
                     "delta_excess_log_loss_x1e-3": f"{1e3 * m:.2f} [{1e3 * lo:.2f}, {1e3 * hi:.2f}]",
                     "delta_auc_x1e-2": f"{1e2 * ma:.2f} [{1e2 * loa:.2f}, {1e2 * hia:.2f}]",
                     "window_alarm_rate_pct_12_detectors": f"{pct(min(rates))}-{pct(max(rates))}"})
    save(pd.DataFrame(rows), "twin_pairs_harm")


def alarm_harm_spearman(d):
    """Tables 5 and 11: Spearman rank correlation between the window alarm rate and the change
    in excess log loss (Table 5) or in AUC, sign flipped (Table 11), across scenarios.
    95 % CI: cluster bootstrap over the 100 evaluation streams (the same resampled streams for
    every scenario, detector and harm measure), 10,000 resamples, percentile interval. In each
    resample the scenario means of alarm rate and harm are recomputed and rho is recomputed
    across the fixed set of scenarios; the CI therefore reflects stream-level simulation
    variability only, not the choice of scenarios. Alarm rates enter as integer alarm counts,
    so that scenarios with equal alarm rates are exact ties and receive the same rank."""
    drift = [s for s, v in config.SCENARIOS.items() if s != NO_DRIFT and v["block"] != "4_marginal_matching"]
    mech = [s for s, v in config.SCENARIOS.items() if v["block"] == "2_mechanisms"]
    streams = d["rate_per_stream"].columns
    # bootstrap weights: how often each stream is drawn in each resample (N_BOOT x streams)
    idx = np.random.default_rng(5000).integers(0, len(streams), size=(N_BOOT, len(streams)))
    w = np.stack([np.bincount(i, minlength=len(streams)) for i in idx])
    n_windows = d["windows"].window.nunique() - DRIFT_WINDOW  # post-drift windows per stream
    counts = (d["rate_per_stream"] * n_windows).round().astype(np.int64)

    def rho(a, b):
        """Spearman's rho along the last axis (Pearson correlation of average ranks)."""
        ra, rb = rankdata(a, axis=-1), rankdata(b, axis=-1)
        ra, rb = ra - ra.mean(axis=-1, keepdims=True), rb - rb.mean(axis=-1, keepdims=True)
        return (ra * rb).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))

    for name, col, sign in (("alarm_harm_spearman_excess_log_loss", "d_excess", 1),
                            ("alarm_harm_spearman_auc", "d_auc", -1)):
        harm = sign * d["harm"].pivot(index="scenario", columns="replicate", values=col)[streams]
        cols = {}
        for label, sids in ((f"all {len(drift)} drift scenarios", drift), (f"{len(mech)} pure P(X) mechanisms", mech)):
            h = harm.loc[sids].to_numpy()                                         # scenarios x streams
            r = np.stack([counts.loc[n].loc[sids].to_numpy() for n in ORDER])     # det x scen x streams
            point = rho(r.sum(-1), h.mean(-1)[None, :])
            check = [spearmanr(r[k].sum(-1), h.mean(-1)).statistic for k in range(len(ORDER))]
            assert np.allclose(point, check)
            boot = rho(np.einsum("dsn,bn->dbs", r, w), (h @ w.T).T[None, :, :])  # det x N_BOOT
            lo, hi = np.quantile(boot, [0.025, 0.975], axis=1)
            cols[label] = [f"{p:+.2f} [{a:+.2f}, {b:+.2f}]" for p, a, b in zip(point, lo, hi)]
        save(pd.DataFrame({"detector": ORDER, **cols}), name)


def stream_level_fpr(d):
    """Table 6: stream-level thresholds and false alarm rates on 1,000 independent
    no-drift validation streams."""
    rows = []
    for n in ORDER:
        t, v = d["thr_stream"][config_id(n)], d["fpr_validation"][config_id(n)]
        ci, lo, hi = t["threshold_ci_bootstrap"], *v["achieved_stream_fpr_ci_wilson95"]
        rows.append({"detector": n, "threshold [95% CI]": f"{t['threshold']:.2f} [{ci['low']:.2f}; {ci['high']:.2f}]",
                     "false_alarms": f"{v['streams_with_false_alarm']} / {v['n_validation_streams']:,}",
                     "stream_fpr_pct [Wilson 95% CI]":
                         f"{pct(v['achieved_stream_fpr'])} [{pct(max(lo, 0))}; {pct(hi)}]"})
    save(pd.DataFrame(rows), "stream_level_fpr")


def window_thresholds_on_streams(d):
    """Table 7: stream-level false alarm rates under the window-level thresholds
    (windows 10-19 of no-drift streams)."""
    ev = d["windows"]
    c00 = ev[(ev.scenario == NO_DRIFT) & (ev.window >= DRIFT_WINDOW)]
    rows = []
    for n in ORDER:
        thr = d["thr_window"][config_id(n)]["threshold"]
        val = d["val_scores"][config_id(n)] > thr                  # validation streams x 10 windows
        k, m = int(val.any(axis=1).sum()), val.shape[0]
        lo, hi = wilson(k, m)
        any_eval = c00[c00.detector == n].groupby("replicate")["alarm"].any().mean()
        rows.append({"detector": n, "per_window_rate_pct_validation": pct(val.mean()),
                     "streams_with_false_alarm_pct_validation [Wilson 95% CI]": f"{pct(k / m)} [{pct(max(lo, 0))}; {pct(hi)}]",
                     "streams_with_false_alarm_pct_evaluation_C00": pct(any_eval, 0)})
    save(pd.DataFrame(rows), "window_thresholds_on_streams")


def pre_drift_rates(d):
    """Table 8: pre-drift alarm rates (windows 0-9), identical across all scenarios."""
    pre = d["windows"][d["windows"].window < DRIFT_WINDOW]
    spread = pre.pivot_table(index=["detector", "replicate", "window"], columns="scenario", values="score")
    print(f"    max |score difference| across all scenarios before the drift: "
          f"{(spread.max(axis=1) - spread.min(axis=1)).max():.1g}")
    c00 = pre[pre.scenario == NO_DRIFT]
    rows = [{"detector": n, "window_alarm_rate_pct": pct(c00[c00.detector == n].alarm.mean()),
             "streams_with_alarm_pct": pct(c00[c00.detector == n].groupby("replicate").alarm.any().mean(), 0)}
            for n in ORDER]
    save(pd.DataFrame(rows), "pre_drift_rates")


def relevance_difference_matching(d):
    """Table 9: window alarm rate for the relevant feature (heart rate) minus that for the
    irrelevant feature (height), in percentage points, at s2: (a) KL matching, (b) marginal
    matching (Block 4). '*' = paired bootstrap 95 % CI excludes zero (bold in the thesis)."""
    s, r = config.MARGINAL_CONTROL_STRENGTH, d["rate_per_stream"]
    rows = []
    for i, n in enumerate(ORDER):
        row = {"detector": n}
        for matching, irr in (("KL", "irrelevant"), ("marginal", "irrelevant_mmatch")):
            for j, m in enumerate(config.MARGINAL_CONTROL_MECHANISMS):
                diff = r.loc[(n, f"V_{m}_relevant_s{s}")] - r.loc[(n, f"V_{m}_{irr}_s{s}")]
                mean, lo, hi = paired_ci(diff.to_numpy(), seed=9000 + 100 * i + 10 * j + (matching == "marginal"))
                row[f"{matching}_{m}"] = f"{100 * mean:+.1f}" + ("*" if lo > 0 or hi < 0 else "")
        rows.append(row)
    save(pd.DataFrame(rows), "relevance_difference_matching")


def twin_stream_level(d):
    """Table 10: twin pairs under the stream-level protocol: episode recall and median
    detection delay (detected streams only; 500 = alarm in the first post-drift window)."""
    ev = d["windows"][d["windows"].window >= DRIFT_WINDOW].copy()
    ev["thr"] = ev.detector.map({n: d["thr_stream"][config_id(n)]["threshold"] for n in ORDER})
    ev["alarm_stream"] = ev.score > ev.thr
    first = ev[ev.alarm_stream].groupby(["detector", "scenario", "replicate"]).window.min()
    n_streams = ev.replicate.nunique()

    def recall_delay(n, sid):
        f = first.loc[(n, sid)] if (n, sid) in first.index.droplevel(2) else pd.Series(dtype=float)
        delay = (f - DRIFT_WINDOW + 1) * WINDOW_SIZE
        return len(f) / n_streams, delay.median()

    rows = []
    for n in ORDER:
        row = {"detector": n, "stream_fpr_pct": pct(d["fpr_validation"][config_id(n)]["achieved_stream_fpr"])}
        for label, (v, m) in (("coupled", (TWINS[0][1], TWINS[1][1])), ("separated", (TWINS[2][1], TWINS[3][1]))):
            rec, delay = recall_delay(n, v)
            assert (rec, delay) == recall_delay(n, m) or np.isnan(delay), f"{n}: V and M differ"
            row[f"{label}_recall"], row[f"{label}_delay"] = f"{rec:.2f}", f"{delay:,.0f}"
        rows.append(row)
    save(pd.DataFrame(rows), "twin_stream_level")


def stream_mechanisms(d):
    """Tables for the temporal analysis (Appendix): episode recall and median detection
    delay under the stream-level protocol for the 24 covariate shift scenarios.
    Recall = share of the 100 evaluation streams with at least one alarm in windows 10-19
    (stream-level threshold). Delay = median number of post-drift observations until the
    first alarm, detected streams only (500 = alarm in the first post-drift window); shown
    only if the Wilson 95 % lower bound of the recall exceeds the detector's achieved
    stream-level false alarm rate on the validation streams, otherwise '-' (the alarms
    cannot be told apart from false alarms)."""
    ev = d["windows"][d["windows"].window >= DRIFT_WINDOW].copy()
    ev["thr"] = ev.detector.map({n: d["thr_stream"][config_id(n)]["threshold"] for n in ORDER})
    ev["alarm_stream"] = ev.score > ev.thr
    first = ev[ev.alarm_stream].groupby(["detector", "scenario", "replicate"]).window.min()
    n_streams = ev.replicate.nunique()
    for target in config.MECHANISM_TARGETS:
        cols = [(f"{m}_s{s}", f"V_{m}_{target}_s{s}") for m in config.MECHANISMS
                for s in range(1, len(config.STRENGTH_LEVELS_KL) + 1)]
        recall_rows, delay_rows = [], []
        for n in ORDER:
            fpr = d["fpr_validation"][config_id(n)]["achieved_stream_fpr"]
            rec, dly = {"detector": n}, {"detector": n}
            for c, sid in cols:
                f = first.xs((n, sid), level=["detector", "scenario"]) if (n, sid) in first.index.droplevel(2) \
                    else pd.Series(dtype=float)
                k = len(f)
                rec[c] = f"{k / n_streams:.2f}"
                distinguishable = k > 0 and wilson(k, n_streams)[0] > fpr
                dly[c] = f"{((f - DRIFT_WINDOW + 1) * WINDOW_SIZE).median():.0f}" if distinguishable else "-"
            recall_rows.append(rec)
            delay_rows.append(dly)
        save(pd.DataFrame(recall_rows), f"stream_recall_{target}")
        save(pd.DataFrame(delay_rows), f"stream_delay_{target}")
    # compact appendix table: relevant feature at s3 (recall %, delay) and the highest
    # recall over all 12 irrelevant-feature scenarios
    rec = {t: pd.read_csv(OUT / f"stream_recall_{t}.csv", dtype=str).set_index("detector")
           for t in config.MECHANISM_TARGETS}
    dly = pd.read_csv(OUT / "stream_delay_relevant.csv", dtype=str).set_index("detector")
    rows = []
    for n in ORDER:
        row = {"detector": n}
        for m in config.MECHANISMS:
            row[f"{m}_recall"] = f"{100 * float(rec['relevant'].loc[n, f'{m}_s3']):.0f}"
            row[f"{m}_delay"] = dly.loc[n, f"{m}_s3"]
        row["irrelevant_max_recall"] = f"{100 * rec['irrelevant'].loc[n].astype(float).max():.0f}"
        rows.append(row)
    save(pd.DataFrame(rows), "stream_key_results")


def drift_parameters_matching(d):
    """Parameter table of the sensitivity analysis: drift parameters under KL matching and
    marginal matching at s2 (latent SD units)."""
    kl = config.STRENGTH_LEVELS_KL[config.MARGINAL_CONTROL_STRENGTH - 1]
    fmt = {"location": "{:.3f} SD", "scale": "x {:.3f}", "mixture": "{:.3f} SD"}
    rows = []
    for m in config.MARGINAL_CONTROL_MECHANISMS:
        hr = dgp.virtual_parameter(m, "relevant", kl)
        for matching, h in (("KL", dgp.virtual_parameter(m, "irrelevant", kl)), ("Marginal", hr)):
            rows.append({"mechanism": m.capitalize(), "matching": matching, "heart_rate": fmt[m].format(hr),
                         "height": fmt[m].format(h), "latent_kl_heart_rate": f"{dgp.mechanism_kl(m, 'relevant', hr):.4f}",
                         "latent_kl_height": f"{dgp.mechanism_kl(m, 'irrelevant', h):.4f}"})
    save(pd.DataFrame(rows), "drift_parameters_matching")


TABLES = [detectors_table, control_scenarios, mechanism_rates, twin_pairs_harm, alarm_harm_spearman,
          stream_level_fpr, window_thresholds_on_streams, pre_drift_rates, relevance_difference_matching,
          twin_stream_level, stream_mechanisms, drift_parameters_matching]

if __name__ == "__main__":
    data = load()
    print(f"Writing tables to {OUT}")
    for table in TABLES:
        table(data)
