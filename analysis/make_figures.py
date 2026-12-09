# Figures of the thesis that show the generated data (Chapter 3). Drawn from
# the Phase C files of data_generation/ (run step1-step3 first).
#
#   scenarios_px_pyx          Figure 2: no drift, pure concept drift (theta 0.6) and
#                             virtual drift (location, relevant, s3). Top row P(X):
#                             distribution of heart rate, C00 vs scenario. Bottom row
#                             P(y|X): mean true risk per heart-rate bin on the SAME
#                             post-drift patients, once with the original risk function
#                             (p_sepsis_old_function) and once with the actual one
#                             (p_sepsis); the gap is therefore the change of P(y|X) only.
#   twin_pairs                Figure 6: both twin pairs (coupled vs treatment shift,
#                             separated vs population shift), each pair in its own frame.
#   mechanism_distributions   Figure 1: Block 2, location, scale and mixture; rows =
#                             relevant (heart rate) / irrelevant (height); target-feature
#                             distribution at s1-s3 against C00.
#   mechanism_dependency      Figure 5: Block 2, dependency; scatter of the target
#                             feature against its partner (respiratory rate / age),
#                             before (C00) and after (s3), with the correlations.
#
# Every comparison uses the rows AFTER the drift point (Phase C rows
# 5,000-9,999). "Before" is the same rows of C00_no_drift: all scenarios share
# the same patients, so the only difference between two curves is the
# scenario's own change. In the bottom rows, every heart-rate bin with at least
# one patient is drawn, so the outer bins rest on few patients and are noisy.
#
# Usage:   python3 make_figures.py
# Output:  results/figures/{name}.png (300 dpi) and .pdf

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_generation"))
import config as c  # noqa: E402

FIGURE_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"
DRIFT_POINT = int(round(c.DRIFT_POINT_FRACTION * c.PHASE_C_SIZE))
HR_BINS = np.arange(25, 171, 5)  # covers the whole observed heart-rate range
MIN_BIN = 1
N_SCATTER = 1500
GRAY, BLUE = "#7f7f7f", "#0072B2"
SHADES = ["#9ecae1", "#4292c6", "#08519c"]  # s1, s2, s3
# scenario figures: top row (distribution) blue, bottom row (risk function) purple;
# dashed light = without drift, solid dark = with drift
BLUE_DARK, BLUE_LIGHT = "#08519c", "#6baed6"
PURPLE_DARK, PURPLE_LIGHT = "#54278f", "#9e9ac8"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def post(scenario_id):
    return pd.read_csv(c.PHASE_C_DIR / f"{scenario_id}.csv").iloc[DRIFT_POINT:].reset_index(drop=True)


def save(fig, name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def density(ax, values, bins, **kw):
    h, e = np.histogram(values, bins=bins, density=True)
    ax.step(e[:-1], h, where="post", **kw)


def binned_mean(df, col):
    b = pd.cut(df["heart_rate"], HR_BINS)
    g = df.groupby(b, observed=False)[col].agg(["mean", "size"])
    mids = (HR_BINS[:-1] + HR_BINS[1:]) / 2
    return mids[g["size"].to_numpy() >= MIN_BIN], g["mean"].to_numpy()[g["size"].to_numpy() >= MIN_BIN]


HR_HIST_BINS = np.arange(30, 151, 2.5)


def draw_scenario(top, bot, sid, title, base):
    df = post(sid)
    density(top, base["heart_rate"], HR_HIST_BINS, color=BLUE_LIGHT, ls="--", lw=1.5, label="C00 (no drift)")
    density(top, df["heart_rate"], HR_HIST_BINS, color=BLUE_DARK, lw=1.5, label="scenario")
    top.set_title(f"{title}\n{sid}")
    x, y = binned_mean(df, "p_sepsis_old_function")
    bot.plot(x, y, color=PURPLE_LIGHT, ls="--", lw=1.5, label="original risk function")
    x, y = binned_mean(df, "p_sepsis")
    bot.plot(x, y, color=PURPLE_DARK, lw=1.5, label="actual risk function")
    bot.set_xlabel("heart rate (bpm)")
    dpx = "P(X) changes" if sid != "C00_no_drift" and not sid.startswith("C_") else "P(X) unchanged"
    dpy = "P(y|X) changes" if c.SCENARIOS[sid]["theta"] > 0 else "P(y|X) unchanged"
    bot.text(0.03, 0.97, f"{dpx}\n{dpy}", transform=bot.transAxes, va="top", fontsize=7.5, color="#444444")


def finish_scenario_figure(fig, axes):
    """Common y-range per row, x-range, row labels, legend below, title."""
    for r in range(2):
        top = max(ax.get_ylim()[1] for ax in axes[r])
        for ax in axes[r]:
            ax.set_ylim(0, top)
    for ax in axes.flat:
        ax.set_xlim(25, 170)
    axes[0, 0].set_ylabel("P(X): density of heart rate")
    axes[1, 0].set_ylabel("P(y|X): mean true risk\nper heart-rate bin")
    handles = axes[0, -1].get_legend_handles_labels()[0] + axes[1, -1].get_legend_handles_labels()[0]
    labels = axes[0, -1].get_legend_handles_labels()[1] + axes[1, -1].get_legend_handles_labels()[1]
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("Post-drift patients (Phase C rows 5,000-9,999); same patients in every scenario", fontsize=9)


def scenario_columns(columns, name):
    base = post("C00_no_drift")
    fig, axes = plt.subplots(2, len(columns), figsize=(2.6 * len(columns), 4.6), squeeze=False,
                             constrained_layout=True)
    for j, (sid, title) in enumerate(columns):
        draw_scenario(axes[0, j], axes[1, j], sid, title, base)
    finish_scenario_figure(fig, axes)
    save(fig, name)


def twin_pairs(pairs, name):
    """Each pair (mixed drift, virtual twin) in its own frame."""
    base = post("C00_no_drift")
    fig = plt.figure(figsize=(2.75 * 2 * len(pairs), 4.9), layout="constrained")
    axes = np.empty((2, 2 * len(pairs)), dtype=object)
    for k, sub in enumerate(fig.subfigures(1, len(pairs), wspace=0.03)):
        sub.set_edgecolor("#444444")
        sub.set_linewidth(0.8)
        axes[:, 2 * k:2 * k + 2] = sub.subplots(2, 2)
        for j, (sid, title) in enumerate(pairs[k]):
            draw_scenario(axes[0, 2 * k + j], axes[1, 2 * k + j], sid, title, base)
    finish_scenario_figure(fig, axes)
    for k in range(1, len(pairs)):
        axes[0, 2 * k].set_ylabel("P(X): density of heart rate")
        axes[1, 2 * k].set_ylabel("P(y|X): mean true risk\nper heart-rate bin")
    save(fig, name)


def mechanisms():
    base = post("C00_no_drift")
    rows = [("relevant", "heart_rate", "respiratory_rate", "bpm", np.arange(25, 166, 2.5)),
            ("irrelevant", "height", "age", "cm", np.arange(130, 216, 2))]
    note = "post-drift rows; C00 = same patients without drift"

    fig, axes = plt.subplots(2, 3, figsize=(9, 5.6), layout="constrained")
    for i, (target, feat, _, unit, bins) in enumerate(rows):
        for j, mech in enumerate(["location", "scale", "mixture"]):
            ax = axes[i, j]
            density(ax, base[feat], bins, color=GRAY, ls="--", lw=1.2, label="C00")
            for s in (1, 2, 3):
                density(ax, post(f"V_{mech}_{target}_s{s}")[feat], bins, color=SHADES[s - 1], lw=1.2, label=f"s{s}")
            ax.set_title(f"{mech}, {target}")
            ax.set_xlabel(f"{feat} ({unit})")
        axes[i, 0].set_ylabel("density")
        axes[i, 2].legend(frameon=False, loc="upper right")
    fig.suptitle(f"Block 2: location, scale and mixture ({note})", fontsize=9)
    save(fig, "mechanism_distributions")

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.6), layout="constrained")
    idx = np.random.default_rng(0).choice(len(base), size=N_SCATTER, replace=False)
    for i, (target, feat, partner, unit, _) in enumerate(rows):
        corr = [np.corrcoef(post(f"V_dependency_{target}_s{s}")[[feat, partner]].to_numpy().T)[0, 1] for s in (1, 2, 3)]
        r0 = np.corrcoef(base[[feat, partner]].to_numpy().T)[0, 1]
        rs = " / ".join(f"{r:.2f}" for r in corr)
        for k, (df, col, lab, rtxt) in enumerate([
                (base, GRAY, f"{target}: before (C00)", f"r = {r0:.2f}"),
                (post(f"V_dependency_{target}_s3"), BLUE, f"{target}: after (s3)",
                 f"r = {corr[2]:.2f}\n(s1/s2/s3: {rs})")]):
            ax = axes[i, k]
            ax.scatter(df[feat].to_numpy()[idx], df[partner].to_numpy()[idx], s=3, alpha=0.35, color=col, lw=0)
            ax.set_title(lab)
            ax.text(0.03, 0.97, rtxt, transform=ax.transAxes, va="top", fontsize=7.5, color="#444444")
            ax.set_xlabel(f"{feat} ({unit})")
        axes[i, 0].set_ylabel(partner)
        axes[i, 1].sharex(axes[i, 0])
        axes[i, 1].sharey(axes[i, 0])
        axes[i, 1].tick_params(labelleft=False)
    fig.suptitle(f"Block 2: dependency ({note})", fontsize=9)
    save(fig, "mechanism_dependency")


if __name__ == "__main__":
    scenario_columns([("C00_no_drift", "No drift"),
                      (f"C_concept_t{max(c.CONCEPT_THETAS):.1f}", "Pure concept drift"),
                      ("V_location_relevant_s3", "Virtual drift")], "scenarios_px_pyx")
    twin_pairs([[(f"M_coupled_t{c.TWIN_THETA:.1f}", "Coupled (mixed)"), ("V_treatment_shift", "Virtual twin")],
                [(f"M_separated_t{c.TWIN_THETA:.1f}", "Separated (mixed)"), ("V_population_shift", "Virtual twin")]],
               "twin_pairs")
    mechanisms()
    print(f"Figures written to {FIGURE_DIR}")
