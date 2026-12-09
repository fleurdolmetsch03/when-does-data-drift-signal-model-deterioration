# Computes the detection statistics of one stream: for every needed
# (representation, statistic) pair, one StatResult per test window.
# Shared by the calibration and evaluation scripts.
#
# Per stream, every information source and every representation is
# computed once and reused by all statistics. Representations are fitted on
# the stream's own Phase A; SRP gets the stream's representation seed. For
# distance-based statistics on representations with unequal component
# spread (PCA, SRP), the components are additionally standardised with a
# scaler fitted on Phase A.

import time

import numpy as np
from sklearn.preprocessing import StandardScaler

from registry import REPRESENTATIONS, STATISTICS


def needed_pairs(configurations):
    """{(representation, statistic): detector name}, one entry per detector."""
    return {(c["representation"], c["statistic"]): c["name"] for c in configurations}


def evaluate_stream(ctx, phase_a, reference, windows, pairs, rep_seed, stat_seed):
    """Returns (results, info): results[(rep, stat)] = list of StatResult, one per window.
    stat_seed(detector_name) gives the seed of that detector's random generator."""
    reps = {r for r, _ in pairs}
    sources = {REPRESENTATIONS[r].source for r in reps}

    source_ref = {s: ctx.get(s, reference) for s in sources}
    source_win = {s: [ctx.get(s, w) for w in windows] for s in sources}
    source_a = {}

    def phase_a_output(source):
        if source not in source_a:
            source_a[source] = ctx.get(source, phase_a)
        return source_a[source]

    arrays, info = {}, {"fit_seconds": {}, "srp_invisible_features": None}
    for name in reps:
        rep = REPRESENTATIONS[name]
        t0 = time.perf_counter()
        state = rep.fit(phase_a_output(rep.source), rep_seed) if rep.fit else None
        info["fit_seconds"][name] = time.perf_counter() - t0
        ref = rep.transform(state, source_ref[rep.source])
        wins = [rep.transform(state, out) for out in source_win[rep.source]]
        arrays[(name, False)] = (ref, wins)

        needs_alignment = rep.units == "unequal_spread" and any(
            STATISTICS[s].distance_based for r, s in pairs if r == name
        )
        if needs_alignment:
            scaler = StandardScaler().fit(rep.transform(state, phase_a_output(rep.source)))
            arrays[(name, True)] = (scaler.transform(ref), [scaler.transform(w) for w in wins])

        if name == "srp":
            import srp as _srp
            from raw_numeric import NUMERIC_FEATURES
            info["srp_invisible_features"] = _srp.invisible_features(state, NUMERIC_FEATURES)

    results, seconds = {}, {}
    for rep_name, stat_name in pairs:
        rep, stat = REPRESENTATIONS[rep_name], STATISTICS[stat_name]
        aligned = stat.distance_based and rep.units == "unequal_spread"
        ref, wins = arrays[(rep_name, aligned)]
        t0 = time.perf_counter()
        stat_rng = np.random.default_rng(stat_seed(pairs[(rep_name, stat_name)]))
        results[(rep_name, stat_name)] = [stat.compute(ref, w, stat_rng) for w in wins]
        seconds[(rep_name, stat_name)] = (time.perf_counter() - t0) / len(wins)
    info["statistic_seconds_per_window"] = seconds
    return results, info
