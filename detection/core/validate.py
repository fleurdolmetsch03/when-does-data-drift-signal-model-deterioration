# Checks every detector configuration against the rules that make a
# combination of building blocks valid (thesis, Section 3.5: not every
# combination is feasible or meaningful):
#   rule 1 - technically compatible: the statistic accepts the data type of
#            the representation (continuous vs. discrete);
#   rule 2 - not redundant: a scale-invariant test on a rescaled copy of a
#            representation gives the same result as on the original;
#   rule 3 - comparable units: distance-based statistics must not mix
#            features on different scales.
# For distance-based statistics on representations with unequal component
# spread (PCA, SRP), the pipeline standardises the components on Phase A
# first (engine.py), so these pass.

from registry import REPRESENTATIONS, STATISTICS


def check(config):
    """Returns a list of reasons why the configuration is invalid (empty = valid)."""
    rep = REPRESENTATIONS.get(config["representation"])
    stat = STATISTICS.get(config["statistic"])
    if rep is None or stat is None:
        return [f"unknown building block: {config['representation']} / {config['statistic']}"]
    reasons = []
    if stat.input != rep.output:
        reasons.append(f"rule 1: {stat.name} needs {stat.input} values, {rep.name} gives {rep.output}")
    if rep.duplicate_of and stat.scale_invariant:
        reasons.append(f"rule 2: {stat.name} on {rep.name} is identical to {stat.name} on {rep.duplicate_of}")
    if stat.distance_based and rep.units == "mixed":
        reasons.append(f"rule 3: {stat.name} on {rep.name} mixes units (use the standardised representation)")
    return reasons


def validate_all(configurations):
    """Raises ValueError listing every invalid configuration; returns them unchanged otherwise."""
    problems = {c["id"]: check(c) for c in configurations}
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        lines = [f"{cid}: {'; '.join(r)}" for cid, r in problems.items()]
        raise ValueError("Invalid configurations:\n" + "\n".join(lines))
    ids = [c["id"] for c in configurations]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate configuration ids.")
    return configurations
