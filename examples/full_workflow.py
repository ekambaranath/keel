"""
A complete reliability workflow on synthetic data.

Run with:  PYTHONPATH=src python3 examples/full_workflow.py

This walks through the four kinds of evidence Concord can use, then shows
the gate's verdict for two contrasting scenarios: an underpowered study
with an unstable judge, and a well-designed one. The point of showing both
is that a gate which only ever blocks would be useless -- it has to be able
to say yes.

All data here is synthetic and generated with fixed seeds, so the output is
reproducible.
"""

from __future__ import annotations

import numpy as np

from concord import (
    analyze_pair,
    analyze_power,
    analyze_stability,
    decompose,
    evaluate,
    probe_paired,
)

RULE = "=" * 74


def banner(text: str) -> None:
    print()
    print(RULE)
    print(text)
    print(RULE)


def weak_study() -> None:
    """Few items, a wobbly judge -- the gate should decline."""
    banner("SCENARIO 1: small sample, unstable judge")

    judge_a = [3, 2, 4, 3, 1, 2, 4, 3]
    judge_b = [3, 3, 4, 2, 1, 3, 3, 3]

    agreement = analyze_pair(judge_a, judge_b, scale_type="ordinal", n_resamples=4000)
    power = analyze_power(judge_a, judge_b, n_simulations=1200)
    structure = decompose(judge_a, judge_b, "judge_a", "judge_b")

    # The same judge re-run over the same items, drifting between sessions.
    rng = np.random.default_rng(31)
    retest = [
        [float(score), float(np.clip(score + rng.choice([-1, 0, 1]), 1, 4))]
        for score in judge_a
    ]
    stability = analyze_stability(retest)

    print(agreement.summary())
    print()
    print(power.summary())
    print()
    print(stability.summary())
    print()
    print(evaluate(agreement, power, stability=stability, decomposition=structure).render())


def strong_study() -> None:
    """Enough items, a steady judge -- the gate should allow the headline."""
    banner("SCENARIO 2: adequate sample, stable judge")

    rng = np.random.default_rng(21)
    judge_a = rng.integers(1, 5, 60).tolist()
    judge_b = [
        int(value)
        if rng.random() < 0.9
        else int(np.clip(value + rng.choice([-1, 1]), 1, 4))
        for value in judge_a
    ]

    agreement = analyze_pair(judge_a, judge_b, scale_type="ordinal", n_resamples=4000)
    power = analyze_power(judge_a, judge_b, n_simulations=1200)
    stability = analyze_stability([[float(v), float(v)] for v in judge_a])
    structure = decompose(judge_a, judge_b, "judge_a", "judge_b")

    report = evaluate(agreement, power, stability=stability, decomposition=structure)
    print(report.render())

    if report.may_report_headline:
        print()
        print(f"Reportable: {report.headline_metric} = {report.headline_value:.4f}")


def self_preference_probe() -> None:
    """A judge scoring its own model family against a rival's, item by item."""
    banner("SCENARIO 3: self-preference probe")

    own_family = [4, 4, 3, 4, 5, 4, 3, 4, 4, 5, 4, 3]
    rival_family = [3, 3, 2, 3, 4, 2, 2, 3, 3, 4, 3, 2]

    result = probe_paired(own_family, rival_family, "JudgeX", "family-x")
    print(result.summary())
    print()
    for note in result.notes:
        print(f"  note: {note}")


def main() -> None:
    weak_study()
    strong_study()
    self_preference_probe()
    print()


if __name__ == "__main__":
    main()
