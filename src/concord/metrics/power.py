"""
Statistical power for agreement studies.

A non-significant kappa has two very different explanations, and reporting
the p-value alone doesn't distinguish them:

  1. The raters genuinely don't agree beyond chance.
  2. The raters may well agree, but there weren't enough items to tell.

These call for opposite responses. The first says your judges are
unreliable. The second says your *study* is uninformative and you should
rate more items before concluding anything.

The cleanest diagnostic is the critical value: given this many items and
these marginal distributions, how large would kappa have to be to reach
significance at all? If the answer is higher than any kappa you could
realistically expect, the study was never capable of detecting agreement
and the p-value carries no information about the judges.

`minimum_detectable_kappa` answers that analytically. `power_curve` and
`required_sample_size` answer the related planning questions by simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import stats

from .agreement import cohen_kappa, cohen_kappa_standard_error_null, confusion_matrix


@dataclass
class PowerResult:
    """What a given sample size can and cannot detect."""

    n_items: int
    observed_kappa: float | None
    critical_kappa: float
    alpha: float
    standard_error_null: float
    is_observed_significant: bool | None = None
    achieved_power: float | None = None
    power_target: float | None = None
    n_required_for_target: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def is_underpowered(self) -> bool:
        """
        True when the study could not have detected even substantial agreement.

        The 0.61 threshold is the conventional lower edge of "substantial"
        agreement. If the critical value sits above that, the design cannot
        distinguish substantial agreement from chance -- which makes a
        non-significant result uninformative rather than negative.
        """
        return self.critical_kappa > 0.61

    def summary(self) -> str:
        lines = [
            f"n = {self.n_items} items, alpha = {self.alpha}",
            f"Critical kappa (smallest significant value here): {self.critical_kappa:.4f}",
        ]
        if self.observed_kappa is not None:
            verdict = "significant" if self.is_observed_significant else "not significant"
            lines.append(f"Observed kappa {self.observed_kappa:.4f} -> {verdict}")
        if self.achieved_power is not None:
            lines.append(
                f"Power to detect kappa = {self.power_target:.2f}: {self.achieved_power:.1%}"
            )
        if self.n_required_for_target is not None:
            lines.append(
                f"Items needed for 80% power at that effect: {self.n_required_for_target}"
            )
        return "\n".join(lines)


def minimum_detectable_kappa(
    rater_a: Sequence,
    rater_b: Sequence,
    categories: Sequence | None = None,
    alpha: float = 0.05,
) -> float:
    """
    Smallest kappa that would reach significance given this design.

    Derived by inverting the null-hypothesis significance test: the test
    rejects when |kappa / SE_null| exceeds the critical z, so the critical
    kappa is simply z * SE_null. Because SE_null depends only on the
    marginals and the item count -- not on the observed kappa -- this is a
    property of the study design, computable before any agreement is
    measured.
    """
    se_null = cohen_kappa_standard_error_null(rater_a, rater_b, categories)
    if np.isnan(se_null):
        return float("nan")
    z_critical = stats.norm.ppf(1.0 - alpha / 2.0)
    return float(z_critical * se_null)


def _simulate_kappa_significance(
    marginal: np.ndarray,
    n_items: int,
    true_kappa: float,
    alpha: float,
    n_simulations: int,
    rng: np.random.Generator,
) -> float:
    """
    Fraction of simulated studies that reach significance at a given true kappa.

    Ratings are generated with a copy-or-draw mixture: with probability
    equal to the target kappa the second rater reproduces the first,
    otherwise it draws independently from the marginal distribution. That
    construction yields an expected kappa exactly equal to the mixing
    probability, which makes it a clean generator for power simulation.
    """
    n_categories = len(marginal)
    categories = list(range(n_categories))
    z_critical = stats.norm.ppf(1.0 - alpha / 2.0)

    significant = 0
    usable = 0

    for _ in range(n_simulations):
        first = rng.choice(n_categories, size=n_items, p=marginal)
        copied = rng.random(n_items) < true_kappa
        independent = rng.choice(n_categories, size=n_items, p=marginal)
        second = np.where(copied, first, independent)

        try:
            kappa = cohen_kappa(first.tolist(), second.tolist(), categories)
            se = cohen_kappa_standard_error_null(first.tolist(), second.tolist(), categories)
        except ValueError:
            continue

        if np.isnan(kappa) or np.isnan(se) or se <= 0:
            continue

        usable += 1
        if abs(kappa / se) > z_critical:
            significant += 1

    if usable == 0:
        return float("nan")
    return significant / usable


def power_curve(
    marginal: Sequence[float],
    n_items: int,
    kappa_values: Sequence[float] | None = None,
    alpha: float = 0.05,
    n_simulations: int = 2_000,
    seed: int | None = 20250817,
) -> dict[float, float]:
    """Simulated power across a range of true kappa values, for one sample size."""
    weights = np.asarray(marginal, dtype=float)
    if weights.sum() <= 0:
        raise ValueError("Marginal distribution must have positive total mass.")
    weights = weights / weights.sum()

    if kappa_values is None:
        kappa_values = [0.2, 0.4, 0.6, 0.8]

    rng = np.random.default_rng(seed)
    return {
        float(k): _simulate_kappa_significance(
            weights, n_items, float(k), alpha, n_simulations, rng
        )
        for k in kappa_values
    }


def required_sample_size(
    marginal: Sequence[float],
    true_kappa: float,
    power_target: float = 0.80,
    alpha: float = 0.05,
    max_n: int = 500,
    n_simulations: int = 1_000,
    seed: int | None = 20250817,
) -> int | None:
    """
    Smallest item count reaching the target power, found by expanding search.

    Returns None if `max_n` items still fall short. Uses a coarse scan
    followed by a local refinement rather than a full sweep, because each
    candidate costs a full simulation batch.
    """
    if not 0.0 < true_kappa < 1.0:
        raise ValueError("true_kappa must lie strictly between 0 and 1.")
    if not 0.0 < power_target < 1.0:
        raise ValueError("power_target must lie strictly between 0 and 1.")

    weights = np.asarray(marginal, dtype=float)
    if weights.sum() <= 0:
        raise ValueError("Marginal distribution must have positive total mass.")
    weights = weights / weights.sum()

    rng = np.random.default_rng(seed)

    coarse_hit: int | None = None
    previous = 10
    for candidate in range(10, max_n + 1, 10):
        power = _simulate_kappa_significance(
            weights, candidate, true_kappa, alpha, n_simulations, rng
        )
        if not np.isnan(power) and power >= power_target:
            coarse_hit = candidate
            break
        previous = candidate

    if coarse_hit is None:
        return None

    # Refine within the bracket we just crossed.
    for candidate in range(max(2, previous), coarse_hit + 1):
        power = _simulate_kappa_significance(
            weights, candidate, true_kappa, alpha, n_simulations, rng
        )
        if not np.isnan(power) and power >= power_target:
            return candidate
    return coarse_hit


def analyze_power(
    rater_a: Sequence,
    rater_b: Sequence,
    categories: Sequence | None = None,
    alpha: float = 0.05,
    power_target_kappa: float = 0.61,
    n_simulations: int = 2_000,
    seed: int | None = 20250817,
) -> PowerResult:
    """
    Full power diagnostic for an observed rating pair.

    `power_target_kappa` defaults to 0.61, the conventional lower edge of
    "substantial" agreement -- the effect size most agreement studies
    implicitly hope to demonstrate.
    """
    observed_kappa = cohen_kappa(rater_a, rater_b, categories)
    se_null = cohen_kappa_standard_error_null(rater_a, rater_b, categories)
    critical = minimum_detectable_kappa(rater_a, rater_b, categories, alpha)

    n_items = len(list(rater_a))
    result = PowerResult(
        n_items=n_items,
        observed_kappa=None if np.isnan(observed_kappa) else float(observed_kappa),
        critical_kappa=critical,
        alpha=alpha,
        standard_error_null=se_null,
    )

    if not np.isnan(observed_kappa) and not np.isnan(critical):
        result.is_observed_significant = bool(abs(observed_kappa) > critical)

    # Pooled marginal drives the simulation, so the generated data resemble
    # the real rating distribution rather than a uniform one.
    matrix, cats = confusion_matrix(rater_a, rater_b, categories)
    pooled = (matrix.sum(axis=1) + matrix.sum(axis=0)) / 2.0
    if pooled.sum() > 0:
        pooled = pooled / pooled.sum()
        rng = np.random.default_rng(seed)
        result.power_target = power_target_kappa
        result.achieved_power = _simulate_kappa_significance(
            pooled, n_items, power_target_kappa, alpha, n_simulations, rng
        )
        result.n_required_for_target = required_sample_size(
            pooled,
            power_target_kappa,
            power_target=0.80,
            alpha=alpha,
            n_simulations=max(500, n_simulations // 4),
            seed=seed,
        )

    if result.is_underpowered:
        result.notes.append(
            f"Critical kappa is {critical:.3f}, above the 0.61 'substantial' "
            "threshold. This design could not have detected substantial agreement, "
            "so a non-significant result here says more about the sample size "
            "than about the raters."
        )

    if (
        result.is_observed_significant is False
        and result.observed_kappa is not None
        and result.observed_kappa > 0.35
    ):
        result.notes.append(
            f"Observed kappa ({result.observed_kappa:.3f}) is moderate but falls "
            f"below the critical value ({critical:.3f}) purely because n = {n_items}. "
            "Non-significance here is a sample-size artefact, not evidence of disagreement."
        )

    return result
