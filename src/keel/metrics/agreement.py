"""
Inter-rater agreement metrics.

The central idea here is that picking an agreement statistic is not a
formality -- it encodes an assumption about your rating scale, and getting
it wrong changes the answer.

Cohen's kappa treats every disagreement as equally bad. On a nominal scale
(cat / dog / bird) that's correct: confusing a cat for a dog is no better
or worse than confusing a cat for a bird. But on an *ordinal* rubric
(0=absent, 1=generic, 2=specific, 3=detailed, 4=comprehensive), a 1-vs-2
disagreement between two judges is a near-miss, while 1-vs-4 is a serious
divergence. Unweighted kappa scores them identically and throws the
ordering away.

Quadratic-weighted kappa keeps the ordering. It is the standard instrument
for ordinal rubrics, and on real rubric data it usually reports a
*different* -- often higher -- number than unweighted kappa.

`analyze_pair` is the main entry point: it picks the right statistic for
the declared scale type, computes it, and attaches a bootstrap confidence
interval so you can see whether the estimate is distinguishable from
chance at your sample size.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from scipy import stats

ScaleType = Literal["nominal", "ordinal", "interval"]
WeightScheme = Literal["none", "linear", "quadratic"]


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------


@dataclass
class AgreementResult:
    """Outcome of an agreement computation, with everything needed to judge it."""

    statistic: str
    value: float
    n_items: int
    n_raters: int
    scale_type: ScaleType
    # Recorded explicitly rather than inferred from `statistic`, because the
    # display name is for humans and substring-matching it is a trap:
    # "unweighted" contains "weighted".
    weights: WeightScheme = "none"
    observed_agreement: float | None = None
    expected_agreement: float | None = None
    standard_error_null: float | None = None
    z_score: float | None = None
    p_value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    ci_method: str | None = None
    ci_level: float = 0.95
    notes: list[str] = field(default_factory=list)

    @property
    def ci_includes_chance(self) -> bool | None:
        """True when the interval spans 0, i.e. chance agreement isn't excluded."""
        if self.ci_low is None or self.ci_high is None:
            return None
        return self.ci_low <= 0.0 <= self.ci_high

    def interpretation(self) -> str:
        """Landis & Koch (1977) band. A convention, not a law -- treat as a label."""
        return landis_koch_band(self.value)

    def summary(self) -> str:
        parts = [f"{self.statistic} = {self.value:.4f}"]
        if self.ci_low is not None:
            parts.append(f"95% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]")
        if self.p_value is not None:
            parts.append(f"p = {self.p_value:.4f}")
        parts.append(f"({self.interpretation()})")
        return "  ".join(parts)


def landis_koch_band(value: float) -> str:
    """Conventional descriptive bands for kappa-family statistics."""
    if value < 0.00:
        return "poor (worse than chance)"
    if value < 0.21:
        return "slight"
    if value < 0.41:
        return "fair"
    if value < 0.61:
        return "moderate"
    if value < 0.81:
        return "substantial"
    return "almost perfect"


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------


def _validate_pair(
    rater_a: Sequence, rater_b: Sequence
) -> tuple[list, list]:
    a, b = list(rater_a), list(rater_b)
    if len(a) != len(b):
        raise ValueError(
            f"Raters must score the same items: got {len(a)} and {len(b)} ratings."
        )
    if len(a) == 0:
        raise ValueError("Cannot compute agreement on zero items.")
    if any(x is None for x in a + b):
        raise ValueError(
            "Missing ratings found. Cohen's kappa requires complete pairs -- "
            "use krippendorff_alpha(), which handles missing data, instead."
        )
    return a, b


def _category_list(
    values: Sequence, categories: Sequence | None
) -> list:
    if categories is not None:
        cats = list(categories)
        unknown = set(values) - set(cats)
        if unknown:
            raise ValueError(
                f"Ratings {sorted(unknown)} are not in the declared category set {cats}."
            )
        return cats
    return sorted(set(values))


# --------------------------------------------------------------------------
# Confusion matrix + weights
# --------------------------------------------------------------------------


def confusion_matrix(
    rater_a: Sequence, rater_b: Sequence, categories: Sequence | None = None
) -> tuple[np.ndarray, list]:
    """Joint proportion matrix for two raters, plus the category ordering used."""
    a, b = _validate_pair(rater_a, rater_b)
    cats = _category_list(a + b, categories)
    index = {c: i for i, c in enumerate(cats)}

    matrix = np.zeros((len(cats), len(cats)), dtype=float)
    for x, y in zip(a, b):
        matrix[index[x], index[y]] += 1.0
    return matrix / len(a), cats


def weight_matrix(n_categories: int, scheme: WeightScheme) -> np.ndarray:
    """
    Disagreement weights: 0 on the diagonal, rising with distance off it.

    Normalising by (k-1) puts the maximum weight at 1.0 regardless of how
    many categories there are. That normalisation cancels in the kappa
    ratio, so the resulting statistic is unchanged if you declare extra
    categories at the ends of the scale that nobody actually used --
    a useful robustness property when a rubric's extreme levels go unused.
    """
    if n_categories < 2:
        raise ValueError("Need at least 2 categories to build a weight matrix.")

    distance = np.abs(np.subtract.outer(np.arange(n_categories), np.arange(n_categories)))
    span = n_categories - 1

    if scheme == "none":
        return (distance > 0).astype(float)
    if scheme == "linear":
        return distance / span
    if scheme == "quadratic":
        return (distance / span) ** 2
    raise ValueError(f"Unknown weight scheme: {scheme!r}")


# --------------------------------------------------------------------------
# Cohen's kappa (weighted and unweighted)
# --------------------------------------------------------------------------


def cohen_kappa(
    rater_a: Sequence,
    rater_b: Sequence,
    categories: Sequence | None = None,
    weights: WeightScheme = "none",
) -> float:
    """
    Cohen's kappa for two raters, optionally weighted.

    kappa = 1 - (weighted observed disagreement / weighted expected disagreement)

    With weights="none" this reduces to the familiar (po - pe) / (1 - pe).
    """
    observed, cats = confusion_matrix(rater_a, rater_b, categories)

    if len(cats) < 2:
        # Every rating fell in one category. Agreement is trivially total,
        # but there is no variance for chance to explain, so kappa is
        # undefined rather than 1.0. Returning nan says so honestly.
        return float("nan")

    weight = weight_matrix(len(cats), weights)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))

    disagreement_observed = float((weight * observed).sum())
    disagreement_expected = float((weight * expected).sum())

    if disagreement_expected == 0.0:
        # Every rating identical for both raters: agreement is total but
        # kappa is undefined (no variance for chance to explain).
        return float("nan")
    return 1.0 - disagreement_observed / disagreement_expected


def cohen_kappa_standard_error_null(
    rater_a: Sequence, rater_b: Sequence, categories: Sequence | None = None
) -> float:
    """
    Standard error of unweighted kappa under H0: kappa = 0.

    This is the SE used for significance testing (Fleiss, Cohen & Everitt
    1969). It is *not* the SE you would use to build a confidence interval
    around a non-zero kappa -- for that, use the bootstrap.
    """
    observed, cats = confusion_matrix(rater_a, rater_b, categories)
    n = len(list(rater_a))

    row = observed.sum(axis=1)
    col = observed.sum(axis=0)
    p_expected = float((row * col).sum())

    cross = float(sum(row[i] * col[i] * (row[i] + col[i]) for i in range(len(cats))))
    numerator = p_expected + p_expected**2 - cross
    denominator = n * (1.0 - p_expected) ** 2

    if denominator <= 0 or numerator < 0:
        return float("nan")
    return float(np.sqrt(numerator / denominator))


# --------------------------------------------------------------------------
# Fleiss' kappa (three or more raters, nominal)
# --------------------------------------------------------------------------


def fleiss_kappa(ratings: Sequence[Sequence], categories: Sequence | None = None) -> float:
    """
    Fleiss' kappa: agreement among a fixed number of raters per item.

    `ratings` is item-major -- one inner sequence per item, containing that
    item's ratings. Every item must have the same number of ratings.
    """
    rows = [list(r) for r in ratings]
    if not rows:
        raise ValueError("Cannot compute Fleiss' kappa on zero items.")

    counts_per_item = {len(r) for r in rows}
    if len(counts_per_item) != 1:
        raise ValueError(
            "Fleiss' kappa requires the same number of raters for every item; "
            f"found varying counts {sorted(counts_per_item)}. "
            "Use krippendorff_alpha() for unbalanced designs."
        )

    n_raters = counts_per_item.pop()
    if n_raters < 2:
        raise ValueError("Need at least 2 ratings per item.")

    flat = [v for row in rows for v in row]
    cats = _category_list(flat, categories)
    index = {c: i for i, c in enumerate(cats)}

    table = np.zeros((len(rows), len(cats)), dtype=float)
    for i, row in enumerate(rows):
        for value in row:
            table[i, index[value]] += 1.0

    # Proportion of all assignments landing in each category.
    p_category = table.sum(axis=0) / (len(rows) * n_raters)
    # Per-item agreement: fraction of rater pairs that concur.
    p_item = (np.square(table).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))

    p_bar = float(p_item.mean())
    p_expected = float(np.square(p_category).sum())

    if np.isclose(p_expected, 1.0):
        return float("nan")
    return (p_bar - p_expected) / (1.0 - p_expected)


# --------------------------------------------------------------------------
# Krippendorff's alpha (any number of raters, handles missing data)
# --------------------------------------------------------------------------


def krippendorff_alpha(
    ratings: Sequence[Sequence],
    level: ScaleType = "ordinal",
) -> float:
    """
    Krippendorff's alpha.

    `ratings` is rater-major: one inner sequence per rater, aligned by item,
    with None marking a missing rating. Unlike kappa, alpha tolerates missing
    data and any number of raters, which makes it the right choice for
    expert-panel designs where not every reviewer scores every item.

    Supported levels: "nominal", "ordinal", "interval".
    """
    matrix = [list(r) for r in ratings]
    if not matrix:
        raise ValueError("Cannot compute alpha with no raters.")

    n_items = len(matrix[0])
    if any(len(r) != n_items for r in matrix):
        raise ValueError("Every rater must have one entry per item (use None for missing).")

    # Units with at least two ratings are the only ones that carry information.
    units: list[list] = []
    for item in range(n_items):
        observed = [r[item] for r in matrix if r[item] is not None]
        if len(observed) >= 2:
            units.append(observed)

    if not units:
        raise ValueError(
            "Alpha needs at least one item rated by two or more raters."
        )

    values = sorted({v for unit in units for v in unit})
    index = {v: i for i, v in enumerate(values)}
    n_values = len(values)

    if n_values == 1:
        # Perfect agreement with no variance to explain.
        return float("nan")

    # Marginal frequency of each value across all usable units.
    marginal = np.zeros(n_values, dtype=float)
    for unit in units:
        for v in unit:
            marginal[index[v]] += 1.0
    total = float(marginal.sum())

    delta_squared = _difference_matrix(values, marginal, level)

    # Observed disagreement.
    observed_disagreement = 0.0
    for unit in units:
        counts = np.zeros(n_values, dtype=float)
        for v in unit:
            counts[index[v]] += 1.0
        m_u = len(unit)
        pair_sum = float((np.outer(counts, counts) * delta_squared).sum())
        observed_disagreement += pair_sum / (m_u - 1)
    observed_disagreement /= total

    # Expected disagreement from the marginal distribution alone.
    expected_disagreement = float(
        (np.outer(marginal, marginal) * delta_squared).sum()
    ) / (total * (total - 1))

    if expected_disagreement == 0.0:
        return float("nan")
    return 1.0 - observed_disagreement / expected_disagreement


def _difference_matrix(
    values: list, marginal: np.ndarray, level: ScaleType
) -> np.ndarray:
    """Squared difference function for the requested measurement level."""
    n = len(values)
    delta = np.zeros((n, n), dtype=float)

    if level == "nominal":
        delta = 1.0 - np.eye(n)

    elif level == "interval":
        numeric = np.array([float(v) for v in values])
        delta = np.square(np.subtract.outer(numeric, numeric))

    elif level == "ordinal":
        # Krippendorff's ordinal metric: distance is measured in accumulated
        # marginal mass between the two ranks, so ranks that are rare count
        # for less than ranks that are common.
        for i in range(n):
            for j in range(n):
                lo, hi = (i, j) if i <= j else (j, i)
                accumulated = marginal[lo : hi + 1].sum()
                adjusted = accumulated - (marginal[i] + marginal[j]) / 2.0
                delta[i, j] = adjusted**2
    else:
        raise ValueError(f"Unknown measurement level: {level!r}")

    return delta


# --------------------------------------------------------------------------
# Bootstrap confidence interval
# --------------------------------------------------------------------------


def bootstrap_ci(
    rater_a: Sequence,
    rater_b: Sequence,
    categories: Sequence | None = None,
    weights: WeightScheme = "none",
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int | None = 20250817,
) -> tuple[float, float, int]:
    """
    Percentile bootstrap interval for a kappa statistic.

    Resamples items with replacement. Draws that produce a degenerate
    kappa (every item in one cell, so expected disagreement is zero) are
    skipped rather than counted as zero -- silently coercing them would
    bias the interval toward the middle. The count of usable resamples is
    returned so callers can see how much of the bootstrap survived; heavy
    attrition is itself a signal that the sample is too small.
    """
    a, b = _validate_pair(rater_a, rater_b)
    n = len(a)
    rng = np.random.default_rng(seed)

    estimates: list[float] = []
    for _ in range(n_resamples):
        draw = rng.integers(0, n, n)
        resampled_a = [a[i] for i in draw]
        resampled_b = [b[i] for i in draw]
        try:
            value = cohen_kappa(resampled_a, resampled_b, categories, weights)
        except ValueError:
            continue
        if not np.isnan(value):
            estimates.append(value)

    if len(estimates) < 100:
        return float("nan"), float("nan"), len(estimates)

    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(estimates, [tail, 100.0 - tail])
    return float(low), float(high), len(estimates)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------


def analyze_pair(
    rater_a: Sequence,
    rater_b: Sequence,
    scale_type: ScaleType = "nominal",
    categories: Sequence | None = None,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int | None = 20250817,
) -> AgreementResult:
    """
    Analyse agreement between two raters, choosing the statistic from the scale.

    Ordinal and interval scales get quadratic weighting; nominal scales get
    unweighted kappa. The choice is recorded in `notes` so it's visible in
    the report rather than buried in a default argument.
    """
    a, b = _validate_pair(rater_a, rater_b)
    notes: list[str] = []

    if scale_type in ("ordinal", "interval"):
        weights: WeightScheme = "quadratic"
        statistic = "Quadratic-weighted Cohen's kappa"
        notes.append(
            f"Scale declared {scale_type}; using quadratic weights so that "
            "near-miss disagreements count less than distant ones."
        )
    else:
        weights = "none"
        statistic = "Cohen's kappa (unweighted)"
        notes.append(
            "Scale declared nominal; all disagreements weighted equally."
        )

    value = cohen_kappa(a, b, categories, weights)
    observed, cats = confusion_matrix(a, b, categories)

    if len(cats) < 2:
        notes.append(
            "Every rating fell in a single category. Agreement is trivially total, "
            "but with no variance for chance to explain, kappa is undefined. This "
            "usually means a judge is producing degenerate output."
        )
        return AgreementResult(
            statistic=statistic,
            value=float("nan"),
            n_items=len(a),
            n_raters=2,
            scale_type=scale_type,
            weights=weights,
            notes=notes,
        )

    weight = weight_matrix(len(cats), weights)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))

    result = AgreementResult(
        statistic=statistic,
        value=value,
        n_items=len(a),
        n_raters=2,
        scale_type=scale_type,
        weights=weights,
        observed_agreement=1.0 - float((weight * observed).sum()),
        expected_agreement=1.0 - float((weight * expected).sum()),
        notes=notes,
    )

    # Significance test is defined for the unweighted statistic; report it
    # alongside, clearly labelled, rather than misapplying it to the weighted one.
    unweighted = cohen_kappa(a, b, categories, "none")
    se_null = cohen_kappa_standard_error_null(a, b, categories)
    if not np.isnan(se_null) and se_null > 0 and not np.isnan(unweighted):
        z = unweighted / se_null
        result.standard_error_null = se_null
        result.z_score = z
        result.p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        if weights != "none":
            result.notes.append(
                f"p-value shown is for the unweighted kappa ({unweighted:.4f}), "
                "since the standard significance test is defined for that statistic."
            )

    low, high, usable = bootstrap_ci(
        a, b, categories, weights, n_resamples, confidence, seed
    )
    if not np.isnan(low):
        result.ci_low, result.ci_high = low, high
        result.ci_method = f"percentile bootstrap ({usable:,} usable resamples)"
        result.ci_level = confidence
        if usable < n_resamples * 0.9:
            result.notes.append(
                f"{n_resamples - usable:,} of {n_resamples:,} resamples were degenerate "
                "and excluded -- a sign the item count is very small."
            )
    else:
        result.notes.append(
            "Bootstrap interval unavailable: too few non-degenerate resamples."
        )

    return result
