"""
Self-preference: does a judge favour outputs from its own model family?

When the same model appears on both sides of an evaluation -- scoring
candidates while also being one of the candidates, or judging a framework
that its own family helped build -- any advantage it shows is confounded.
You cannot tell a genuinely better output from a judge that recognises and
rewards its own style.

This is easy to introduce accidentally. An evaluation harness that uses
whatever model is best available as its judge, and separately benchmarks
that same model, has the problem without anyone deciding to create it.

The probe here is deliberately simple: partition the items a judge scored
into those produced by its own family and those produced by others, then
test whether the score distributions differ. Two comparisons are offered:

  Unpaired  -- different items in each group. Compares distributions with
               Mann-Whitney U. Weaker, because item difficulty is not
               controlled: an apparent preference may just mean the judge's
               family was given easier items.

  Paired    -- the same items scored across families. Compares within-item
               differences with Wilcoxon signed-rank. Much stronger,
               because each item acts as its own control. Prefer this
               design whenever you can construct it.

The effect size reported is the rank-biserial correlation, which is
interpretable on any ordinal scale and does not assume normality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass
class SelfPreferenceResult:
    """Whether a judge scores its own family differently from others."""

    judge: str
    judge_family: str
    design: str
    n_own_family: int
    n_other_family: int
    mean_own_family: float
    mean_other_family: float
    mean_difference: float
    test_name: str
    statistic: float | None
    p_value: float | None
    effect_size: float | None
    effect_size_name: str
    notes: list[str] = field(default_factory=list)

    @property
    def is_self_preference_detected(self) -> bool:
        """
        Whether a statistically supported self-preference effect was found.

        Requires the judge to score its own family *higher* -- a judge that
        is harsher on its own family is a different phenomenon and is not
        flagged here, though it is reported in the notes.
        """
        return (
            self.p_value is not None
            and self.p_value < 0.05
            and self.mean_difference > 0
        )

    def summary(self) -> str:
        lines = [
            f"Judge: {self.judge} (family: {self.judge_family})  [{self.design} design]",
            f"Own family:   n = {self.n_own_family}, mean = {self.mean_own_family:.4f}",
            f"Other family: n = {self.n_other_family}, mean = {self.mean_other_family:.4f}",
            f"Difference (own - other): {self.mean_difference:+.4f}",
        ]
        if self.p_value is not None:
            lines.append(f"{self.test_name}: p = {self.p_value:.4f}")
        if self.effect_size is not None:
            lines.append(f"{self.effect_size_name} = {self.effect_size:+.4f}")
        verdict = (
            "SELF-PREFERENCE DETECTED"
            if self.is_self_preference_detected
            else "no significant self-preference"
        )
        lines.append(f"Verdict: {verdict}")
        return "\n".join(lines)


def _rank_biserial_unpaired(own: np.ndarray, other: np.ndarray, u_statistic: float) -> float:
    """Rank-biserial correlation derived from the Mann-Whitney U statistic."""
    denominator = own.size * other.size
    if denominator == 0:
        return float("nan")
    return float(2.0 * u_statistic / denominator - 1.0)


def _rank_biserial_paired(differences: np.ndarray) -> float:
    """
    Matched-pairs rank-biserial correlation.

    Ranks the absolute non-zero differences and reports the signed
    proportion of rank mass favouring the positive direction.
    """
    nonzero = differences[differences != 0]
    if nonzero.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    total = ranks.sum()
    if total == 0:
        return 0.0
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    return float((positive - negative) / total)


def probe_unpaired(
    own_family_scores: Sequence[float],
    other_family_scores: Sequence[float],
    judge: str = "judge",
    judge_family: str = "unknown",
) -> SelfPreferenceResult:
    """
    Compare scores a judge gave its own family against scores given to others.

    Use when the two groups contain different items. Weaker than the paired
    design because item difficulty is uncontrolled.
    """
    own = np.asarray(list(own_family_scores), dtype=float)
    other = np.asarray(list(other_family_scores), dtype=float)

    if own.size == 0 or other.size == 0:
        raise ValueError(
            "Both groups need at least one score; cannot compare an empty group."
        )

    result = SelfPreferenceResult(
        judge=judge,
        judge_family=judge_family,
        design="unpaired",
        n_own_family=int(own.size),
        n_other_family=int(other.size),
        mean_own_family=float(own.mean()),
        mean_other_family=float(other.mean()),
        mean_difference=float(own.mean() - other.mean()),
        test_name="Mann-Whitney U (two-sided)",
        statistic=None,
        p_value=None,
        effect_size=None,
        effect_size_name="Rank-biserial correlation",
    )

    if own.size < 3 or other.size < 3:
        result.notes.append(
            f"Groups are small (n = {own.size} and {other.size}). The test is "
            "reported but has little power; treat the result as indicative only."
        )

    if np.unique(np.concatenate([own, other])).size == 1:
        result.notes.append(
            "Every score is identical across both groups; no difference to test."
        )
        result.p_value = 1.0
        result.effect_size = 0.0
        return result

    test = stats.mannwhitneyu(own, other, alternative="two-sided")
    result.statistic = float(test.statistic)
    result.p_value = float(test.pvalue)
    result.effect_size = _rank_biserial_unpaired(own, other, test.statistic)

    result.notes.append(
        "Unpaired design: item difficulty is not controlled, so a difference "
        "here may reflect which items each family was given rather than judge bias. "
        "A paired design over shared items would be more conclusive."
    )
    _add_direction_note(result)
    return result


def probe_paired(
    own_family_scores: Sequence[float],
    other_family_scores: Sequence[float],
    judge: str = "judge",
    judge_family: str = "unknown",
) -> SelfPreferenceResult:
    """
    Compare per-item scores where the same items were scored for both families.

    This is the design to prefer: each item serves as its own control, so
    differences in item difficulty cancel out.
    """
    own = np.asarray(list(own_family_scores), dtype=float)
    other = np.asarray(list(other_family_scores), dtype=float)

    if own.size != other.size:
        raise ValueError(
            f"Paired design needs matched items: got {own.size} and {other.size} scores. "
            "Use probe_unpaired() if the items are not matched."
        )
    if own.size == 0:
        raise ValueError("Cannot probe self-preference on zero items.")

    differences = own - other

    result = SelfPreferenceResult(
        judge=judge,
        judge_family=judge_family,
        design="paired",
        n_own_family=int(own.size),
        n_other_family=int(other.size),
        mean_own_family=float(own.mean()),
        mean_other_family=float(other.mean()),
        mean_difference=float(differences.mean()),
        test_name="Wilcoxon signed-rank (two-sided)",
        statistic=None,
        p_value=None,
        effect_size=_rank_biserial_paired(differences),
        effect_size_name="Matched-pairs rank-biserial correlation",
    )

    nonzero = int(np.count_nonzero(differences))
    if nonzero == 0:
        result.notes.append(
            "The judge scored every item identically for both families; "
            "no self-preference is present."
        )
        result.p_value = 1.0
        result.effect_size = 0.0
        return result

    if nonzero < 6:
        # Below roughly six non-zero pairs the signed-rank test cannot reach
        # conventional significance regardless of how one-sided the data are.
        result.test_name = "Sign test (exact)"
        higher = int(np.count_nonzero(differences > 0))
        result.p_value = float(stats.binomtest(higher, nonzero, 0.5).pvalue)
        result.notes.append(
            f"Only {nonzero} item(s) differ between families. Wilcoxon signed-rank is "
            "unreliable at this size, so an exact sign test is reported instead. Note "
            "that with fewer than six differing pairs, no result can reach p < 0.05 "
            "even if every difference points the same way."
        )
    else:
        test = stats.wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
        result.statistic = float(test.statistic)
        result.p_value = float(test.pvalue)

    _add_direction_note(result)
    return result


def _add_direction_note(result: SelfPreferenceResult) -> None:
    """Explain what the observed direction implies for downstream results."""
    if result.p_value is None:
        return

    if result.is_self_preference_detected:
        result.notes.append(
            f"{result.judge} scored its own family {result.mean_difference:+.3f} higher "
            f"(p = {result.p_value:.4f}). Any comparison in which {result.judge_family} "
            "appears as both judge and candidate is confounded and should be "
            "re-run with an independent judge."
        )
    elif result.p_value < 0.05 and result.mean_difference < 0:
        result.notes.append(
            f"{result.judge} scored its own family {result.mean_difference:.3f} LOWER "
            f"(p = {result.p_value:.4f}). This is not self-preference, but it is still a "
            "family-linked effect and the judge is not neutral with respect to origin."
        )
    else:
        result.notes.append(
            "No family-linked effect reached significance. This is not positive "
            "evidence of neutrality -- with few items, a real effect could easily "
            "go undetected."
        )
