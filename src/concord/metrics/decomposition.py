"""
Separating systematic offset from random inconsistency.

Two judges can disagree in two structurally different ways, and a single
agreement coefficient collapses them into one number:

  Systematic offset (calibration difference)
      One judge is consistently more generous than the other. They rank
      items the same way; they just place the scale differently. This is
      correctable -- recalibrate one judge, or model the offset -- and the
      judges' *relative* orderings remain trustworthy.

  Random inconsistency (noise)
      The judges disagree unpredictably, sometimes one way, sometimes the
      other. This is not correctable by recalibration and it undermines the
      ordering itself.

Kappa penalises both equally, so a pair of well-correlated but
differently-calibrated judges can score as poorly as a pair of genuinely
noisy ones. Distinguishing them changes what you'd do next.

The approach here follows Bland & Altman: work with the per-item
differences, summarising their centre (offset) and spread (noise). Because
rubric data is ordinal and usually small-n, the significance tests are the
distribution-free sign test and Wilcoxon signed-rank rather than a t-test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass
class DecompositionResult:
    """Disagreement split into a directional component and a noise component."""

    n_items: int
    n_concordant: int
    n_discordant: int
    mean_difference: float
    sd_difference: float
    loa_low: float
    loa_high: float
    n_higher_b: int
    n_higher_a: int
    sign_test_p: float | None
    wilcoxon_p: float | None
    spearman_rho: float | None
    spearman_p: float | None
    systematic_share: float | None
    label_a: str = "rater_a"
    label_b: str = "rater_b"
    notes: list[str] = field(default_factory=list)

    @property
    def direction(self) -> str:
        if self.n_discordant == 0:
            return "none (perfect agreement)"
        if self.n_higher_b > self.n_higher_a:
            return f"{self.label_b} scores higher"
        if self.n_higher_a > self.n_higher_b:
            return f"{self.label_a} scores higher"
        return "balanced (no net direction)"

    @property
    def is_offset_established(self) -> bool:
        """
        Whether a directional offset is statistically supported.

        Deliberately strict. With only a handful of discordant pairs, an
        apparently one-sided pattern is entirely consistent with chance --
        three discordant pairs all pointing the same way gives p = 0.25 by
        the sign test, nowhere near significance. Reporting such a pattern
        as an established finding would be exactly the kind of overreach
        this library exists to prevent.
        """
        return self.sign_test_p is not None and self.sign_test_p < 0.05

    def summary(self) -> str:
        lines = [
            f"Items: {self.n_items}  concordant: {self.n_concordant}  "
            f"discordant: {self.n_discordant}",
            f"Mean difference ({self.label_b} - {self.label_a}): {self.mean_difference:+.4f}",
            f"SD of differences: {self.sd_difference:.4f}",
            f"95% limits of agreement: [{self.loa_low:+.3f}, {self.loa_high:+.3f}]",
            f"Direction: {self.direction}",
        ]
        if self.sign_test_p is not None:
            established = "established" if self.is_offset_established else "NOT established"
            lines.append(
                f"Sign test p = {self.sign_test_p:.4f} -> directional offset {established}"
            )
        if self.spearman_rho is not None and not np.isnan(self.spearman_rho):
            lines.append(
                f"Spearman rho = {self.spearman_rho:.4f}"
                + (f" (p = {self.spearman_p:.4f})" if self.spearman_p is not None else "")
            )
        if self.systematic_share is not None:
            lines.append(
                f"Share of disagreement attributable to systematic offset: "
                f"{self.systematic_share:.1%}"
            )
        return "\n".join(lines)


def decompose(
    rater_a: Sequence[float],
    rater_b: Sequence[float],
    label_a: str = "rater_a",
    label_b: str = "rater_b",
) -> DecompositionResult:
    """
    Split disagreement between two raters into offset and noise components.

    Ratings must be numeric and ordered -- this analysis is meaningless on a
    nominal scale, where "higher" has no interpretation.
    """
    a = np.asarray(list(rater_a), dtype=float)
    b = np.asarray(list(rater_b), dtype=float)

    if a.shape != b.shape:
        raise ValueError(
            f"Raters must score the same items: got {a.size} and {b.size} ratings."
        )
    if a.size == 0:
        raise ValueError("Cannot decompose disagreement on zero items.")
    if np.isnan(a).any() or np.isnan(b).any():
        raise ValueError("Missing ratings are not supported here; supply complete pairs.")

    differences = b - a
    n_items = int(a.size)
    n_discordant = int(np.count_nonzero(differences))
    n_concordant = n_items - n_discordant

    mean_difference = float(differences.mean())
    # ddof=1 for a sample SD; undefined for a single item.
    sd_difference = float(differences.std(ddof=1)) if n_items > 1 else 0.0

    result = DecompositionResult(
        n_items=n_items,
        n_concordant=n_concordant,
        n_discordant=n_discordant,
        mean_difference=mean_difference,
        sd_difference=sd_difference,
        loa_low=mean_difference - 1.96 * sd_difference,
        loa_high=mean_difference + 1.96 * sd_difference,
        n_higher_b=int(np.count_nonzero(differences > 0)),
        n_higher_a=int(np.count_nonzero(differences < 0)),
        sign_test_p=None,
        wilcoxon_p=None,
        spearman_rho=None,
        spearman_p=None,
        systematic_share=None,
        label_a=label_a,
        label_b=label_b,
    )

    # Sign test on discordant pairs only -- ties carry no directional information.
    if n_discordant > 0:
        result.sign_test_p = float(
            stats.binomtest(result.n_higher_b, n_discordant, 0.5).pvalue
        )
    else:
        result.notes.append("Perfect agreement: no discordant pairs to analyse.")

    # Wilcoxon needs a few non-zero differences to be meaningful.
    if n_discordant >= 5:
        try:
            result.wilcoxon_p = float(
                stats.wilcoxon(differences, zero_method="wilcox").pvalue
            )
        except ValueError:
            result.notes.append("Wilcoxon signed-rank test not computable on these data.")
    elif n_discordant > 0:
        result.notes.append(
            f"Only {n_discordant} discordant pair(s); Wilcoxon signed-rank skipped "
            "as it is unreliable at this size."
        )

    # Rank correlation tells us whether the judges order items the same way,
    # independent of how they calibrate the scale.
    if n_items >= 3 and a.std() > 0 and b.std() > 0:
        rho, p_value = stats.spearmanr(a, b)
        result.spearman_rho = float(rho)
        result.spearman_p = float(p_value)
    elif a.std() == 0 or b.std() == 0:
        result.notes.append(
            "At least one rater used a single value throughout; rank correlation undefined."
        )

    # Share of total squared disagreement explained by a constant offset.
    total_squared = float(np.square(differences).sum())
    if total_squared > 0:
        systematic_squared = n_items * mean_difference**2
        result.systematic_share = float(min(1.0, systematic_squared / total_squared))

    _add_interpretation_notes(result)
    return result


def _add_interpretation_notes(result: DecompositionResult) -> None:
    """Attach plain-language guidance about what the decomposition implies."""
    if result.n_discordant == 0:
        return

    if result.is_offset_established:
        result.notes.append(
            f"Directional offset is statistically supported (sign test "
            f"p = {result.sign_test_p:.4f}). {result.direction.capitalize()} "
            "consistently, so the judges likely differ in calibration rather than "
            "in ranking. Recalibration may recover agreement."
        )
    else:
        one_sided = result.n_higher_a == 0 or result.n_higher_b == 0
        if one_sided and result.n_discordant > 0:
            result.notes.append(
                f"All {result.n_discordant} disagreement(s) point the same way "
                f"({result.direction}), which is suggestive of a calibration offset. "
                f"However the sign test gives p = {result.sign_test_p:.4f}, so this is "
                "NOT statistically established -- with this few discordant pairs, a "
                "one-sided pattern is entirely consistent with chance. Reported as an "
                "observation, not a finding."
            )

    if (
        result.spearman_rho is not None
        and not np.isnan(result.spearman_rho)
        and result.spearman_rho > 0.7
        and result.n_discordant > 0
    ):
        result.notes.append(
            f"Rank correlation is high (rho = {result.spearman_rho:.3f}) despite the "
            "disagreements, indicating the judges largely order items alike and differ "
            "mainly on where they place the scale."
        )
