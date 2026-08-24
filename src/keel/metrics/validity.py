"""
Validity: whether the instrument measures what it claims to.

Agreement statistics answer a reliability question -- do independent judges
produce the same scores? They are silent on validity, and a 2025 line of
work makes the distinction explicit: judges can be highly consistent and
still not be measuring the intended construct. Two judges who both misread
the same anchor agree perfectly.

Two validity failures are checkable without human labels, and neither is
visible to kappa.

**Anchor discrimination.** A rubric defines levels; a rubric that only ever
produces scores in the middle of its range is not using the scale it
declares. If a 0-4 rubric never yields a 0 or a 4 and puts most items on 2,
it is a 3-point instrument wearing a 5-point label -- and the unused levels
are dead weight that inflate the apparent granularity of the result. Kappa
is computed on the observed marginals, so it simply does not notice.

**Position invariance.** Judges are known to be sensitive to the order in
which options are presented, an effect that varies by model and task and is
not attributable to chance. For a rubric, the analogous probe is to present
the anchors in reverse order: a judge measuring the construct should return
the same score, while a judge partly responding to layout will not.

Both are reported as diagnostics, not as pass/fail verdicts on the judge.
Low discrimination might mean a bad rubric or a genuinely homogeneous item
set, and distinguishing those requires knowing the domain.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class DiscriminationResult:
    """How much of a declared scale a rubric actually uses."""

    declared_levels: list[int]
    used_levels: list[int]
    unused_levels: list[int]
    counts: dict[int, int]
    n_ratings: int
    coverage: float
    normalised_entropy: float
    modal_share: float
    notes: list[str] = field(default_factory=list)

    @property
    def effective_levels(self) -> float:
        """
        Perplexity of the score distribution: how many levels the rubric
        behaves as though it has, regardless of how many it declares.
        """
        if self.n_ratings == 0:
            return 0.0
        entropy = 0.0
        for count in self.counts.values():
            if count:
                p = count / self.n_ratings
                entropy -= p * math.log(p)
        return math.exp(entropy)

    @property
    def is_discriminating(self) -> bool:
        """
        Whether the rubric separates items across its range.

        Requires that most declared levels see use and that no single level
        dominates. The 0.60 modal-share cut is a judgement call: above it,
        the majority of items are receiving the same score and the rubric is
        doing little separating work.
        """
        return self.coverage >= 0.6 and self.modal_share <= 0.6

    def summary(self) -> str:
        declared = f"{min(self.declared_levels)}-{max(self.declared_levels)}"
        lines = [
            f"Declared scale: {declared} ({len(self.declared_levels)} levels)",
            f"Levels used: {sorted(self.used_levels)}"
            + (f"   never used: {sorted(self.unused_levels)}" if self.unused_levels else ""),
            f"Coverage: {self.coverage:.0%}   modal share: {self.modal_share:.0%}",
            f"Effective levels: {self.effective_levels:.2f} of {len(self.declared_levels)} declared",
        ]
        return "\n".join(lines)


def analyze_discrimination(
    ratings: Sequence[int], declared_levels: Sequence[int]
) -> DiscriminationResult:
    """
    Assess how much of its declared scale a rubric actually exercises.

    `ratings` should pool every score from every judge, since the question is
    about the instrument rather than about any one judge.
    """
    declared = sorted(set(int(level) for level in declared_levels))
    if len(declared) < 2:
        raise ValueError("A rubric needs at least two declared levels.")

    values = [int(value) for value in ratings]
    if not values:
        raise ValueError("Cannot assess discrimination with no ratings.")

    unknown = sorted(set(values) - set(declared))
    if unknown:
        raise ValueError(
            f"Ratings {unknown} are outside the declared levels {declared}."
        )

    counts = Counter(values)
    used = sorted(counts)
    unused = [level for level in declared if level not in counts]

    total = len(values)
    coverage = len(used) / len(declared)
    modal_share = max(counts.values()) / total

    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log(p)
    max_entropy = math.log(len(declared))
    normalised_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    result = DiscriminationResult(
        declared_levels=declared,
        used_levels=used,
        unused_levels=unused,
        counts=dict(counts),
        n_ratings=total,
        coverage=coverage,
        normalised_entropy=normalised_entropy,
        modal_share=modal_share,
    )

    if unused:
        extremes = [
            level for level in unused if level in (declared[0], declared[-1])
        ]
        if extremes:
            result.notes.append(
                f"Level(s) {extremes} at the ends of the scale were never assigned. "
                "Anchors that no item reaches contribute no discrimination and make "
                "the scale appear finer-grained than it behaves."
            )
        else:
            result.notes.append(
                f"Level(s) {unused} were never assigned, leaving gaps mid-scale."
            )

    if modal_share > 0.6:
        modal_level = max(counts, key=lambda level: counts[level])
        result.notes.append(
            f"{modal_share:.0%} of ratings fell on level {modal_level}. When one "
            "anchor absorbs most items, the rubric is separating little, and an "
            "agreement statistic computed on it largely reflects that shared default."
        )

    if not result.is_discriminating:
        result.notes.append(
            f"The scale behaves as though it has {result.effective_levels:.1f} levels "
            f"rather than the {len(declared)} declared. Sharpening the anchor wording "
            "so the unused levels become reachable would give agreement statistics "
            "more to work with."
        )

    return result


@dataclass
class PositionInvarianceResult:
    """Whether scores survive presenting the rubric anchors in reverse order."""

    n_items: int
    n_stable: int
    n_shifted: int
    mean_shift: float
    max_shift: int
    directional: bool
    notes: list[str] = field(default_factory=list)

    @property
    def stability_rate(self) -> float:
        return self.n_stable / self.n_items if self.n_items else 0.0

    @property
    def is_invariant(self) -> bool:
        """
        Whether the judge is measuring the construct rather than the layout.

        The 0.80 cut mirrors the conventional bar for acceptable consistency:
        below it, one item in five changes score for no reason connected to
        the evidence.
        """
        return self.stability_rate >= 0.8

    def summary(self) -> str:
        lines = [
            f"Anchors reversed on {self.n_items} items",
            f"Score unchanged: {self.n_stable} ({self.stability_rate:.0%})",
            f"Score shifted: {self.n_shifted}   mean shift {self.mean_shift:+.3f}   "
            f"max {self.max_shift}",
        ]
        if self.directional:
            lines.append("Shifts are one-directional, suggesting an ordering effect.")
        return "\n".join(lines)


def analyze_position_invariance(
    forward_scores: Sequence[int | None],
    reversed_scores: Sequence[int | None],
) -> PositionInvarianceResult:
    """
    Compare scores given with anchors in declared order against reversed order.

    Only items scored successfully both ways are counted; a judge that failed
    one presentation tells us about parsing, not about position sensitivity.
    """
    if len(forward_scores) != len(reversed_scores):
        raise ValueError(
            f"Need matched scores: got {len(forward_scores)} forward and "
            f"{len(reversed_scores)} reversed."
        )

    pairs = [
        (int(a), int(b))
        for a, b in zip(forward_scores, reversed_scores)
        if a is not None and b is not None
    ]
    if not pairs:
        raise ValueError(
            "No items were scored successfully in both orders; cannot assess "
            "position invariance."
        )

    shifts = [b - a for a, b in pairs]
    stable = sum(1 for shift in shifts if shift == 0)
    shifted = len(shifts) - stable
    nonzero = [shift for shift in shifts if shift != 0]

    result = PositionInvarianceResult(
        n_items=len(pairs),
        n_stable=stable,
        n_shifted=shifted,
        mean_shift=sum(shifts) / len(shifts),
        max_shift=max((abs(shift) for shift in shifts), default=0),
        directional=bool(nonzero) and (all(s > 0 for s in nonzero) or all(s < 0 for s in nonzero)),
    )

    if not result.is_invariant:
        result.notes.append(
            f"Only {result.stability_rate:.0%} of items kept their score when the "
            "anchors were reversed. Part of what this judge is responding to is the "
            "presentation rather than the evidence, which caps how much any agreement "
            "statistic can be trusted."
        )

    if result.directional and len(nonzero) >= 3:
        direction = "higher" if result.mean_shift > 0 else "lower"
        result.notes.append(
            f"Every shift moved {direction}, which is the signature of an ordering "
            "effect rather than noise. Consider randomising anchor order across items."
        )

    return result
