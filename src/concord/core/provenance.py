"""
Provenance and instrument identity.

Two invariants in this library cannot be left to discipline, because
violating either produces a number that looks correct and is not. Both are
enforced here by construction rather than by convention.

**The circularity barrier.** Reliability statistics measure whether
independent judges agree. The moment a score has been reconciled by a third
model -- adjudicated, imputed, averaged -- it is no longer independent, and
computing agreement on it manufactures the very thing it claims to measure.
A pipeline that adjudicates disagreements and then reports improved kappa
has not improved anything; it has laundered a reconciliation into a
measurement. So every ScoreSet carries its provenance, and the reliability
entry points refuse anything that is not RAW.

**Instrument identity.** If a rubric's anchors are rewritten, scores
produced before and after came from different instruments. Comparing them
is legitimate and is in fact the point of refinement -- did sharpening the
anchors improve agreement? Pooling them is not: it averages measurements
taken with two different rulers. Every rubric therefore carries a
fingerprint over its anchor text, every ScoreSet records which fingerprint
produced it, and pooling across fingerprints raises.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum

from ..judges.rubric import Rubric


class Provenance(str, Enum):
    """Where a set of scores came from, and therefore what it may be used for."""

    RAW = "raw"
    """Straight from independent judges. The only provenance valid for
    reliability statistics."""

    ADJUDICATED = "adjudicated"
    """Disagreements reconciled by a third model. Valid as a deliverable;
    never valid as a measurement of agreement."""

    IMPUTED = "imputed"
    """Missing scores filled in. Valid for downstream reporting with the
    imputation declared; never valid for reliability."""


class CircularityError(RuntimeError):
    """Raised when non-independent scores are passed to a reliability metric."""


class InstrumentMismatchError(RuntimeError):
    """Raised when scores from different rubric versions would be pooled."""


def fingerprint_rubric(rubric: Rubric) -> str:
    """
    Stable identifier for a rubric's *scoring behaviour*.

    Covers the criterion and every anchor, because those are what a judge
    actually reads. The rubric's display name is excluded: renaming a rubric
    does not change how it scores, and treating a rename as a new instrument
    would block legitimate pooling.
    """
    parts = [rubric.criterion.strip()]
    for level in rubric.levels:
        parts.append(f"{level.score}:{level.anchor.strip()}")
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


@dataclass(frozen=True)
class RubricVersion:
    """A rubric at a point in its revision history."""

    rubric: Rubric
    version: int = 1
    parent: str | None = None
    change_note: str | None = None
    fingerprint: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not self.fingerprint:
            object.__setattr__(self, "fingerprint", fingerprint_rubric(self.rubric))

    def revise(self, revised: Rubric, change_note: str) -> "RubricVersion":
        """Produce the next version, linked to this one."""
        return RubricVersion(
            rubric=revised,
            version=self.version + 1,
            parent=self.fingerprint,
            change_note=change_note,
        )

    @property
    def label(self) -> str:
        return f"v{self.version} ({self.fingerprint})"


@dataclass(frozen=True)
class ScoreSet:
    """
    Scores from one panel run, tagged with everything needed to use them safely.

    `scores` is judge-major: {judge_label: {item_name: score or None}}.
    """

    scores: dict[str, dict[str, int | None]]
    item_names: list[str]
    rubric_fingerprint: str
    provenance: Provenance = Provenance.RAW
    derived_from: str | None = None

    @property
    def judge_labels(self) -> list[str]:
        return list(self.scores)

    def column(self, judge: str) -> list[int | None]:
        """One judge's scores in item order."""
        if judge not in self.scores:
            available = ", ".join(self.judge_labels)
            raise KeyError(f"Unknown judge {judge!r}. Available: {available}")
        return [self.scores[judge].get(name) for name in self.item_names]

    def complete_pairs(self, judge_a: str, judge_b: str) -> tuple[list[int], list[int], list[str]]:
        """Items both judges scored, with the retained names."""
        first, second = self.column(judge_a), self.column(judge_b)
        kept_a: list[int] = []
        kept_b: list[int] = []
        kept: list[str] = []
        for name, left, right in zip(self.item_names, first, second):
            if left is not None and right is not None:
                kept_a.append(left)
                kept_b.append(right)
                kept.append(name)
        return kept_a, kept_b, kept

    def require_raw(self, operation: str) -> None:
        """
        Guard for anything that measures judge independence.

        Called by the reliability entry points. The error names the operation
        so the failure is actionable rather than merely prohibitive.
        """
        if self.provenance is not Provenance.RAW:
            raise CircularityError(
                f"{operation} requires RAW scores, but these are "
                f"{self.provenance.value.upper()}"
                + (f" (derived from {self.derived_from})" if self.derived_from else "")
                + ". Reconciled scores are no longer independent, so agreement "
                "computed on them measures the reconciliation rather than the judges. "
                "Use the raw ScoreSet for reliability, and the reconciled one only "
                "as a deliverable."
            )

    def with_provenance(
        self,
        scores: dict[str, dict[str, int | None]],
        provenance: Provenance,
        derived_from: str,
    ) -> "ScoreSet":
        """Create a derived score set, preserving instrument identity."""
        return ScoreSet(
            scores=scores,
            item_names=list(self.item_names),
            rubric_fingerprint=self.rubric_fingerprint,
            provenance=provenance,
            derived_from=derived_from,
        )


def require_same_instrument(*score_sets: ScoreSet) -> str:
    """
    Assert that every score set came from the same rubric version.

    Returns the shared fingerprint. Raises if they differ, because pooling
    scores taken with different anchors averages two different rulers.
    Comparing such sets side by side is fine and is what refinement is for --
    that path deliberately does not call this.
    """
    if not score_sets:
        raise ValueError("Need at least one ScoreSet.")

    fingerprints = {each.rubric_fingerprint for each in score_sets}
    if len(fingerprints) > 1:
        raise InstrumentMismatchError(
            f"Score sets come from different rubric versions {sorted(fingerprints)} "
            "and cannot be pooled. Anchors define the instrument, so scores taken "
            "before and after a revision are not interchangeable. Compare them "
            "side by side instead."
        )
    return fingerprints.pop()
