"""
The rubric critic: fixing the instrument rather than the measurement.

When two judges disagree, there are two possible causes and they call for
opposite responses:

    They read the *evidence* differently.
        The rubric is fine; the item is genuinely contestable. Adding more
        items or more repeats will not change this, and neither will
        rewording anchors.

    They read the *anchors* differently.
        The rubric is underspecified at some boundary. This is cheap to fix
        and fixing it improves every future run of the instrument.

Only the second is actionable, and telling them apart requires reading the
justifications -- which is why this is an agent and not a statistic. The
signal is concentrated: if disagreements cluster on one boundary (repeatedly
2-vs-3, say) while both justifications describe the same underlying
evidence, the anchors dividing 2 from 3 are not doing their job.

The critic proposes revised wording for that boundary. The controller then
re-runs and compares agreement across the two rubric versions.

Two constraints matter for the proposal to be legitimate.

**The scale must not change.** A critic that adds or removes levels has
built a different instrument, and the before/after comparison becomes
meaningless. Proposals that alter the level set are rejected.

**Comparison is not pooling.** Scores from the old and new anchors are
tagged with different rubric fingerprints. Comparing their agreement is
exactly the point; combining them into one dataset would average
measurements taken with two different rulers.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from ..core.provenance import RubricVersion
from ..judges.client import ModelClient
from ..judges.rubric import Rubric, RubricLevel, _strip_code_fences

CRITIC_SYSTEM_PROMPT = (
    "You diagnose scoring rubrics. Two evaluators applied the rubric below to "
    "the same items and disagreed on some of them.\n\n"
    "Decide whether the disagreements are caused by AMBIGUOUS ANCHOR WORDING -- "
    "where the boundary between two adjacent levels is not clearly drawn -- or "
    "by GENUINE DIFFERENCES IN READING THE EVIDENCE, which no rewording can fix.\n\n"
    "If the anchors are at fault, propose sharper wording for the levels "
    "involved. You must keep exactly the same set of score levels: do not add "
    "levels, remove levels, or renumber them. Only the descriptive text changes.\n\n"
    "Make the boundary testable. Prefer wording that names what must be present "
    "at a level and absent at the level below.\n\n"
    "Reply with a single JSON object and nothing else:\n"
    '{"diagnosis": "anchors" | "evidence", "reason": "<one sentence>", '
    '"revisions": [{"score": <int>, "anchor": "<revised text>"}]}\n'
    'Use an empty revisions list when the diagnosis is "evidence".'
)


@dataclass
class BoundaryEvidence:
    """Where disagreements concentrate on the scale."""

    boundary_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    n_disagreements: int = 0

    @property
    def dominant_boundary(self) -> tuple[int, int] | None:
        """The adjacent-level pair carrying most of the disagreement, if any."""
        adjacent = {
            pair: count
            for pair, count in self.boundary_counts.items()
            if abs(pair[0] - pair[1]) == 1
        }
        if not adjacent:
            return None
        pair, count = max(adjacent.items(), key=lambda entry: entry[1])
        return pair if count >= 2 else None

    def describe(self) -> str:
        if not self.boundary_counts:
            return "No disagreements to analyse."
        parts = [
            f"{low}-vs-{high}: {count}"
            for (low, high), count in sorted(
                self.boundary_counts.items(), key=lambda e: -e[1]
            )
        ]
        return f"{self.n_disagreements} disagreement(s) -- " + ", ".join(parts)


@dataclass
class RubricCritique:
    """The critic's diagnosis and, if warranted, a revised rubric."""

    diagnosis: str | None  # "anchors" | "evidence"
    reason: str | None
    revised: RubricVersion | None
    boundary: BoundaryEvidence
    ok: bool
    rejected_reason: str | None = None
    raw_reply: str = ""
    error: str | None = None

    @property
    def proposes_change(self) -> bool:
        return self.ok and self.diagnosis == "anchors" and self.revised is not None

    def render(self) -> str:
        lines = [self.boundary.describe()]
        if not self.ok:
            lines.append(f"Critique unavailable: {self.error}")
            return "\n".join(lines)
        lines.append(f"Diagnosis: {self.diagnosis} -- {self.reason}")
        if self.rejected_reason:
            lines.append(f"Proposal rejected: {self.rejected_reason}")
        elif self.proposes_change:
            lines.append(f"Revised rubric: {self.revised.label}")
            for level in self.revised.rubric.levels:
                lines.append(f"    {level.score} = {level.anchor}")
        else:
            lines.append("No rewording proposed; disagreement attributed to the evidence.")
        return "\n".join(lines)


class RubricCritic:
    """Diagnoses disagreement and proposes sharper anchors when warranted."""

    def __init__(self, client: ModelClient, label: str | None = None):
        self.client = client
        self.label = label or f"critic({client.name})"

    def critique(
        self,
        version: RubricVersion,
        scores_a: list[int],
        scores_b: list[int],
        item_names: list[str],
        justifications: dict[str, tuple[str | None, str | None]] | None = None,
        judge_a: str = "judge_a",
        judge_b: str = "judge_b",
        max_examples: int = 6,
    ) -> RubricCritique:
        """
        Diagnose a disagreement pattern and propose a revision if the anchors
        are at fault.

        `justifications` maps item name to the two judges' stated reasons.
        Without them the critic can still see where disagreements cluster, but
        it cannot tell an anchor problem from an evidence problem -- so it is
        told to be conservative when they are missing.
        """
        boundary = self._boundary_evidence(scores_a, scores_b)

        if boundary.n_disagreements == 0:
            return RubricCritique(
                diagnosis="evidence",
                reason="No disagreements to diagnose.",
                revised=None,
                boundary=boundary,
                ok=True,
            )

        prompt = self._build_prompt(
            version.rubric,
            scores_a,
            scores_b,
            item_names,
            justifications or {},
            judge_a,
            judge_b,
            boundary,
            max_examples,
        )
        response = self.client.generate(CRITIC_SYSTEM_PROMPT, prompt)

        if not response.ok:
            return RubricCritique(
                diagnosis=None, reason=None, revised=None, boundary=boundary,
                ok=False, error=response.error,
            )

        parsed = self._parse(response.text)
        if parsed is None:
            return RubricCritique(
                diagnosis=None, reason=None, revised=None, boundary=boundary,
                ok=False, raw_reply=response.text,
                error="Critic reply could not be parsed.",
            )

        diagnosis, reason, revisions = parsed

        if diagnosis == "evidence" or not revisions:
            return RubricCritique(
                diagnosis="evidence", reason=reason, revised=None,
                boundary=boundary, ok=True, raw_reply=response.text,
            )

        revised, rejection = self._apply_revisions(version, revisions)
        if revised is None:
            return RubricCritique(
                diagnosis=diagnosis, reason=reason, revised=None,
                boundary=boundary, ok=True, rejected_reason=rejection,
                raw_reply=response.text,
            )

        return RubricCritique(
            diagnosis="anchors", reason=reason, revised=revised,
            boundary=boundary, ok=True, raw_reply=response.text,
        )

    # ------------------------------------------------------------------

    @staticmethod
    def _boundary_evidence(scores_a: list[int], scores_b: list[int]) -> BoundaryEvidence:
        """Count which level boundaries the disagreements straddle."""
        counts: Counter[tuple[int, int]] = Counter()
        for left, right in zip(scores_a, scores_b):
            if left != right:
                counts[(min(left, right), max(left, right))] += 1
        return BoundaryEvidence(
            boundary_counts=dict(counts),
            n_disagreements=sum(counts.values()),
        )

    def _build_prompt(
        self,
        rubric: Rubric,
        scores_a: list[int],
        scores_b: list[int],
        item_names: list[str],
        justifications: dict[str, tuple[str | None, str | None]],
        judge_a: str,
        judge_b: str,
        boundary: BoundaryEvidence,
        max_examples: int,
    ) -> str:
        disagreements = [
            (name, left, right)
            for name, left, right in zip(item_names, scores_a, scores_b)
            if left != right
        ][:max_examples]

        blocks = []
        for name, left, right in disagreements:
            reason_a, reason_b = justifications.get(name, (None, None))
            blocks.append(
                f"  Item: {name}\n"
                f"    {judge_a} scored {left}. Reason: {reason_a or '(not recorded)'}\n"
                f"    {judge_b} scored {right}. Reason: {reason_b or '(not recorded)'}"
            )

        dominant = boundary.dominant_boundary
        focus = (
            f"\nDisagreements concentrate on the {dominant[0]}/{dominant[1]} boundary.\n"
            if dominant
            else "\nDisagreements are spread across boundaries.\n"
        )

        caution = (
            ""
            if justifications
            else "\nNote: the evaluators' justifications were not recorded. Without "
            "them, be conservative -- diagnose 'anchors' only if the anchor text is "
            "plainly ambiguous on its own terms.\n"
        )

        return (
            f"Criterion: {rubric.criterion}\n\n"
            f"Current anchors:\n{rubric.render_anchors()}\n\n"
            f"{boundary.describe()}{focus}{caution}\n"
            f"Disagreement details:\n" + "\n".join(blocks) + "\n\n"
            f"Diagnose and, if the anchors are at fault, propose revised wording. "
            f"Keep exactly these score levels: {rubric.valid_scores}. Reply with JSON only."
        )

    @staticmethod
    def _parse(text: str) -> tuple[str, str | None, list[dict]] | None:
        cleaned = _strip_code_fences(text)
        # Revisions is a nested list, so a non-greedy {.*?} would truncate;
        # scan from each opening brace to the last closing one instead.
        for start in (m.start() for m in re.finditer(r"\{", cleaned)):
            for end in (m.end() for m in reversed(list(re.finditer(r"\}", cleaned)))):
                if end <= start:
                    continue
                try:
                    payload = json.loads(cleaned[start:end])
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict) or "diagnosis" not in payload:
                    continue
                diagnosis = str(payload["diagnosis"]).strip().lower()
                if diagnosis not in ("anchors", "evidence"):
                    continue
                revisions = payload.get("revisions") or []
                if not isinstance(revisions, list):
                    revisions = []
                reason = payload.get("reason")
                return diagnosis, (str(reason) if reason else None), revisions
        return None

    @staticmethod
    def _apply_revisions(
        version: RubricVersion, revisions: list[dict]
    ) -> tuple[RubricVersion | None, str | None]:
        """
        Build the revised rubric, refusing anything that changes the scale.

        Altering the level set produces a different instrument, which would
        make the before/after agreement comparison meaningless.
        """
        original = version.rubric
        valid = set(original.valid_scores)

        updates: dict[int, str] = {}
        for entry in revisions:
            if not isinstance(entry, dict) or "score" not in entry or "anchor" not in entry:
                continue
            try:
                score = int(entry["score"])
            except (TypeError, ValueError):
                continue
            anchor = str(entry["anchor"]).strip()
            if not anchor:
                continue
            if score not in valid:
                return None, (
                    f"Proposed a revision for level {score}, which is not in the "
                    f"declared scale {sorted(valid)}. Changing the level set would "
                    "create a different instrument, so the proposal was rejected."
                )
            updates[score] = anchor

        if not updates:
            return None, "No usable revisions were supplied."

        revised = Rubric(
            name=original.name,
            criterion=original.criterion,
            levels=[
                RubricLevel(level.score, updates.get(level.score, level.anchor))
                for level in original.levels
            ],
        )

        if revised.valid_scores != original.valid_scores:
            return None, "Revision altered the score levels; rejected."

        # A revision that reproduces the current anchors is not a revision.
        # Accepting it would advance the version counter while leaving the
        # instrument unchanged, presenting a wasted iteration as progress.
        from ..core.provenance import fingerprint_rubric

        if fingerprint_rubric(revised) == version.fingerprint:
            return None, (
                "Proposed anchors are identical to the current ones, so the "
                "instrument would be unchanged; treated as no revision."
            )

        changed = sorted(updates)
        return (
            version.revise(revised, f"Sharpened anchors for level(s) {changed}."),
            None,
        )
