"""
The evidence auditor: deciding what is scoreable before scoring it.

A rubric asks how well some source addresses a topic. That question presumes
the retrieval step actually found something to assess. When it did not, a
judge asked to score anyway will still return a number -- models are
obliging that way -- and that number enters the table indistinguishable from
a real measurement.

The two cases it conflates are entirely different facts:

    score 1, evidence present   "the source addresses this, but only vaguely"
    score 1, evidence absent    "we retrieved nothing about this"

The first is a finding about the source. The second is a finding about the
retrieval. Reporting them in the same column silently converts a coverage
gap in the corpus into a coverage gap in the source.

This agent runs before judging and rules on each item:

    SUFFICIENT   enough to apply the rubric
    THIN         some bearing on the topic, but sparse; scoreable with a caveat
    ABSENT       nothing on this topic; not scoreable

ABSENT items are excluded from scoring and reported separately rather than
dropped, because a corpus that says nothing about a third of your rubric is
itself a result worth stating.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum

from ..judges.client import ModelClient
from ..judges.rubric import _strip_code_fences


class Sufficiency(str, Enum):
    SUFFICIENT = "sufficient"
    THIN = "thin"
    ABSENT = "absent"


AUDITOR_SYSTEM_PROMPT = (
    "You assess whether a body of retrieved evidence is adequate to score a "
    "topic against a rubric. You are NOT scoring the topic -- you are deciding "
    "whether scoring it is possible at all.\n\n"
    "Rule as follows:\n"
    "  sufficient -- the evidence directly addresses the topic; a rubric score "
    "would reflect the source.\n"
    "  thin       -- the evidence touches the topic only indirectly or in "
    "passing; a score would be weakly supported.\n"
    "  absent     -- the evidence does not address the topic at all; any score "
    "would be invented rather than measured.\n\n"
    "Judge only what is present. Do not reward evidence for being long, and do "
    "not penalise it for being brief if it is on point.\n\n"
    "Reply with a single JSON object and nothing else:\n"
    '{"sufficiency": "sufficient" | "thin" | "absent", "reason": "<one sentence>"}'
)


@dataclass
class EvidenceRuling:
    """The auditor's verdict on one item."""

    item_name: str
    sufficiency: Sufficiency | None
    reason: str | None
    ok: bool
    raw_reply: str = ""
    error: str | None = None

    @property
    def is_scoreable(self) -> bool:
        """
        Whether the item should proceed to judging.

        THIN items are scoreable: sparse evidence still constrains a judgment,
        and excluding them would discard real signal. They are flagged so the
        caveat travels with the result. Items whose audit failed are treated
        as scoreable too -- an auditor that cannot decide must not silently
        remove items from the study.
        """
        if not self.ok:
            return True
        return self.sufficiency is not Sufficiency.ABSENT

    def render(self) -> str:
        if not self.ok:
            return f"{self.item_name}: audit failed ({self.error}); item retained."
        return f"{self.item_name}: {self.sufficiency.value} -- {self.reason}"


@dataclass
class AuditReport:
    """Rulings across an item set, and what they imply for the study."""

    rulings: list[EvidenceRuling] = field(default_factory=list)

    @property
    def scoreable(self) -> list[str]:
        return [r.item_name for r in self.rulings if r.is_scoreable]

    @property
    def excluded(self) -> list[str]:
        return [r.item_name for r in self.rulings if not r.is_scoreable]

    @property
    def thin(self) -> list[str]:
        return [
            r.item_name
            for r in self.rulings
            if r.ok and r.sufficiency is Sufficiency.THIN
        ]

    @property
    def failed(self) -> list[str]:
        return [r.item_name for r in self.rulings if not r.ok]

    @property
    def exclusion_rate(self) -> float:
        return len(self.excluded) / len(self.rulings) if self.rulings else 0.0

    def summary(self) -> str:
        lines = [
            f"Audited {len(self.rulings)} item(s): "
            f"{len(self.scoreable)} scoreable, {len(self.excluded)} excluded",
        ]
        if self.thin:
            lines.append(f"Thin evidence (scoreable, flagged): {', '.join(self.thin)}")
        if self.excluded:
            lines.append(f"Excluded, no evidence found: {', '.join(self.excluded)}")
            lines.append(
                "  These are not low scores. The corpus does not address them, so a "
                "score would describe the retrieval rather than the source."
            )
        if self.failed:
            lines.append(f"Audit failed (retained by default): {', '.join(self.failed)}")
        return "\n".join(lines)


class EvidenceAuditor:
    """Rules on whether each item's evidence can support a rubric score."""

    def __init__(self, client: ModelClient, criterion: str, label: str | None = None):
        self.client = client
        self.criterion = criterion
        self.label = label or f"auditor({client.name})"

    def audit_item(self, item_name: str, item_context: str) -> EvidenceRuling:
        """Rule on one item."""
        if not item_context or not item_context.strip():
            return EvidenceRuling(
                item_name=item_name,
                sufficiency=Sufficiency.ABSENT,
                reason="No evidence was supplied for this item.",
                ok=True,
            )

        prompt = (
            f"Topic to be scored: {item_name}\n"
            f"Rubric criterion: {self.criterion}\n\n"
            f"Retrieved evidence:\n{item_context}\n\n"
            "Is this evidence adequate to score the topic? Reply with JSON only."
        )
        response = self.client.generate(AUDITOR_SYSTEM_PROMPT, prompt)

        if not response.ok:
            return EvidenceRuling(
                item_name=item_name,
                sufficiency=None,
                reason=None,
                ok=False,
                error=response.error,
            )

        parsed = self._parse(response.text)
        if parsed is None:
            return EvidenceRuling(
                item_name=item_name,
                sufficiency=None,
                reason=None,
                ok=False,
                raw_reply=response.text,
                error="Auditor reply could not be parsed.",
            )

        sufficiency, reason = parsed
        return EvidenceRuling(
            item_name=item_name,
            sufficiency=sufficiency,
            reason=reason,
            ok=True,
            raw_reply=response.text,
        )

    def audit(self, items) -> AuditReport:
        """Rule on every item in a panel."""
        return AuditReport(
            rulings=[self.audit_item(item.name, item.context) for item in items]
        )

    @staticmethod
    def _parse(text: str) -> tuple[Sufficiency, str | None] | None:
        cleaned = _strip_code_fences(text)
        for match in re.finditer(r"\{.*?\}", cleaned, re.DOTALL):
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict) or "sufficiency" not in payload:
                continue
            raw = str(payload["sufficiency"]).strip().lower()
            try:
                sufficiency = Sufficiency(raw)
            except ValueError:
                continue
            reason = payload.get("reason")
            return sufficiency, str(reason) if reason else None
        return None
