"""
The adjudicator: a third judge that resolves disagreements.

When two judges give an item different scores, the usual response is to
average them, take a majority, or record the disagreement and move on. All
three discard the reason for the disagreement, which is the only thing that
could actually settle it.

The adjudicator reads both judges' scores *and their justifications*, then
does one of three things:

  resolve    Picks a score, with a stated reason for preferring one
             reading over the other.
  escalate   Declines to resolve, and says why. Genuine ambiguity in the
             rubric is not something a third model call can fix, and
             pretending otherwise manufactures false confidence.
  fail       Could not produce a usable answer at all.

Escalation is the important case. An adjudicator that always resolves is
just a tiebreaker with extra steps -- it converts every disagreement into
apparent consensus and hides the rubric defects that caused them. Items that
escalate are exactly the ones whose anchors need sharpening, so they are
carried forward as a distinct category rather than folded into the resolved
pile.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..judges.client import ModelClient
from ..judges.judge import JudgeVerdict
from ..judges.rubric import Rubric, _strip_code_fences

ADJUDICATOR_SYSTEM_PROMPT = (
    "You are adjudicating a disagreement between two evaluators who scored the "
    "same item against the same rubric.\n\n"
    "Read both scores and both justifications. Decide whether one reading is "
    "better supported by the rubric anchors.\n\n"
    "If one reading is clearly better supported, resolve the disagreement.\n"
    "If the disagreement stems from genuine ambiguity in the rubric itself -- "
    "where both readings are defensible -- escalate instead. Do not manufacture "
    "a decision you cannot justify from the anchors.\n\n"
    "Reply with a single JSON object and nothing else:\n"
    '{"action": "resolve" | "escalate", "score": <integer or null>, '
    '"reason": "<one sentence>"}'
)


@dataclass
class Adjudication:
    """The outcome of adjudicating one disagreement."""

    item_name: str
    judge_a: str
    judge_b: str
    score_a: int
    score_b: int
    action: str  # "resolve" | "escalate" | "fail"
    resolved_score: int | None
    reason: str | None
    raw_reply: str = ""
    error: str | None = None

    @property
    def is_resolved(self) -> bool:
        return self.action == "resolve" and self.resolved_score is not None

    @property
    def needs_human(self) -> bool:
        return self.action in ("escalate", "fail")

    def render(self) -> str:
        header = f"{self.item_name}: {self.judge_a}={self.score_a}, {self.judge_b}={self.score_b}"
        if self.is_resolved:
            return f"{header} -> resolved to {self.resolved_score}. {self.reason}"
        if self.action == "escalate":
            return f"{header} -> ESCALATED. {self.reason}"
        return f"{header} -> adjudication failed. {self.error}"


class Adjudicator:
    """A third model that resolves or escalates disagreements between judges."""

    def __init__(self, client: ModelClient, rubric: Rubric, label: str | None = None):
        self.client = client
        self.rubric = rubric
        self.label = label or f"adjudicator({client.name})"

    def adjudicate(
        self,
        item_name: str,
        item_context: str,
        verdict_a: JudgeVerdict,
        verdict_b: JudgeVerdict,
    ) -> Adjudication:
        """Resolve one disagreement, or escalate it."""
        if verdict_a.score is None or verdict_b.score is None:
            return Adjudication(
                item_name=item_name,
                judge_a=verdict_a.judge,
                judge_b=verdict_b.judge,
                score_a=verdict_a.score or -1,
                score_b=verdict_b.score or -1,
                action="fail",
                resolved_score=None,
                reason=None,
                error="Cannot adjudicate when a judge produced no score.",
            )

        prompt = self._build_prompt(item_name, item_context, verdict_a, verdict_b)
        response = self.client.generate(ADJUDICATOR_SYSTEM_PROMPT, prompt)

        base = dict(
            item_name=item_name,
            judge_a=verdict_a.judge,
            judge_b=verdict_b.judge,
            score_a=verdict_a.score,
            score_b=verdict_b.score,
        )

        if not response.ok:
            return Adjudication(
                **base,
                action="fail",
                resolved_score=None,
                reason=None,
                error=response.error,
            )

        parsed = self._parse(response.text)
        if parsed is None:
            return Adjudication(
                **base,
                action="fail",
                resolved_score=None,
                reason=None,
                raw_reply=response.text,
                error="Adjudicator reply could not be parsed.",
            )

        action, score, reason = parsed

        # An adjudicator that invents a score outside the two under dispute is
        # not adjudicating, it is re-scoring. Treat that as an escalation.
        if action == "resolve" and score not in (verdict_a.score, verdict_b.score):
            return Adjudication(
                **base,
                action="escalate",
                resolved_score=None,
                reason=(
                    f"Adjudicator proposed {score}, which neither judge gave. "
                    "Treated as an escalation rather than a third opinion."
                ),
                raw_reply=response.text,
            )

        return Adjudication(
            **base,
            action=action,
            resolved_score=score if action == "resolve" else None,
            reason=reason,
            raw_reply=response.text,
        )

    def _build_prompt(
        self,
        item_name: str,
        item_context: str,
        verdict_a: JudgeVerdict,
        verdict_b: JudgeVerdict,
    ) -> str:
        return (
            f"Criterion: {self.rubric.criterion}\n\n"
            f"Scoring anchors:\n{self.rubric.render_anchors()}\n\n"
            f"Item under assessment: {item_name}\n\n"
            f"Evidence:\n{item_context}\n\n"
            f"Evaluator {verdict_a.judge} scored {verdict_a.score}.\n"
            f"Their justification: {verdict_a.justification or '(none given)'}\n\n"
            f"Evaluator {verdict_b.judge} scored {verdict_b.score}.\n"
            f"Their justification: {verdict_b.justification or '(none given)'}\n\n"
            "Adjudicate. Reply with JSON only."
        )

    @staticmethod
    def _parse(text: str) -> tuple[str, int | None, str | None] | None:
        """Extract action, score, and reason from the adjudicator's reply."""
        cleaned = _strip_code_fences(text)
        for match in re.finditer(r"\{.*?\}", cleaned, re.DOTALL):
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict) or "action" not in payload:
                continue

            action = str(payload["action"]).strip().lower()
            if action not in ("resolve", "escalate"):
                continue

            score = payload.get("score")
            try:
                score = int(score) if score is not None else None
            except (TypeError, ValueError):
                score = None

            if action == "resolve" and score is None:
                # Claimed a resolution without naming a score.
                continue

            reason = payload.get("reason")
            return action, score, str(reason) if reason else None
        return None
