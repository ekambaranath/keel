"""
Rubrics, prompts, and response parsing.

A rubric here is an ordered set of levels, each with a written anchor
describing what earns that score. The anchors go into the prompt verbatim,
because a judge asked to "rate coverage from 0 to 4" without being told what
a 3 means will invent its own scale -- and two judges inventing their own
scales is precisely the disagreement you'll later mistake for a finding.

Parsing is deliberately forgiving. Models append explanations, wrap JSON in
code fences, write "Rating: 3" instead of JSON, or answer in prose. A strict
parser turns all of that into missing data, and missing data that correlates
with item difficulty is worse than a slightly messy parse. The strategy is
tiered: structured JSON first, then a labelled score, then a bare digit,
then give up and say so.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class RubricLevel:
    """One scoring level and the written anchor that defines it."""

    score: int
    anchor: str


@dataclass
class Rubric:
    """An ordered scoring scale with written anchors."""

    name: str
    criterion: str
    levels: list[RubricLevel]

    def __post_init__(self) -> None:
        if len(self.levels) < 2:
            raise ValueError("A rubric needs at least two levels.")
        scores = [level.score for level in self.levels]
        if len(set(scores)) != len(scores):
            raise ValueError(f"Rubric levels must have distinct scores; got {scores}.")
        self.levels = sorted(self.levels, key=lambda level: level.score)

    @property
    def minimum(self) -> int:
        return self.levels[0].score

    @property
    def maximum(self) -> int:
        return self.levels[-1].score

    @property
    def valid_scores(self) -> list[int]:
        return [level.score for level in self.levels]

    def render_anchors(self) -> str:
        return "\n".join(f"  {level.score} = {level.anchor}" for level in self.levels)

    @classmethod
    def from_dict(cls, payload: dict) -> "Rubric":
        return cls(
            name=payload["name"],
            criterion=payload["criterion"],
            levels=[
                RubricLevel(score=int(level["score"]), anchor=level["anchor"])
                for level in payload["levels"]
            ],
        )


@dataclass
class ParsedScore:
    """Outcome of parsing one model response."""

    score: int | None
    justification: str | None
    ok: bool
    method: str
    raw: str
    error: str | None = None


SYSTEM_PROMPT = (
    "You are an impartial evaluator applying a fixed scoring rubric. "
    "Score strictly against the anchors you are given -- do not invent "
    "intermediate levels or refuse to score.\n\n"
    "Reply with a single JSON object and nothing else:\n"
    '{"score": <integer>, "justification": "<one sentence>"}'
)


def build_prompt(rubric: Rubric, item_name: str, item_context: str) -> str:
    """Assemble the user-facing prompt for one item."""
    return (
        f"Criterion: {rubric.criterion}\n\n"
        f"Scoring anchors:\n{rubric.render_anchors()}\n\n"
        f"Item under assessment: {item_name}\n\n"
        f"Evidence:\n{item_context}\n\n"
        f"Score this item from {rubric.minimum} to {rubric.maximum}. "
        'Reply with JSON only: {"score": <integer>, "justification": "<one sentence>"}'
    )


def build_repair_prompt(
    rubric: Rubric, item_name: str, item_context: str, previous_reply: str
) -> str:
    """
    Follow-up prompt when the first reply could not be parsed.

    The item and its evidence are restated in full. That matters: the repair
    turn is a fresh request with no conversation history behind it, so a
    prompt containing only "your last reply was malformed" would ask the
    model to produce a score without telling it what it is scoring. Quoting
    the malformed reply back is useful too, because the failure is usually
    format rather than comprehension -- the judgment is in there, it just
    isn't machine-readable.
    """
    truncated = previous_reply.strip()[:500]
    return (
        f"Criterion: {rubric.criterion}\n\n"
        f"Scoring anchors:\n{rubric.render_anchors()}\n\n"
        f"Item under assessment: {item_name}\n\n"
        f"Evidence:\n{item_context}\n\n"
        "Your previous reply could not be parsed as JSON:\n"
        f"---\n{truncated}\n---\n\n"
        "Reply again with ONLY a JSON object, no other text, no code fences:\n"
        f'{{"score": <integer between {rubric.minimum} and {rubric.maximum}>, '
        '"justification": "<one sentence>"}'
    )


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

_JSON_OBJECT = re.compile(r"\{[^{}]*\}", re.DOTALL)
_LABELLED_SCORE = re.compile(
    r"(?:score|rating)\s*[:=]\s*\[?\s*(-?\d+)", re.IGNORECASE
)
_BARE_INTEGER = re.compile(r"(?<![\d.])(-?\d+)(?![\d.])")


def parse_response(text: str, rubric: Rubric) -> ParsedScore:
    """
    Extract a score from a model reply, trying progressively looser strategies.

    Order matters: JSON is unambiguous, a labelled score is nearly so, and a
    bare integer is a last resort that can pick up a stray number from prose.
    Whichever strategy succeeded is recorded, so a run that leaned heavily on
    the loose fallbacks is visible rather than silently trusted.
    """
    if not text or not text.strip():
        return ParsedScore(
            score=None,
            justification=None,
            ok=False,
            method="none",
            raw=text,
            error="Empty response.",
        )

    cleaned = _strip_code_fences(text)

    # 1. Structured JSON.
    for match in _JSON_OBJECT.finditer(cleaned):
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or "score" not in payload:
            continue
        try:
            score = int(payload["score"])
        except (TypeError, ValueError):
            continue
        if score in rubric.valid_scores:
            justification = payload.get("justification")
            return ParsedScore(
                score=score,
                justification=str(justification) if justification else None,
                ok=True,
                method="json",
                raw=text,
            )
        return ParsedScore(
            score=None,
            justification=None,
            ok=False,
            method="json",
            raw=text,
            error=(
                f"Score {score} is outside the rubric range "
                f"{rubric.minimum}-{rubric.maximum}."
            ),
        )

    # 2. A labelled score such as "Rating: 3".
    labelled = _LABELLED_SCORE.search(cleaned)
    if labelled:
        score = int(labelled.group(1))
        if score in rubric.valid_scores:
            return ParsedScore(
                score=score,
                justification=None,
                ok=True,
                method="labelled",
                raw=text,
            )

    # 3. A bare integer, only if exactly one plausible candidate exists.
    candidates = [
        int(value)
        for value in _BARE_INTEGER.findall(cleaned)
        if int(value) in rubric.valid_scores
    ]
    if len(set(candidates)) == 1:
        return ParsedScore(
            score=candidates[0],
            justification=None,
            ok=True,
            method="bare_integer",
            raw=text,
        )

    if len(set(candidates)) > 1:
        return ParsedScore(
            score=None,
            justification=None,
            ok=False,
            method="ambiguous",
            raw=text,
            error=f"Multiple candidate scores found: {sorted(set(candidates))}.",
        )

    return ParsedScore(
        score=None,
        justification=None,
        ok=False,
        method="none",
        raw=text,
        error="No score found in the reply.",
    )


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences, which models add unprompted."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines)
    return stripped


# --------------------------------------------------------------------------
# A ready-made rubric
# --------------------------------------------------------------------------


def regulatory_coverage_rubric(criterion: str) -> Rubric:
    """
    A 0-4 coverage rubric for assessing how thoroughly a regulation addresses
    a given risk. Anchors escalate from silence through generic
    acknowledgement to concrete, enforceable mechanisms.
    """
    return Rubric(
        name="regulatory_coverage",
        criterion=criterion,
        levels=[
            RubricLevel(0, "No mention of this risk at all."),
            RubricLevel(1, "Generic acknowledgement, with no specifics or examples."),
            RubricLevel(2, "Identifies where the risk arises, with specific examples."),
            RubricLevel(
                3, "Detailed discussion including mitigation strategies or standards."
            ),
            RubricLevel(
                4,
                "Comprehensive coverage with concrete, enforceable mechanisms and remedies.",
            ),
        ],
    )
