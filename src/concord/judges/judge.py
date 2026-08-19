"""
A single judge, as a LangGraph state machine.

Scoring one item with one model is not a single call. Real judges return
prose when you asked for JSON, wrap answers in code fences, drift outside
the rubric range, or hedge instead of committing to a number. Handling that
is a small workflow with genuine state -- attempt count, the last raw reply,
which parse strategy worked -- and conditional routing between a repair path
and a terminal path.

    score -> validate -> [parsed?] -> finalize
                      \\-> [failed, attempts left?] -> repair -> validate
                      \\-> [failed, exhausted]      -> finalize (as failure)

Two things worth noting about the design.

First, a judge that cannot produce a parseable score is recorded as a
failure rather than dropped. Silently discarding unparseable items biases
the sample toward whatever the judge found easy to score, and the resulting
agreement statistic inherits that bias invisibly. The failure rate is
carried forward and surfaced to the reliability gate.

Second, the repair step quotes the model's own reply back to it. When a
judge fails to produce JSON the judgment is usually present and only the
format is wrong, so showing it the malformed output works better than
restating the instruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .client import ModelClient
from .rubric import (
    SYSTEM_PROMPT,
    ParsedScore,
    Rubric,
    build_prompt,
    build_repair_prompt,
    parse_response,
)


@dataclass
class JudgeVerdict:
    """The outcome of one judge scoring one item."""

    judge: str
    item_name: str
    score: int | None
    justification: str | None
    ok: bool
    attempts: int
    parse_method: str
    latency_seconds: float
    error: str | None = None
    raw_reply: str = ""


class JudgeState(TypedDict, total=False):
    """State carried through the scoring graph."""

    item_name: str
    item_context: str
    attempts: int
    max_attempts: int
    raw_reply: str
    latency_total: float
    parsed_score: int | None
    justification: str | None
    parse_ok: bool
    parse_method: str
    error: str | None
    transport_failed: bool


def build_judge_graph(client: ModelClient, rubric: Rubric):
    """
    Compile the scoring workflow for one judge.

    The graph is built once per judge and reused across items, so the model
    client and rubric are closed over rather than threaded through state.
    """

    def node_score(state: JudgeState) -> dict:
        """First attempt: ask for a score."""
        prompt = build_prompt(rubric, state["item_name"], state["item_context"])
        response = client.generate(SYSTEM_PROMPT, prompt)

        if not response.ok:
            return {
                "attempts": state.get("attempts", 0) + 1,
                "raw_reply": "",
                "latency_total": state.get("latency_total", 0.0)
                + response.latency_seconds,
                "transport_failed": True,
                "error": response.error,
            }

        return {
            "attempts": state.get("attempts", 0) + 1,
            "raw_reply": response.text,
            "latency_total": state.get("latency_total", 0.0) + response.latency_seconds,
            "transport_failed": False,
        }

    def node_validate(state: JudgeState) -> dict:
        """Try to extract a rubric-valid score from whatever came back."""
        if state.get("transport_failed"):
            return {
                "parse_ok": False,
                "parse_method": "none",
                "parsed_score": None,
                "justification": None,
            }

        parsed: ParsedScore = parse_response(state.get("raw_reply", ""), rubric)
        return {
            "parse_ok": parsed.ok,
            "parse_method": parsed.method,
            "parsed_score": parsed.score,
            "justification": parsed.justification,
            "error": parsed.error,
        }

    def node_repair(state: JudgeState) -> dict:
        """Show the model its own malformed reply, with the item restated."""
        prompt = build_repair_prompt(
            rubric,
            state["item_name"],
            state["item_context"],
            state.get("raw_reply", ""),
        )
        response = client.generate(SYSTEM_PROMPT, prompt)

        if not response.ok:
            return {
                "attempts": state.get("attempts", 0) + 1,
                "latency_total": state.get("latency_total", 0.0)
                + response.latency_seconds,
                "transport_failed": True,
                "error": response.error,
            }

        return {
            "attempts": state.get("attempts", 0) + 1,
            "raw_reply": response.text,
            "latency_total": state.get("latency_total", 0.0) + response.latency_seconds,
            "transport_failed": False,
        }

    def node_finalize(state: JudgeState) -> dict:
        """Terminal node; state is already complete."""
        return {}

    def route_after_validate(state: JudgeState) -> str:
        """Repair once more if we failed and still have attempts in hand."""
        if state.get("parse_ok"):
            return "finalize"
        if state.get("attempts", 0) < state.get("max_attempts", 2):
            return "repair"
        return "finalize"

    graph = StateGraph(JudgeState)
    graph.add_node("score", node_score)
    graph.add_node("validate", node_validate)
    graph.add_node("repair", node_repair)
    graph.add_node("finalize", node_finalize)

    graph.set_entry_point("score")
    graph.add_edge("score", "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validate,
        {"repair": "repair", "finalize": "finalize"},
    )
    graph.add_edge("repair", "validate")
    graph.add_edge("finalize", END)

    return graph.compile()


class Judge:
    """One model applying one rubric, with retry and repair built in."""

    def __init__(
        self,
        client: ModelClient,
        rubric: Rubric,
        max_attempts: int = 2,
        label: str | None = None,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        self.client = client
        self.rubric = rubric
        self.max_attempts = max_attempts
        self.label = label or client.name
        self._graph = build_judge_graph(client, rubric)

    def score_item(self, item_name: str, item_context: str) -> JudgeVerdict:
        """Score a single item, repairing malformed replies where possible."""
        initial: JudgeState = {
            "item_name": item_name,
            "item_context": item_context,
            "attempts": 0,
            "max_attempts": self.max_attempts,
            "latency_total": 0.0,
        }

        final = self._graph.invoke(initial)

        return JudgeVerdict(
            judge=self.label,
            item_name=item_name,
            score=final.get("parsed_score"),
            justification=final.get("justification"),
            ok=bool(final.get("parse_ok")),
            attempts=int(final.get("attempts", 0)),
            parse_method=final.get("parse_method", "none"),
            latency_seconds=float(final.get("latency_total", 0.0)),
            error=final.get("error"),
            raw_reply=final.get("raw_reply", ""),
        )
