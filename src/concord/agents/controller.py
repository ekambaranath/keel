"""
The adaptive controller: an agent that pursues a reportable metric.

Everything else in Concord is diagnostic -- it tells you the panel is
underpowered, or the judges disagree, or one judge is unstable. This module
acts on that. It is a goal-directed loop:

    diagnose -> plan -> act -> diagnose -> ...

with the goal "produce a metric the gate will allow us to report", a budget
that bounds how much it may spend pursuing that, and a termination condition
that fires when the goal is met, the budget is exhausted, or no remaining
action would help.

That last case matters. An agent that keeps acting because it has budget
left is worse than one that stops: adding items to a panel whose judges are
measuring different constructs will never fix the agreement, it will just
buy a tighter confidence interval around a bad number. The planner tracks
which remedies it has already tried and refuses to repeat one that did not
move the blocking finding -- this is replanning rather than retrying.

**On the planner.** The plan step asks a model to choose the next action
given the current diagnostic state, and validates the reply against the
actions that are actually available. If the model is unreachable, replies
with something unparseable, or proposes an action that is not currently
applicable, a deterministic policy takes over. Production planners need that
fallback: an agent whose control flow depends on a model returning
well-formed JSON is an agent that stops working the first time it doesn't.
Which path was taken is recorded on every step, so a run that quietly fell
back to the policy for all six iterations is visible rather than assumed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Sequence, TypedDict

from langgraph.graph import END, StateGraph

from .. import gate
from ..gate import Decision, GateReport, GateThresholds
from ..judges.client import ModelClient
from ..judges.judge import Judge
from ..judges.panel import PanelItem
from ..core.provenance import Provenance, RubricVersion, ScoreSet
from ..judges.rubric import Rubric, _strip_code_fences
from ..pipeline import PipelineResult, run_pipeline

# Actions the controller may take.
ADD_ITEMS = "add_items"
ADD_REPEATS = "add_repeats"
REFINE_RUBRIC = "refine_rubric"
AUDIT_EVIDENCE = "audit_evidence"
FINALIZE = "finalize"
STOP = "stop"

ALL_ACTIONS = (ADD_ITEMS, ADD_REPEATS, REFINE_RUBRIC, AUDIT_EVIDENCE, FINALIZE, STOP)

PLANNER_SYSTEM_PROMPT = (
    "You are the controller of an evaluation panel. Your goal is to obtain a "
    "reliability metric that can be reported, by choosing one remedial action "
    "at a time.\n\n"
    "Available actions:\n"
    "  add_items    -- score more items. Fixes low statistical power and wide "
    "confidence intervals. Does NOT fix judges who disagree on substance.\n"
    "  add_repeats  -- re-run judges over existing items. Fixes unmeasured or "
    "poor self-consistency. Does NOT fix low agreement between judges.\n"
    "  refine_rubric  -- diagnose whether judges disagree because the anchor "
    "wording is ambiguous, and sharpen it. This is the only action that "
    "addresses low agreement between judges.\n"
    "  audit_evidence -- check whether items actually have evidence to score "
    "against. Fixes scores that were invented rather than measured.\n"
    "  finalize       -- adjudicate remaining disagreements and emit the final "
    "score set. Choose this once the metric is reportable.\n"
    "  stop           -- halt without finalising, when no remaining action "
    "addresses the blocking problem.\n\n"
    "Note: adding items or repeats will NOT fix low agreement between judges. "
    "If judges disagree on substance, only refine_rubric can help.\n\n"
    "Choose the action that addresses the CURRENT blocking finding. Do not "
    "repeat an action that has already been tried without improving the "
    "situation.\n\n"
    "Reply with a single JSON object and nothing else:\n"
    '{"action": "<one of the above>", "reason": "<one sentence>"}'
)


@dataclass
class ControllerStep:
    """One iteration of the loop: what was seen, decided, and done."""

    iteration: int
    decision: Decision
    headline_value: float | None
    blocking_checks: list[str]
    action: str
    reason: str
    planner_source: str  # "model" | "policy" | "policy(model-unavailable)" etc.
    items_scored: int
    repeats: int
    adjudications_resolved: int = 0
    adjudications_escalated: int = 0
    rubric_version: str | None = None

    def render(self) -> str:
        blocked = ", ".join(self.blocking_checks) if self.blocking_checks else "none"
        value = (
            f"{self.headline_value:.4f}" if self.headline_value is not None else "withheld"
        )
        version = f"  rubric={self.rubric_version}" if self.rubric_version else ""
        lines = [
            f"[iteration {self.iteration}] {self.decision.value}  metric={value}  "
            f"items={self.items_scored}  repeats={self.repeats}{version}",
            f"    blocking: {blocked}",
            f"    action:   {self.action} ({self.planner_source})",
            f"    reason:   {self.reason}",
        ]
        if self.adjudications_resolved or self.adjudications_escalated:
            lines.append(
                f"    adjudication: {self.adjudications_resolved} resolved, "
                f"{self.adjudications_escalated} escalated"
            )
        return "\n".join(lines)


@dataclass
class ControllerResult:
    """The full trajectory and final state of a controller run."""

    steps: list[ControllerStep]
    final: PipelineResult
    goal_met: bool
    stop_reason: str
    escalated_items: list[str] = field(default_factory=list)
    excluded_items: list[str] = field(default_factory=list)
    final_scores: ScoreSet | None = None
    rubric_version: RubricVersion | None = None
    critiques: list = field(default_factory=list)

    @property
    def iterations(self) -> int:
        return len(self.steps)

    def render(self) -> str:
        lines = ["CONTROLLER TRAJECTORY", "=" * 74]
        for step in self.steps:
            lines.append(step.render())
            lines.append("")
        lines.append("=" * 74)
        lines.append(f"Goal met: {self.goal_met}")
        lines.append(f"Stopped because: {self.stop_reason}")
        if self.rubric_version is not None:
            lines.append(f"Final rubric: {self.rubric_version.label}")
            if self.rubric_version.change_note:
                lines.append(f"  {self.rubric_version.change_note}")
        if self.excluded_items:
            lines.append(
                f"Excluded, no supporting evidence ({len(self.excluded_items)}): "
                + ", ".join(self.excluded_items)
            )
        if self.escalated_items:
            lines.append(
                f"Escalated to human review ({len(self.escalated_items)}): "
                + ", ".join(self.escalated_items)
            )
        if self.final_scores is not None:
            lines.append(
                f"Final score set: {self.final_scores.provenance.value.upper()} "
                "-- deliverable only, deliberately excluded from reliability statistics."
            )
        lines.append("")
        lines.append("FINAL STATE")
        lines.append("=" * 74)
        lines.append(self.final.render())
        return "\n".join(lines)


class ControllerState(TypedDict, total=False):
    """State threaded through the controller graph."""

    iteration: int
    max_iterations: int
    items: list[PanelItem]
    reserve: list[PanelItem]
    repeats: int
    max_repeats: int
    result: PipelineResult
    report: GateReport
    action: str
    reason: str
    planner_source: str
    tried: list[str]
    steps: list[ControllerStep]
    goal_met: bool
    stop_reason: str
    escalated: list[str]
    last_blocking: list[str]
    rubric_version: RubricVersion
    excluded_items: list[str]
    critiques: list
    audit_report: object
    final_scores: ScoreSet | None
    finalized: bool


class AdaptiveController:
    """
    Runs a panel repeatedly, adapting the design until the gate allows a metric.

    The loop is built as a cyclic LangGraph: the act nodes route back into
    diagnose, so the graph genuinely revisits earlier states rather than
    running once through a pipeline.
    """

    def __init__(
        self,
        judges: Sequence[Judge],
        rubric: Rubric,
        planner_client: ModelClient | None = None,
        adjudicator=None,
        critic=None,
        auditor=None,
        thresholds: GateThresholds | None = None,
        max_iterations: int = 6,
        items_per_expansion: int = 6,
        max_repeats: int = 5,
        n_resamples: int = 4_000,
        n_simulations: int = 800,
    ):
        if len(judges) < 2:
            raise ValueError("The controller needs at least two judges.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self.judges = list(judges)
        self.rubric = rubric
        self.planner_client = planner_client
        self.adjudicator = adjudicator
        self.critic = critic
        self.auditor = auditor
        self.thresholds = thresholds
        self.max_iterations = max_iterations
        self.items_per_expansion = items_per_expansion
        self.max_repeats = max_repeats
        self.n_resamples = n_resamples
        self.n_simulations = n_simulations
        self._graph = self._build_graph()

    # ------------------------------------------------------------------ run

    def run(
        self,
        items: Sequence[PanelItem],
        reserve: Sequence[PanelItem] = (),
        repeats: int = 2,
    ) -> ControllerResult:
        """Pursue a reportable metric, starting from `items`."""
        if not items:
            raise ValueError("Cannot start a controller run with no items.")

        initial: ControllerState = {
            "iteration": 0,
            "max_iterations": self.max_iterations,
            "items": list(items),
            "reserve": list(reserve),
            "repeats": repeats,
            "max_repeats": self.max_repeats,
            "tried": [],
            "steps": [],
            "goal_met": False,
            "stop_reason": "",
            "escalated": [],
            "last_blocking": [],
            "rubric_version": RubricVersion(rubric=self.rubric),
            "excluded_items": [],
            "critiques": [],
            "audit_report": None,
            "final_scores": None,
            "finalized": False,
        }

        # recursion_limit must accommodate diagnose+plan+act per iteration.
        final = self._graph.invoke(
            initial, {"recursion_limit": self.max_iterations * 4 + 10}
        )

        return ControllerResult(
            steps=final.get("steps", []),
            final=final["result"],
            goal_met=bool(final.get("goal_met")),
            stop_reason=final.get("stop_reason", "unknown"),
            escalated_items=final.get("escalated", []),
            excluded_items=final.get("excluded_items", []),
            final_scores=final.get("final_scores"),
            rubric_version=final.get("rubric_version"),
            critiques=final.get("critiques", []),
        )

    def _rebind_rubric(self, revised: Rubric) -> None:
        """
        Rebuild judges against a revised rubric.

        Each Judge compiles a graph closed over its rubric, so replacing the
        attribute alone would leave the compiled graph scoring against the old
        anchors -- a silent failure where the run appears to use the new rubric
        and does not.
        """
        self.rubric = revised
        self.judges = [
            Judge(
                judge.client,
                revised,
                max_attempts=judge.max_attempts,
                label=judge.label,
            )
            for judge in self.judges
        ]

    # ---------------------------------------------------------------- graph

    def _build_graph(self):
        graph = StateGraph(ControllerState)
        graph.add_node("diagnose", self._node_diagnose)
        graph.add_node("plan", self._node_plan)
        graph.add_node("add_items", self._node_add_items)
        graph.add_node("add_repeats", self._node_add_repeats)
        graph.add_node("refine_rubric", self._node_refine_rubric)
        graph.add_node("audit_evidence", self._node_audit_evidence)
        graph.add_node("finalize", self._node_finalize)
        graph.add_node("halt", self._node_halt)

        graph.set_entry_point("diagnose")
        graph.add_edge("diagnose", "plan")
        graph.add_conditional_edges(
            "plan",
            lambda state: state["action"],
            {
                ADD_ITEMS: "add_items",
                ADD_REPEATS: "add_repeats",
                REFINE_RUBRIC: "refine_rubric",
                AUDIT_EVIDENCE: "audit_evidence",
                FINALIZE: "finalize",
                STOP: "halt",
            },
        )
        # The cycle: every action returns to diagnosis.
        graph.add_edge("add_items", "diagnose")
        graph.add_edge("add_repeats", "diagnose")
        graph.add_edge("refine_rubric", "diagnose")
        graph.add_edge("audit_evidence", "diagnose")
        graph.add_edge("finalize", END)
        graph.add_edge("halt", END)
        return graph.compile()

    # ---------------------------------------------------------------- nodes

    def _node_diagnose(self, state: ControllerState) -> dict:
        """Run the panel and gate it. This is the agent's perception step."""
        result = run_pipeline(
            self.judges,
            state["rubric_version"].rubric,
            state["items"],
            repeats=state["repeats"],
            thresholds=self.thresholds,
            n_resamples=self.n_resamples,
            n_simulations=self.n_simulations,
        )
        blocking = [finding.check for finding in result.report.blocking_findings]
        return {
            "result": result,
            "report": result.report,
            "iteration": state["iteration"] + 1,
            "last_blocking": blocking,
        }

    def _node_plan(self, state: ControllerState) -> dict:
        """Choose the next action. Model first, deterministic policy as fallback."""
        report = state["report"]
        available = self._available_actions(state)

        if report.decision is not Decision.BLOCK:
            if self.adjudicator is not None and not state.get("finalized"):
                action, reason, source = (
                    FINALIZE,
                    "Gate allows the metric to be reported; finalising scores.",
                    "policy",
                )
            else:
                action, reason, source = (
                    STOP,
                    "Gate allows the metric to be reported.",
                    "policy",
                )
        elif state["iteration"] >= state["max_iterations"]:
            action, reason, source = (
                STOP,
                f"Iteration budget of {state['max_iterations']} exhausted.",
                "policy",
            )
        elif available == [STOP]:
            action, reason, source = (
                STOP,
                "No remaining action addresses the blocking findings.",
                "policy",
            )
        else:
            action, reason, source = self._choose_action(state, available)

        step = ControllerStep(
            iteration=state["iteration"],
            decision=report.decision,
            headline_value=report.headline_value,
            blocking_checks=state["last_blocking"],
            action=action,
            reason=reason,
            planner_source=source,
            items_scored=len(state["items"]),
            repeats=state["repeats"],
        )

        updates: dict = {
            "action": action,
            "reason": reason,
            "planner_source": source,
            "steps": state["steps"] + [step],
        }
        if action == STOP:
            updates["goal_met"] = report.decision is not Decision.BLOCK
            updates["stop_reason"] = reason
        elif action == FINALIZE:
            updates["finalized"] = True
        return updates

    def _node_add_items(self, state: ControllerState) -> dict:
        """Draw more items from the reserve pool."""
        take = min(self.items_per_expansion, len(state["reserve"]))
        return {
            "items": state["items"] + state["reserve"][:take],
            "reserve": state["reserve"][take:],
            "tried": state["tried"] + [ADD_ITEMS],
        }

    def _node_add_repeats(self, state: ControllerState) -> dict:
        """Increase runs per item to sharpen the stability estimate."""
        return {
            "repeats": min(state["repeats"] + 1, state["max_repeats"]),
            "tried": state["tried"] + [ADD_REPEATS],
        }

    def _node_refine_rubric(self, state: ControllerState) -> dict:
        """
        Ask the critic whether the anchors are causing the disagreement.

        A successful refinement creates a NEW rubric version. The panel is
        re-run against it and the two versions are compared -- never pooled,
        since scores taken with different anchors came from different
        instruments.
        """
        result = state["result"]
        panel = result.panel
        first, second, kept = panel.complete_pairs(result.judge_a, result.judge_b)

        justifications = {}
        for name in kept:
            runs_a = panel.verdicts[result.judge_a].get(name, [])
            runs_b = panel.verdicts[result.judge_b].get(name, [])
            justifications[name] = (
                runs_a[0].justification if runs_a else None,
                runs_b[0].justification if runs_b else None,
            )

        critique = self.critic.critique(
            state["rubric_version"],
            first,
            second,
            kept,
            justifications=justifications,
            judge_a=result.judge_a,
            judge_b=result.judge_b,
        )

        steps = list(state["steps"])
        updates: dict = {
            "tried": state["tried"] + [REFINE_RUBRIC],
            "critiques": state["critiques"] + [critique],
        }

        if critique.proposes_change:
            # Rebuild the judges against the revised anchors; the old judges
            # hold a compiled graph closed over the previous rubric.
            self._rebind_rubric(critique.revised.rubric)
            updates["rubric_version"] = critique.revised
            if steps:
                steps[-1].rubric_version = critique.revised.label
                steps[-1].reason += f" Anchors revised to {critique.revised.label}."
        elif steps:
            steps[-1].reason += (
                " Critic attributed the disagreement to the evidence, not the anchors."
            )

        updates["steps"] = steps
        return updates

    def _node_audit_evidence(self, state: ControllerState) -> dict:
        """Drop items the auditor rules unscoreable, and record why."""
        report = self.auditor.audit(state["items"])
        excluded = set(report.excluded)
        retained = [item for item in state["items"] if item.name not in excluded]

        steps = list(state["steps"])
        if steps:
            steps[-1].reason += (
                f" Audited {len(state['items'])} items; excluded {len(excluded)} "
                "with no supporting evidence."
            )

        # Never audit the panel down below what agreement needs.
        if len(retained) < 3:
            return {
                "tried": state["tried"] + [AUDIT_EVIDENCE],
                "audit_report": report,
                "steps": steps,
            }

        return {
            "items": retained,
            "excluded_items": state["excluded_items"] + sorted(excluded),
            "tried": state["tried"] + [AUDIT_EVIDENCE],
            "audit_report": report,
            "steps": steps,
        }

    def _node_finalize(self, state: ControllerState) -> dict:
        """
        Adjudicate remaining disagreements and emit the deliverable.

        The adjudicated scores are tagged ADJUDICATED and are deliberately
        NOT fed back into any reliability statistic -- reconciled scores are
        no longer independent, so agreement computed on them would measure
        the reconciliation. The reliability numbers reported for this run
        remain those computed on the raw scores.
        """
        result = state["result"]
        escalated: list[str] = []
        resolved = 0

        if self.adjudicator is not None:
            panel = result.panel
            first, second, kept = panel.complete_pairs(result.judge_a, result.judge_b)
            final_scores: dict[str, int | None] = {}

            for name, left, right in zip(kept, first, second):
                if left == right:
                    final_scores[name] = left
                    continue
                verdict_a = panel.verdicts[result.judge_a][name][0]
                verdict_b = panel.verdicts[result.judge_b][name][0]
                context = next(
                    (item.context for item in state["items"] if item.name == name), name
                )
                outcome = self.adjudicator.adjudicate(name, context, verdict_a, verdict_b)
                if outcome.is_resolved:
                    final_scores[name] = outcome.resolved_score
                    resolved += 1
                else:
                    final_scores[name] = None
                    escalated.append(name)

            final = ScoreSet(
                scores={"final": final_scores},
                item_names=kept,
                rubric_fingerprint=state["rubric_version"].fingerprint,
                provenance=Provenance.ADJUDICATED,
                derived_from=f"{result.judge_a}+{result.judge_b} raw",
            )
        else:
            final = None

        steps = list(state["steps"])
        if steps:
            steps[-1].adjudications_resolved = resolved
            steps[-1].adjudications_escalated = len(escalated)

        return {
            "final_scores": final,
            "escalated": state["escalated"] + escalated,
            "goal_met": True,
            "stop_reason": "Metric is reportable; disagreements finalised.",
            "steps": steps,
        }

    def _node_halt(self, state: ControllerState) -> dict:
        return {}

    # --------------------------------------------------------------- policy

    def _available_actions(self, state: ControllerState) -> list[str]:
        """
        Which actions could still help, given what has been tried and what
        is blocking.

        An action is excluded once it has been tried and the finding it
        addresses is still blocking -- repeating it would be retrying rather
        than replanning.
        """
        blocking = set(state["last_blocking"])
        tried = state["tried"]
        available: list[str] = []

        power_blocked = {"power (detectability)", "confidence interval", "sample size"} & blocking
        if power_blocked and state["reserve"] and tried.count(ADD_ITEMS) < 3:
            available.append(ADD_ITEMS)

        if (
            "judge stability" in blocking
            and state["repeats"] < state["max_repeats"]
            and tried.count(ADD_REPEATS) < 2
        ):
            available.append(ADD_REPEATS)

        # Low agreement is an instrument problem, not a sample-size problem.
        # Adding items or repeats cannot fix judges who read the anchors
        # differently, so refinement is the only remedy offered here.
        if (
            "agreement level" in blocking
            and self.critic is not None
            and tried.count(REFINE_RUBRIC) < 2
        ):
            available.append(REFINE_RUBRIC)

        if (
            "anchor discrimination" in blocking
            and self.critic is not None
            and tried.count(REFINE_RUBRIC) < 2
        ):
            available.append(REFINE_RUBRIC)

        if self.auditor is not None and AUDIT_EVIDENCE not in tried:
            available.append(AUDIT_EVIDENCE)

        available.append(STOP)
        # Deduplicate while preserving order; refinement can be added twice above.
        seen: set[str] = set()
        return [a for a in available if not (a in seen or seen.add(a))]

    def _choose_action(
        self, state: ControllerState, available: list[str]
    ) -> tuple[str, str, str]:
        """Ask the model to plan; fall back to policy if it can't or won't."""
        if self.planner_client is not None:
            proposal = self._ask_planner(state, available)
            if proposal is not None:
                action, reason = proposal
                if action in available:
                    return action, reason, "model"
                return (
                    self._policy_action(available),
                    f"Planner proposed {action!r}, which is not currently applicable; "
                    "fell back to policy.",
                    "policy(invalid-proposal)",
                )
            return (
                self._policy_action(available),
                "Planner reply unusable; fell back to policy.",
                "policy(unparseable)",
            )

        return (
            self._policy_action(available),
            "No planner model configured; using deterministic policy.",
            "policy",
        )

    @staticmethod
    def _policy_action(available: list[str]) -> str:
        """
        Deterministic ordering when the planner is unavailable.

        Ordering reflects cost and dependency. Auditing evidence comes first
        because scoring items with nothing to score against contaminates every
        downstream number. Stability next, since an unstable judge caps every
        other statistic. Refinement before expansion, because adding items to
        a badly-worded rubric buys a tighter interval around a worse number.
        """
        for action in (AUDIT_EVIDENCE, ADD_REPEATS, REFINE_RUBRIC, ADD_ITEMS, STOP):
            if action in available:
                return action
        return STOP

    def _ask_planner(
        self, state: ControllerState, available: list[str]
    ) -> tuple[str, str] | None:
        """Query the planner model; None if the reply is unusable."""
        report = state["report"]
        findings = "\n".join(
            f"  - [{finding.severity.value}] {finding.check}: {finding.message}"
            for finding in report.findings
            if finding.severity.value in ("BLOCK", "WARN")
        )
        tried = ", ".join(state["tried"]) if state["tried"] else "nothing yet"

        prompt = (
            f"Iteration {state['iteration']} of {state['max_iterations']}.\n"
            f"Current panel: {len(state['items'])} items, {state['repeats']} repeats "
            f"per judge.\n"
            f"Items available in reserve: {len(state['reserve'])}\n"
            f"Actions already tried: {tried}\n\n"
            f"Gate decision: {report.decision.value}\n"
            f"Findings:\n{findings}\n\n"
            f"Actions currently applicable: {', '.join(available)}\n\n"
            "Choose one. Reply with JSON only."
        )

        response = self.planner_client.generate(PLANNER_SYSTEM_PROMPT, prompt)
        if not response.ok:
            return None

        cleaned = _strip_code_fences(response.text)
        for match in re.finditer(r"\{.*?\}", cleaned, re.DOTALL):
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict) or "action" not in payload:
                continue
            action = str(payload["action"]).strip().lower()
            if action in ALL_ACTIONS:
                reason = payload.get("reason") or "(no reason given)"
                return action, str(reason)
        return None
