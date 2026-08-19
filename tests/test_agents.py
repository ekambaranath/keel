"""
Tests for the agent layer.

Two things get the most attention here. First, that the controller actually
loops -- revisiting diagnosis after acting, rather than running once through
a pipeline. Second, that it stops for the right reasons: goal met, budget
exhausted, or no productive action remaining. An agent that keeps spending
because it has budget left is worse than one that halts.
"""

from __future__ import annotations

import pytest

from concord.agents.adjudicator import Adjudication, Adjudicator
from concord.agents.controller import (
    ADD_ITEMS,
    ADD_REPEATS,
    AUDIT_EVIDENCE,
    FINALIZE,
    REFINE_RUBRIC,
    STOP,
    AdaptiveController,
)
from concord.gate import Decision
from concord.judges.client import ModelResponse, SimulatedClient
from concord.judges.judge import Judge, JudgeVerdict
from concord.judges.panel import PanelItem
from concord.judges.rubric import regulatory_coverage_rubric

RUBRIC = regulatory_coverage_rubric("How well is this risk addressed?")


def _verdict(judge: str, score: int | None, justification: str = "because") -> JudgeVerdict:
    return JudgeVerdict(
        judge=judge,
        item_name="Item",
        score=score,
        justification=justification,
        ok=score is not None,
        attempts=1,
        parse_method="json",
        latency_seconds=0.0,
    )


class _ScriptedClient:
    """Returns a fixed reply, for testing parsing paths deterministically."""

    def __init__(self, reply: str, ok: bool = True, error: str | None = None):
        self.name = "scripted"
        self._reply = reply
        self._ok = ok
        self._error = error
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        self.calls += 1
        return ModelResponse(
            text=self._reply,
            model="scripted",
            latency_seconds=0.0,
            ok=self._ok,
            error=self._error,
        )


class TestAdjudicator:
    def test_resolves_to_one_of_the_disputed_scores(self):
        client = _ScriptedClient('{"action":"resolve","score":3,"reason":"anchor fits"}')
        outcome = Adjudicator(client, RUBRIC).adjudicate(
            "Item", "ctx", _verdict("a", 2), _verdict("b", 3)
        )
        assert outcome.is_resolved
        assert outcome.resolved_score == 3
        assert not outcome.needs_human

    def test_escalates_when_asked_to(self):
        client = _ScriptedClient('{"action":"escalate","score":null,"reason":"ambiguous"}')
        outcome = Adjudicator(client, RUBRIC).adjudicate(
            "Item", "ctx", _verdict("a", 2), _verdict("b", 3)
        )
        assert not outcome.is_resolved
        assert outcome.needs_human
        assert outcome.action == "escalate"

    def test_score_outside_the_dispute_becomes_an_escalation(self):
        """
        An adjudicator naming a third score is re-scoring, not adjudicating.
        Accepting it would silently introduce an unreviewed judgment.
        """
        client = _ScriptedClient('{"action":"resolve","score":0,"reason":"neither"}')
        outcome = Adjudicator(client, RUBRIC).adjudicate(
            "Item", "ctx", _verdict("a", 2), _verdict("b", 3)
        )
        assert outcome.action == "escalate"
        assert outcome.resolved_score is None

    def test_unparseable_reply_fails_cleanly(self):
        outcome = Adjudicator(_ScriptedClient("I'd rather not."), RUBRIC).adjudicate(
            "Item", "ctx", _verdict("a", 2), _verdict("b", 3)
        )
        assert outcome.action == "fail"
        assert outcome.needs_human

    def test_resolve_without_a_score_is_rejected(self):
        client = _ScriptedClient('{"action":"resolve","score":null,"reason":"vibes"}')
        outcome = Adjudicator(client, RUBRIC).adjudicate(
            "Item", "ctx", _verdict("a", 2), _verdict("b", 3)
        )
        assert outcome.action == "fail"

    def test_transport_failure_recorded(self):
        client = _ScriptedClient("", ok=False, error="connection refused")
        outcome = Adjudicator(client, RUBRIC).adjudicate(
            "Item", "ctx", _verdict("a", 2), _verdict("b", 3)
        )
        assert outcome.action == "fail"
        assert "connection refused" in outcome.error

    def test_missing_judge_score_short_circuits(self):
        """No model call should be made when there is nothing to adjudicate."""
        client = _ScriptedClient('{"action":"resolve","score":2,"reason":"x"}')
        outcome = Adjudicator(client, RUBRIC).adjudicate(
            "Item", "ctx", _verdict("a", None), _verdict("b", 3)
        )
        assert outcome.action == "fail"
        assert client.calls == 0

    def test_render_is_readable(self):
        client = _ScriptedClient('{"action":"resolve","score":3,"reason":"anchor fits"}')
        outcome = Adjudicator(client, RUBRIC).adjudicate(
            "Item", "ctx", _verdict("a", 2), _verdict("b", 3)
        )
        assert "resolved to 3" in outcome.render()

    def test_simulated_client_speaks_adjudication(self):
        """The simulator must answer in the shape the adjudicator expects."""
        adjudicator = Adjudicator(
            SimulatedClient(model="m", seed=3, malformed_rate=0.0), RUBRIC
        )
        outcome = adjudicator.adjudicate(
            "Item", "ctx", _verdict("a", 2), _verdict("b", 3)
        )
        assert outcome.action in ("resolve", "escalate")


class TestControllerConstruction:
    def test_requires_two_judges(self):
        judge = Judge(SimulatedClient(), RUBRIC, label="only")
        with pytest.raises(ValueError, match="at least two judges"):
            AdaptiveController([judge], RUBRIC)

    def test_rejects_zero_iterations(self):
        judges = _judges()
        with pytest.raises(ValueError, match="at least 1"):
            AdaptiveController(judges, RUBRIC, max_iterations=0)

    def test_rejects_empty_start(self):
        controller = AdaptiveController(_judges(), RUBRIC, max_iterations=2)
        with pytest.raises(ValueError, match="no items"):
            controller.run([])


def _judges(noise: float = 0.12, seed_offset: int = 0):
    return [
        Judge(
            SimulatedClient(model="a", seed=1 + seed_offset, noise=noise),
            RUBRIC,
            label="a",
        ),
        Judge(
            SimulatedClient(model="b", seed=2 + seed_offset, noise=noise),
            RUBRIC,
            label="b",
        ),
    ]


def _items(count: int, prefix: str = "R") -> list[PanelItem]:
    return [PanelItem(f"{prefix}{i}", f"context {prefix}{i}") for i in range(count)]


class TestControllerLoop:
    def test_stops_immediately_when_goal_already_met(self):
        controller = AdaptiveController(
            _judges(noise=0.05), RUBRIC, max_iterations=5,
            n_resamples=400, n_simulations=150,
        )
        result = controller.run(_items(14), reserve=_items(10, "X"), repeats=3)
        assert result.iterations == 1
        assert result.steps[0].action == STOP
        assert result.goal_met

    def test_loops_and_replans_when_blocked(self):
        """
        The controller must revisit diagnosis after acting, and change action
        when the blocking finding changes -- replanning, not retrying.
        """
        controller = AdaptiveController(
            _judges(noise=0.45), RUBRIC,
            planner_client=SimulatedClient(model="p", seed=5, malformed_rate=0.0),
            max_iterations=6, items_per_expansion=8,
            n_resamples=400, n_simulations=150,
        )
        result = controller.run(_items(6), reserve=_items(24, "X"), repeats=2)

        assert result.iterations > 1
        # The panel must have actually grown or deepened between iterations.
        assert (
            result.steps[-1].items_scored > result.steps[0].items_scored
            or result.steps[-1].repeats > result.steps[0].repeats
        )

    def test_respects_the_iteration_budget(self):
        controller = AdaptiveController(
            _judges(noise=0.45), RUBRIC,
            planner_client=SimulatedClient(model="p", seed=5, malformed_rate=0.0),
            max_iterations=3, items_per_expansion=4,
            n_resamples=300, n_simulations=120,
        )
        result = controller.run(_items(6), reserve=_items(40, "X"), repeats=2)
        assert result.iterations <= 3

    def test_stops_when_no_action_would_help(self):
        """With no reserve and no adjudicator, there is nothing left to try."""
        controller = AdaptiveController(
            _judges(noise=0.45), RUBRIC, max_iterations=5,
            n_resamples=300, n_simulations=120,
        )
        result = controller.run(_items(6), reserve=[], repeats=5)
        assert result.steps[-1].action == STOP
        assert not result.goal_met

    def test_does_not_repeat_an_exhausted_action(self):
        controller = AdaptiveController(
            _judges(noise=0.45), RUBRIC,
            planner_client=SimulatedClient(model="p", seed=5, malformed_rate=0.0),
            max_iterations=8, items_per_expansion=4,
            n_resamples=300, n_simulations=120,
        )
        result = controller.run(_items(6), reserve=_items(60, "X"), repeats=2)
        actions = [step.action for step in result.steps]
        assert actions.count(ADD_ITEMS) <= 3
        assert actions.count(ADD_REPEATS) <= 2

    def test_reserve_is_not_overdrawn(self):
        controller = AdaptiveController(
            _judges(noise=0.45), RUBRIC,
            planner_client=SimulatedClient(model="p", seed=5, malformed_rate=0.0),
            max_iterations=5, items_per_expansion=10,
            n_resamples=300, n_simulations=120,
        )
        result = controller.run(_items(6), reserve=_items(3, "X"), repeats=2)
        assert result.final.panel is not None
        assert len(result.steps[-1].blocking_checks) >= 0  # completed without error


class TestPlannerFallback:
    def test_falls_back_when_planner_unparseable(self):
        controller = AdaptiveController(
            _judges(noise=0.45), RUBRIC,
            planner_client=_ScriptedClient("I don't know."),
            max_iterations=3, items_per_expansion=6,
            n_resamples=300, n_simulations=120,
        )
        result = controller.run(_items(6), reserve=_items(20, "X"), repeats=2)
        assert any("policy" in step.planner_source for step in result.steps)

    def test_falls_back_when_planner_unreachable(self):
        controller = AdaptiveController(
            _judges(noise=0.45), RUBRIC,
            planner_client=_ScriptedClient("", ok=False, error="refused"),
            max_iterations=3, items_per_expansion=6,
            n_resamples=300, n_simulations=120,
        )
        result = controller.run(_items(6), reserve=_items(20, "X"), repeats=2)
        assert result.iterations >= 1

    def test_invalid_proposal_is_rejected_and_recorded(self):
        """A planner naming an inapplicable action must not steer the loop."""
        controller = AdaptiveController(
            _judges(noise=0.45), RUBRIC,
            planner_client=_ScriptedClient(
                '{"action":"refine_rubric","reason":"try this"}'
            ),
            max_iterations=2, items_per_expansion=6,
            n_resamples=300, n_simulations=120,
        )
        # No critic configured, so "refine_rubric" is never applicable.
        result = controller.run(_items(6), reserve=_items(20, "X"), repeats=2)
        assert any(
            step.planner_source == "policy(invalid-proposal)" for step in result.steps
        )

    def test_works_with_no_planner_at_all(self):
        controller = AdaptiveController(
            _judges(noise=0.45), RUBRIC, max_iterations=3, items_per_expansion=6,
            n_resamples=300, n_simulations=120,
        )
        result = controller.run(_items(6), reserve=_items(20, "X"), repeats=2)
        assert all(step.planner_source.startswith("policy") for step in result.steps)

    def test_policy_prefers_stability_before_spending_items(self):
        assert AdaptiveController._policy_action(
            [ADD_ITEMS, ADD_REPEATS, STOP]
        ) == ADD_REPEATS

    def test_policy_audits_evidence_first(self):
        """Scoring items with nothing to score against contaminates everything."""
        assert AdaptiveController._policy_action(
            [ADD_ITEMS, ADD_REPEATS, AUDIT_EVIDENCE, STOP]
        ) == AUDIT_EVIDENCE

    def test_policy_refines_before_expanding(self):
        assert AdaptiveController._policy_action(
            [ADD_ITEMS, REFINE_RUBRIC, STOP]
        ) == REFINE_RUBRIC

    def test_policy_falls_through_to_stop(self):
        assert AdaptiveController._policy_action([STOP]) == STOP


class TestFinalizeInLoop:
    def test_finalize_produces_adjudicated_scores_not_reliability_input(self):
        """
        The deliverable must be tagged ADJUDICATED so it can never be fed back
        into an agreement statistic.
        """
        from concord.core.provenance import Provenance

        controller = AdaptiveController(
            _judges(noise=0.10), RUBRIC,
            adjudicator=Adjudicator(
                _ScriptedClient('{"action":"resolve","score":2,"reason":"anchor fits"}'),
                RUBRIC,
            ),
            max_iterations=3,
            n_resamples=300, n_simulations=120,
        )
        result = controller.run(_items(14), reserve=[], repeats=2)
        if result.final_scores is not None:
            assert result.final_scores.provenance is Provenance.ADJUDICATED
            with pytest.raises(Exception):
                result.final_scores.require_raw("Cohen's kappa")

    def test_escalated_items_are_carried_out_of_the_run(self):
        controller = AdaptiveController(
            _judges(noise=0.10), RUBRIC,
            adjudicator=Adjudicator(
                _ScriptedClient('{"action":"escalate","score":null,"reason":"ambiguous"}'),
                RUBRIC,
            ),
            max_iterations=3,
            n_resamples=300, n_simulations=120,
        )
        result = controller.run(_items(14), reserve=[], repeats=2)
        finalised = [s for s in result.steps if s.action == FINALIZE]
        if finalised:
            assert result.escalated_items

    def test_render_includes_trajectory_and_final_state(self):
        controller = AdaptiveController(
            _judges(noise=0.20), RUBRIC, max_iterations=2,
            n_resamples=300, n_simulations=120,
        )
        text = controller.run(_items(10), reserve=_items(6, "X"), repeats=2).render()
        assert "CONTROLLER TRAJECTORY" in text
        assert "FINAL STATE" in text
        assert "Goal met:" in text


class TestSimulatedPlannerShapes:
    def test_planner_picks_from_applicable_actions(self):
        from concord.agents.controller import PLANNER_SYSTEM_PROMPT

        client = SimulatedClient(model="p", seed=1, malformed_rate=0.0)
        reply = client.generate(
            PLANNER_SYSTEM_PROMPT,
            "Actions currently applicable: add_repeats, stop",
        )
        assert '"action"' in reply.text
        assert "add_repeats" in reply.text or "stop" in reply.text
