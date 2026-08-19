"""
Tests for the judge orchestration layer.

The emphasis is on the failure paths, because those are what separate a
harness that works in a demo from one that works against a real model.
Models return prose when asked for JSON, wrap answers in code fences, score
outside the rubric, and occasionally refuse. Each of those has a test here.
"""

from __future__ import annotations

import pytest

from concord.gate import Decision, Severity
from concord.judges.client import ModelResponse, SimulatedClient, build_client
from concord.judges.judge import Judge
from concord.judges.panel import Panel, PanelItem
from concord.judges.rubric import (
    Rubric,
    RubricLevel,
    build_prompt,
    build_repair_prompt,
    parse_response,
    regulatory_coverage_rubric,
)
from concord.pipeline import run_pipeline

RUBRIC = regulatory_coverage_rubric("How well is this risk addressed?")


def _items(count: int = 14) -> list[PanelItem]:
    return [
        PanelItem(f"Risk {index}", f"Provisions relevant to risk {index}.")
        for index in range(count)
    ]


class TestRubric:
    def test_levels_are_sorted(self):
        rubric = Rubric(
            name="r",
            criterion="c",
            levels=[RubricLevel(3, "high"), RubricLevel(1, "low"), RubricLevel(2, "mid")],
        )
        assert rubric.valid_scores == [1, 2, 3]

    def test_range_properties(self):
        assert RUBRIC.minimum == 0
        assert RUBRIC.maximum == 4

    def test_rejects_too_few_levels(self):
        with pytest.raises(ValueError, match="at least two levels"):
            Rubric(name="r", criterion="c", levels=[RubricLevel(1, "only")])

    def test_rejects_duplicate_scores(self):
        with pytest.raises(ValueError, match="distinct scores"):
            Rubric(
                name="r",
                criterion="c",
                levels=[RubricLevel(1, "a"), RubricLevel(1, "b")],
            )

    def test_from_dict_roundtrip(self):
        rubric = Rubric.from_dict(
            {
                "name": "custom",
                "criterion": "test",
                "levels": [{"score": 0, "anchor": "no"}, {"score": 1, "anchor": "yes"}],
            }
        )
        assert rubric.valid_scores == [0, 1]

    def test_prompt_contains_anchors_and_item(self):
        prompt = build_prompt(RUBRIC, "Fairness", "Some evidence.")
        assert "Fairness" in prompt
        assert "Some evidence." in prompt
        assert "0 =" in prompt and "4 =" in prompt

    def test_repair_prompt_restates_the_item(self):
        """
        Guards a real bug: a repair prompt that omits the item asks the model
        to score something it can no longer see.
        """
        prompt = build_repair_prompt(RUBRIC, "Fairness", "Some evidence.", "waffle")
        assert "Fairness" in prompt
        assert "Some evidence." in prompt
        assert "waffle" in prompt


class TestParsing:
    @pytest.mark.parametrize(
        "text,expected,method",
        [
            ('{"score": 3, "justification": "ok"}', 3, "json"),
            ('```json\n{"score": 2, "justification": "x"}\n```', 2, "json"),
            ('Sure!\n\n{"score": 4, "justification": "y"}', 4, "json"),
            ("Rating: 1", 1, "labelled"),
            ("Score = 0", 0, "labelled"),
            ("I would say 2 out of the anchors given.", 2, "bare_integer"),
        ],
    )
    def test_successful_parses(self, text, expected, method):
        parsed = parse_response(text, RUBRIC)
        assert parsed.ok
        assert parsed.score == expected
        assert parsed.method == method

    def test_refusal_fails_cleanly(self):
        parsed = parse_response("This is nuanced and I cannot score it.", RUBRIC)
        assert not parsed.ok
        assert parsed.score is None

    def test_out_of_range_score_rejected(self):
        parsed = parse_response('{"score": 9}', RUBRIC)
        assert not parsed.ok
        assert "outside the rubric range" in parsed.error

    def test_empty_response_fails(self):
        parsed = parse_response("", RUBRIC)
        assert not parsed.ok
        assert parsed.error == "Empty response."

    def test_ambiguous_multiple_scores_rejected(self):
        """Two plausible numbers in prose is not a score; guessing would be worse."""
        parsed = parse_response("Could be a 1 or maybe a 3 depending on reading.", RUBRIC)
        assert not parsed.ok
        assert parsed.method == "ambiguous"

    def test_justification_captured_when_present(self):
        parsed = parse_response('{"score": 2, "justification": "because"}', RUBRIC)
        assert parsed.justification == "because"


class TestSimulatedClient:
    def test_deterministic(self):
        client = SimulatedClient(model="m", seed=1)
        first = client.generate("sys", "prompt about fairness")
        second = client.generate("sys", "prompt about fairness")
        assert first.text == second.text

    def test_different_items_differ(self):
        client = SimulatedClient(model="m", seed=1, malformed_rate=0.0)
        scores = {
            parse_response(
                client.generate("sys", build_prompt(RUBRIC, f"Item {i}", "ctx")).text,
                RUBRIC,
            ).score
            for i in range(20)
        }
        assert len(scores) > 1

    def test_repeat_markers_do_not_change_base_score(self):
        """
        Repeats must mostly reproduce, or test-retest stability is zero by
        construction rather than by measurement.
        """
        client = SimulatedClient(model="m", seed=1, noise=0.0, malformed_rate=0.0)
        base = build_prompt(RUBRIC, "Fairness", "Evidence.")
        with_marker = build_prompt(RUBRIC, "Fairness", "Evidence.\n[run 2]")
        assert (
            parse_response(client.generate("s", base).text, RUBRIC).score
            == parse_response(client.generate("s", with_marker).text, RUBRIC).score
        )

    def test_leniency_shifts_scores_upward(self):
        strict = SimulatedClient(model="m", seed=1, leniency=0, malformed_rate=0.0)
        lenient = SimulatedClient(model="m", seed=1, leniency=1, malformed_rate=0.0)
        prompts = [build_prompt(RUBRIC, f"Item {i}", "ctx") for i in range(20)]

        def mean(client):
            values = [
                parse_response(client.generate("s", p).text, RUBRIC).score
                for p in prompts
            ]
            usable = [v for v in values if v is not None]
            return sum(usable) / len(usable)

        assert mean(lenient) > mean(strict)

    def test_health_check_always_passes(self):
        ok, _ = SimulatedClient().health_check()
        assert ok

    def test_build_client_dispatch(self):
        assert isinstance(build_client("simulated"), SimulatedClient)

    def test_build_client_rejects_unknown_backend(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            build_client("openai")


class TestJudge:
    def test_scores_an_item(self):
        judge = Judge(SimulatedClient(model="m", seed=1, malformed_rate=0.0), RUBRIC)
        verdict = judge.score_item("Fairness", "Evidence.")
        assert verdict.ok
        assert verdict.score in RUBRIC.valid_scores
        assert verdict.attempts == 1

    def test_repairs_malformed_output(self):
        """Every reply is unparseable, so the repair path must be exercised."""
        judge = Judge(
            SimulatedClient(model="m", seed=1, malformed_rate=1.0),
            RUBRIC,
            max_attempts=3,
        )
        verdict = judge.score_item("Fairness", "Evidence.")
        assert verdict.attempts == 3
        assert not verdict.ok

    def test_failure_is_recorded_not_raised(self):
        judge = Judge(SimulatedClient(model="m", malformed_rate=1.0), RUBRIC)
        verdict = judge.score_item("Fairness", "Evidence.")
        assert verdict.ok is False
        assert verdict.score is None

    def test_transport_failure_is_recorded(self):
        class BrokenClient:
            name = "broken"

            def generate(self, system_prompt, user_prompt):
                return ModelResponse(
                    text="", model="broken", latency_seconds=0.0,
                    ok=False, error="connection refused",
                )

        verdict = Judge(BrokenClient(), RUBRIC).score_item("Fairness", "Evidence.")
        assert not verdict.ok
        assert "connection refused" in verdict.error

    def test_rejects_zero_attempts(self):
        with pytest.raises(ValueError, match="at least 1"):
            Judge(SimulatedClient(), RUBRIC, max_attempts=0)

    def test_label_defaults_to_model_name(self):
        assert Judge(SimulatedClient(model="granite"), RUBRIC).label == "granite"


class TestPanel:
    def test_runs_all_combinations(self):
        judges = [
            Judge(SimulatedClient(model="a", seed=1), RUBRIC, label="a"),
            Judge(SimulatedClient(model="b", seed=2), RUBRIC, label="b"),
        ]
        result = Panel(judges, RUBRIC).run(_items(6), repeats=2)
        assert result.total_calls == 2 * 6 * 2
        for label in ("a", "b"):
            for item in result.item_names:
                assert len(result.verdicts[label][item]) == 2

    def test_rejects_duplicate_judge_labels(self):
        judges = [
            Judge(SimulatedClient(model="same"), RUBRIC),
            Judge(SimulatedClient(model="same"), RUBRIC),
        ]
        with pytest.raises(ValueError, match="unique"):
            Panel(judges, RUBRIC)

    def test_rejects_empty_panel(self):
        with pytest.raises(ValueError, match="at least one judge"):
            Panel([], RUBRIC)

    def test_rejects_empty_item_list(self):
        judge = Judge(SimulatedClient(), RUBRIC, label="a")
        with pytest.raises(ValueError, match="no items"):
            Panel([judge], RUBRIC).run([])

    def test_complete_pairs_excludes_failures(self):
        judges = [
            Judge(SimulatedClient(model="a", seed=1, malformed_rate=0.5), RUBRIC, label="a"),
            Judge(SimulatedClient(model="b", seed=2, malformed_rate=0.0), RUBRIC, label="b"),
        ]
        result = Panel(judges, RUBRIC).run(_items(20), repeats=1)
        first, second, kept = result.complete_pairs("a", "b")
        assert len(first) == len(second) == len(kept)
        assert len(kept) <= len(result.item_names)
        assert all(value is not None for value in first + second)

    def test_failure_rate_is_reported(self):
        judge = Judge(SimulatedClient(model="a", malformed_rate=1.0), RUBRIC, label="a")
        result = Panel([judge], RUBRIC).run(_items(5), repeats=1)
        assert result.failure_rate == 1.0
        assert result.failure_count == 5

    def test_retest_matrix_shape(self):
        judge = Judge(
            SimulatedClient(model="a", seed=1, malformed_rate=0.0), RUBRIC, label="a"
        )
        result = Panel([judge], RUBRIC).run(_items(8), repeats=3)
        matrix = result.retest_matrix("a")
        assert all(len(row) == 3 for row in matrix)

    def test_retest_requires_multiple_repeats(self):
        judge = Judge(SimulatedClient(), RUBRIC, label="a")
        result = Panel([judge], RUBRIC).run(_items(4), repeats=1)
        with pytest.raises(ValueError, match="at least 2 repeats"):
            result.retest_matrix("a")

    def test_unknown_judge_lookup_is_guided(self):
        judge = Judge(SimulatedClient(), RUBRIC, label="a")
        result = Panel([judge], RUBRIC).run(_items(3), repeats=1)
        with pytest.raises(KeyError, match="Available"):
            result.scores("nonexistent")

    def test_concurrency_preserves_item_order(self):
        judge = Judge(
            SimulatedClient(model="a", seed=1, malformed_rate=0.0), RUBRIC, label="a"
        )
        items = _items(12)
        serial = Panel([judge], RUBRIC, max_workers=1).run(items, repeats=1)
        parallel = Panel([judge], RUBRIC, max_workers=8).run(items, repeats=1)
        assert serial.item_names == parallel.item_names
        assert serial.scores("a") == parallel.scores("a")


class TestPipeline:
    def test_end_to_end_produces_a_gate_decision(self):
        judges = [
            Judge(SimulatedClient(model="a", seed=1, noise=0.08), RUBRIC, label="a"),
            Judge(SimulatedClient(model="b", seed=2, noise=0.08), RUBRIC, label="b"),
        ]
        result = run_pipeline(
            judges, RUBRIC, _items(14), repeats=3,
            n_resamples=600, n_simulations=200,
        )
        assert result.report is not None
        assert result.report.decision in tuple(Decision)
        assert result.agreement is not None
        assert result.stability is not None

    def test_requires_two_judges(self):
        judge = Judge(SimulatedClient(), RUBRIC, label="only")
        with pytest.raises(ValueError, match="at least two judges"):
            run_pipeline([judge], RUBRIC, _items(5))

    def test_failure_rate_reaches_the_gate(self):
        """A panel that mostly fails must not yield a quietly-reported metric."""
        judges = [
            Judge(SimulatedClient(model="a", seed=1, malformed_rate=0.6), RUBRIC, label="a"),
            Judge(SimulatedClient(model="b", seed=2, malformed_rate=0.6), RUBRIC, label="b"),
        ]
        result = run_pipeline(
            judges, RUBRIC, _items(30), repeats=1,
            n_resamples=400, n_simulations=150,
        )
        assert result.panel.failure_rate > 0.25
        assert result.report.decision is Decision.BLOCK
        assert any(
            finding.check == "judge failure rate"
            for finding in result.report.blocking_findings
        )

    def test_render_is_complete(self):
        judges = [
            Judge(SimulatedClient(model="a", seed=1), RUBRIC, label="a"),
            Judge(SimulatedClient(model="b", seed=2), RUBRIC, label="b"),
        ]
        text = run_pipeline(
            judges, RUBRIC, _items(12), repeats=2,
            n_resamples=400, n_simulations=150,
        ).render()
        assert "PANEL" in text
        assert "RELIABILITY GATE" in text
        assert "GATE DECISION" in text

    def test_repeats_one_notes_missing_stability(self):
        judges = [
            Judge(SimulatedClient(model="a", seed=1), RUBRIC, label="a"),
            Judge(SimulatedClient(model="b", seed=2), RUBRIC, label="b"),
        ]
        result = run_pipeline(
            judges, RUBRIC, _items(12), repeats=1,
            n_resamples=400, n_simulations=150,
        )
        assert result.stability is None
        assert any("self-consistency was not measured" in n for n in result.notes)


class TestFailureRateGate:
    def test_high_failure_rate_blocks(self):
        from concord import gate

        finding = gate._check_failure_rate(0.40, gate.GateThresholds())
        assert finding.severity is Severity.BLOCK

    def test_moderate_failure_rate_warns(self):
        from concord import gate

        finding = gate._check_failure_rate(0.15, gate.GateThresholds())
        assert finding.severity is Severity.WARN

    def test_low_failure_rate_passes(self):
        from concord import gate

        finding = gate._check_failure_rate(0.02, gate.GateThresholds())
        assert finding.severity is Severity.PASS
