"""
Tests for the reliability gate and the study replication pipeline.

The gate's contract is that it withholds a headline number whenever the
evidence beneath it is inadequate. These tests pin that behaviour in both
directions: it must block when it should, and it must *not* block when the
evidence is genuinely good, or it would be useless.
"""

from __future__ import annotations

import numpy as np
import pytest

from concord import gate
from concord.gate import Decision, GateThresholds, Severity
from concord.metrics.agreement import AgreementResult, analyze_pair
from concord.metrics.decomposition import decompose
from concord.metrics.power import analyze_power
from concord.metrics.selfpreference import probe_paired
from concord.metrics.stability import analyze_stability
from concord.studies.registry import (
    available_studies,
    load_study,
    verify_replication,
)

GPT4_RATINGS = [2, 2, 1, 1, 2, 1, 2, 2, 3]
ANTHROPIC_RATINGS = [2, 3, 1, 2, 2, 2, 2, 2, 3]


def _strong_ratings(n: int = 60) -> tuple[list[int], list[int]]:
    """A well-powered, high-agreement pair that should clear every check."""
    rng = np.random.default_rng(21)
    first = rng.integers(1, 5, n).tolist()
    second = []
    for value in first:
        # Agree most of the time, drift by one level occasionally.
        if rng.random() < 0.9:
            second.append(value)
        else:
            second.append(int(np.clip(value + rng.choice([-1, 1]), 1, 4)))
    return first, second


class TestScaleStatisticCheck:
    def test_ordinal_with_unweighted_blocks(self):
        result = AgreementResult(
            statistic="Cohen's kappa (unweighted)",
            value=0.7,
            n_items=30,
            n_raters=2,
            scale_type="ordinal",
            weights="none",
        )
        assert gate._check_scale_statistic_match(result).severity is Severity.BLOCK

    def test_nominal_with_weighted_blocks(self):
        result = AgreementResult(
            statistic="Quadratic-weighted Cohen's kappa",
            value=0.7,
            n_items=30,
            n_raters=2,
            scale_type="nominal",
            weights="quadratic",
        )
        assert gate._check_scale_statistic_match(result).severity is Severity.BLOCK

    def test_matched_pairs_pass(self):
        for scale, weights in [("ordinal", "quadratic"), ("nominal", "none")]:
            result = AgreementResult(
                statistic="s",
                value=0.7,
                n_items=30,
                n_raters=2,
                scale_type=scale,  # type: ignore[arg-type]
                weights=weights,  # type: ignore[arg-type]
            )
            assert gate._check_scale_statistic_match(result).severity is Severity.PASS

    def test_does_not_string_match_display_name(self):
        """'unweighted' contains 'weighted'; the check must use the field."""
        result = analyze_pair(GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="nominal")
        assert gate._check_scale_statistic_match(result).severity is Severity.PASS


class TestGateDecisions:
    def test_blocks_on_published_study_configuration(self):
        agreement = analyze_pair(
            GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="ordinal", n_resamples=2000
        )
        power = analyze_power(GPT4_RATINGS, ANTHROPIC_RATINGS, n_simulations=500)
        report = gate.evaluate(agreement, power)
        assert report.decision is Decision.BLOCK
        assert not report.may_report_headline
        assert report.headline_value is None
        assert report.suppressed_value == pytest.approx(0.597, abs=0.001)

    def test_passes_on_strong_evidence(self):
        """The gate must be capable of passing, or it is just an alarm."""
        first, second = _strong_ratings()
        agreement = analyze_pair(
            first, second, scale_type="ordinal", n_resamples=2000
        )
        power = analyze_power(first, second, n_simulations=500)
        retest = [[float(v), float(v)] for v in first]
        stability = analyze_stability(retest)
        report = gate.evaluate(agreement, power, stability=stability)
        assert report.decision is not Decision.BLOCK
        assert report.may_report_headline
        assert report.headline_value is not None

    def test_missing_evidence_warns_rather_than_passes(self):
        first, second = _strong_ratings()
        agreement = analyze_pair(first, second, scale_type="ordinal", n_resamples=1000)
        report = gate.evaluate(agreement)
        checks = {f.check for f in report.findings if f.severity is Severity.WARN}
        assert "power" in checks
        assert "stability" in checks

    def test_blocks_on_unstable_judge(self):
        first, second = _strong_ratings()
        agreement = analyze_pair(first, second, scale_type="ordinal", n_resamples=1000)
        rng = np.random.default_rng(9)
        unstable = [
            [float(rng.integers(1, 5)), float(rng.integers(1, 5))] for _ in range(30)
        ]
        report = gate.evaluate(agreement, stability=analyze_stability(unstable))
        assert report.decision is Decision.BLOCK
        assert any(f.check == "judge stability" for f in report.blocking_findings)

    def test_blocks_on_detected_self_preference(self):
        first, second = _strong_ratings()
        agreement = analyze_pair(first, second, scale_type="ordinal", n_resamples=1000)
        preference = probe_paired(
            [4, 4, 3, 4, 5, 4, 3, 4, 4, 5, 4, 3],
            [3, 3, 2, 3, 4, 2, 2, 3, 3, 4, 3, 2],
            "Judge",
            "family",
        )
        report = gate.evaluate(agreement, self_preference=preference)
        assert report.decision is Decision.BLOCK
        assert any(f.check == "self-preference" for f in report.blocking_findings)

    def test_blocks_below_hard_item_floor(self):
        agreement = analyze_pair([1, 2, 3], [1, 2, 2], scale_type="ordinal", n_resamples=500)
        report = gate.evaluate(agreement)
        assert report.decision is Decision.BLOCK
        assert any(f.check == "sample size" for f in report.blocking_findings)

    def test_thresholds_are_configurable(self):
        agreement = analyze_pair(
            GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="ordinal", n_resamples=1000
        )
        permissive = GateThresholds(
            minimum_items=5,
            minimum_items_hard=3,
            block_on_ci_including_chance=False,
        )
        report = gate.evaluate(agreement, thresholds=permissive)
        assert not any(f.check == "confidence interval" for f in report.blocking_findings)

    def test_degenerate_agreement_blocks(self):
        agreement = analyze_pair([1] * 12, [1] * 12, scale_type="nominal")
        report = gate.evaluate(agreement)
        assert report.decision is Decision.BLOCK

    def test_report_renders_without_error(self):
        agreement = analyze_pair(
            GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="ordinal", n_resamples=500
        )
        structure = decompose(GPT4_RATINGS, ANTHROPIC_RATINGS)
        text = gate.evaluate(agreement, decomposition=structure).render()
        assert "GATE DECISION" in text
        assert "withheld" in text


class TestDecompositionCheck:
    def test_unestablished_offset_is_observation_not_finding(self):
        structure = decompose(GPT4_RATINGS, ANTHROPIC_RATINGS, "GPT-4", "Anthropic")
        finding = gate._check_decomposition(structure)
        assert finding is not None
        assert finding.severity is Severity.PASS
        assert "not statistically established" in finding.message

    def test_established_offset_warns(self):
        base = [1, 2, 1, 2, 1, 2, 3, 1, 2, 3]
        structure = decompose(base, [v + 1 for v in base])
        finding = gate._check_decomposition(structure)
        assert finding is not None
        assert finding.severity is Severity.WARN
        assert "calibration offset" in finding.message

    def test_no_discordance_yields_no_finding(self):
        assert gate._check_decomposition(decompose([1, 2, 3], [1, 2, 3])) is None


class TestStudyRegistry:
    def test_study_is_bundled(self):
        assert "jonnala_ijban_2025" in available_studies()

    def test_replication_is_exact(self):
        study = load_study("jonnala_ijban_2025")
        checks = verify_replication(study)
        assert checks, "expected at least one replication check"
        for check in checks:
            assert check.matches, (
                f"{check.name}: published {check.published}, computed {check.computed}"
            )

    def test_transcribed_ratings_match_fixtures(self):
        study = load_study("jonnala_ijban_2025")
        assert study.ratings("gpt4") == GPT4_RATINGS
        assert study.ratings("anthropic") == ANTHROPIC_RATINGS

    def test_metadata_is_populated(self):
        study = load_study("jonnala_ijban_2025")
        assert study.year == 2025
        assert "Jonnala" in study.citation
        assert len(study.item_names) == 9
        assert study.measurement_level == "ordinal"

    def test_unknown_study_raises_with_guidance(self):
        with pytest.raises(FileNotFoundError, match="Available"):
            load_study("does_not_exist")

    def test_unknown_rater_raises_with_guidance(self):
        study = load_study("jonnala_ijban_2025")
        with pytest.raises(KeyError, match="Available"):
            study.ratings("gemini")


class TestCommandLine:
    def test_replicate_command_succeeds(self, capsys):
        from concord.cli import main

        exit_code = main(
            ["replicate", "jonnala_ijban_2025", "--resamples", "300", "--simulations", "200"]
        )
        captured = capsys.readouterr().out
        assert exit_code == 0
        assert "MATCH" in captured
        assert "GATE DECISION" in captured

    def test_studies_command_succeeds(self, capsys):
        from concord.cli import main

        assert main(["studies"]) == 0
        assert "jonnala_ijban_2025" in capsys.readouterr().out

    def test_analyze_command_on_temp_file(self, tmp_path, capsys):
        import json

        from concord.cli import main

        path = tmp_path / "ratings.json"
        path.write_text(
            json.dumps(
                {
                    "rater_a": GPT4_RATINGS,
                    "rater_b": ANTHROPIC_RATINGS,
                    "scale_type": "ordinal",
                }
            )
        )
        exit_code = main(
            ["analyze", str(path), "--resamples", "300", "--simulations", "200"]
        )
        assert exit_code == 2  # blocked, by design
        assert "GATE DECISION" in capsys.readouterr().out

    def test_analyze_missing_file_errors_cleanly(self, capsys):
        from concord.cli import main

        assert main(["analyze", "/nonexistent/path.json"]) == 1
        assert "no such file" in capsys.readouterr().err

    def test_analyze_malformed_json_errors_cleanly(self, tmp_path, capsys):
        from concord.cli import main

        path = tmp_path / "bad.json"
        path.write_text("{not json")
        assert main(["analyze", str(path)]) == 1
        assert "not valid JSON" in capsys.readouterr().err

    def test_analyze_missing_key_errors_cleanly(self, tmp_path, capsys):
        import json

        from concord.cli import main

        path = tmp_path / "partial.json"
        path.write_text(json.dumps({"rater_a": [1, 2, 3]}))
        assert main(["analyze", str(path)]) == 1
        assert "rater_b" in capsys.readouterr().err
