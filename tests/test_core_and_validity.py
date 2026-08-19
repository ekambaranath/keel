"""
Tests for the invariants and validity layer.

The provenance tests matter most. Both invariants exist because violating
them produces a number that looks right and is not — reliability computed on
reconciled scores, or agreement pooled across two different rubrics. If
these guards regress, nothing downstream will complain.
"""

from __future__ import annotations

import pytest

from concord.agents.evidence_auditor import (
    AuditReport,
    EvidenceAuditor,
    EvidenceRuling,
    Sufficiency,
)
from concord.agents.rubric_critic import RubricCritic
from concord.core.provenance import (
    CircularityError,
    InstrumentMismatchError,
    Provenance,
    RubricVersion,
    ScoreSet,
    fingerprint_rubric,
    require_same_instrument,
)
from concord.judges.client import ModelResponse
from concord.judges.panel import PanelItem
from concord.judges.rubric import Rubric, RubricLevel, regulatory_coverage_rubric
from concord.metrics.validity import (
    analyze_discrimination,
    analyze_position_invariance,
)

RUBRIC = regulatory_coverage_rubric("How well is this risk addressed?")

# Published in Jonnala, Parida & Thomas (2025), IJBAN 12(1), Table 1.
GPT4_RATINGS = [2, 2, 1, 1, 2, 1, 2, 2, 3]
ANTHROPIC_RATINGS = [2, 3, 1, 2, 2, 2, 2, 2, 3]


class _Scripted:
    def __init__(self, reply: str, ok: bool = True, error: str | None = None):
        self.name = "scripted"
        self._reply, self._ok, self._error = reply, ok, error
        self.calls = 0

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        self.calls += 1
        return ModelResponse(
            text=self._reply, model="scripted", latency_seconds=0.0,
            ok=self._ok, error=self._error,
        )


class TestFingerprint:
    def test_same_anchors_same_fingerprint(self):
        assert fingerprint_rubric(RUBRIC) == fingerprint_rubric(
            regulatory_coverage_rubric("How well is this risk addressed?")
        )

    def test_changed_anchor_changes_fingerprint(self):
        altered = Rubric(
            name=RUBRIC.name,
            criterion=RUBRIC.criterion,
            levels=[
                RubricLevel(level.score, "REWRITTEN" if level.score == 2 else level.anchor)
                for level in RUBRIC.levels
            ],
        )
        assert fingerprint_rubric(altered) != fingerprint_rubric(RUBRIC)

    def test_changed_criterion_changes_fingerprint(self):
        assert fingerprint_rubric(
            regulatory_coverage_rubric("A different question entirely?")
        ) != fingerprint_rubric(RUBRIC)

    def test_rename_does_not_change_fingerprint(self):
        """A rubric's name is not part of how it scores."""
        renamed = Rubric(name="other", criterion=RUBRIC.criterion, levels=RUBRIC.levels)
        assert fingerprint_rubric(renamed) == fingerprint_rubric(RUBRIC)


class TestRubricVersion:
    def test_revision_links_to_parent(self):
        v1 = RubricVersion(rubric=RUBRIC)
        revised = Rubric(
            name=RUBRIC.name, criterion=RUBRIC.criterion,
            levels=[
                RubricLevel(level.score, level.anchor + " (sharpened)")
                for level in RUBRIC.levels
            ],
        )
        v2 = v1.revise(revised, "sharpened")
        assert v2.version == 2
        assert v2.parent == v1.fingerprint
        assert v2.fingerprint != v1.fingerprint


class TestCircularityBarrier:
    def _score_set(self, provenance: Provenance) -> ScoreSet:
        return ScoreSet(
            scores={"a": {"i1": 2, "i2": 3}, "b": {"i1": 2, "i2": 2}},
            item_names=["i1", "i2"],
            rubric_fingerprint="abc123",
            provenance=provenance,
            derived_from="run-1" if provenance is not Provenance.RAW else None,
        )

    def test_raw_scores_pass(self):
        self._score_set(Provenance.RAW).require_raw("Cohen's kappa")

    @pytest.mark.parametrize(
        "provenance", [Provenance.ADJUDICATED, Provenance.IMPUTED]
    )
    def test_non_raw_scores_are_refused(self, provenance):
        with pytest.raises(CircularityError, match="RAW"):
            self._score_set(provenance).require_raw("Cohen's kappa")

    def test_error_names_the_operation_and_the_source(self):
        with pytest.raises(CircularityError) as caught:
            self._score_set(Provenance.ADJUDICATED).require_raw("Krippendorff's alpha")
        message = str(caught.value)
        assert "Krippendorff's alpha" in message
        assert "run-1" in message

    def test_derived_set_keeps_instrument_identity(self):
        raw = self._score_set(Provenance.RAW)
        derived = raw.with_provenance(
            {"final": {"i1": 2, "i2": 3}}, Provenance.ADJUDICATED, "raw run"
        )
        assert derived.rubric_fingerprint == raw.rubric_fingerprint
        assert derived.provenance is Provenance.ADJUDICATED


class TestInstrumentIdentity:
    def _set(self, fingerprint: str) -> ScoreSet:
        return ScoreSet(
            scores={"a": {"i1": 2}}, item_names=["i1"],
            rubric_fingerprint=fingerprint,
        )

    def test_same_instrument_pools(self):
        assert require_same_instrument(self._set("abc"), self._set("abc")) == "abc"

    def test_different_instruments_refuse_to_pool(self):
        with pytest.raises(InstrumentMismatchError, match="different rubric versions"):
            require_same_instrument(self._set("abc"), self._set("def"))

    def test_requires_at_least_one(self):
        with pytest.raises(ValueError, match="at least one"):
            require_same_instrument()


class TestDiscrimination:
    def test_published_table_is_under_discriminating(self):
        """
        The published 0-4 rubric never assigned 0 or 4 and put most ratings
        on level 2, so it behaves as a far coarser instrument than declared.
        """
        result = analyze_discrimination(
            GPT4_RATINGS + ANTHROPIC_RATINGS, declared_levels=[0, 1, 2, 3, 4]
        )
        assert result.unused_levels == [0, 4]
        assert result.coverage == pytest.approx(0.6)
        assert result.effective_levels < 3.0
        assert not result.is_discriminating

    def test_well_spread_ratings_discriminate(self):
        result = analyze_discrimination([1, 2, 3, 1, 2, 3, 1, 2, 3], [1, 2, 3])
        assert result.is_discriminating
        assert result.effective_levels == pytest.approx(3.0, abs=0.01)

    def test_single_level_collapses(self):
        result = analyze_discrimination([2] * 12, [0, 1, 2, 3, 4])
        assert result.effective_levels == pytest.approx(1.0)
        assert result.modal_share == 1.0
        assert not result.is_discriminating

    def test_rejects_ratings_outside_declared_levels(self):
        with pytest.raises(ValueError, match="outside the declared levels"):
            analyze_discrimination([1, 2, 9], [1, 2, 3])

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="no ratings"):
            analyze_discrimination([], [1, 2])

    def test_rejects_single_declared_level(self):
        with pytest.raises(ValueError, match="at least two declared levels"):
            analyze_discrimination([1, 1], [1])


class TestPositionInvariance:
    def test_identical_scores_are_invariant(self):
        result = analyze_position_invariance([1, 2, 3, 2], [1, 2, 3, 2])
        assert result.stability_rate == 1.0
        assert result.is_invariant

    def test_all_shifted_is_not_invariant(self):
        result = analyze_position_invariance([1, 2, 3, 2], [2, 3, 4, 3])
        assert result.stability_rate == 0.0
        assert not result.is_invariant
        assert result.directional

    def test_directional_shift_is_flagged(self):
        result = analyze_position_invariance([1, 2, 3, 2, 1], [2, 3, 4, 2, 1])
        assert result.directional
        assert any("ordering effect" in note for note in result.notes)
        assert "one-directional" in result.summary()

    def test_mixed_shifts_are_not_directional(self):
        result = analyze_position_invariance([2, 2, 2, 2], [1, 3, 1, 3])
        assert not result.directional

    def test_missing_scores_are_skipped(self):
        result = analyze_position_invariance([1, None, 3], [1, 2, 3])
        assert result.n_items == 2

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError, match="matched scores"):
            analyze_position_invariance([1, 2], [1])

    def test_rejects_no_usable_pairs(self):
        with pytest.raises(ValueError, match="cannot assess"):
            analyze_position_invariance([None, None], [1, 2])


class TestEvidenceAuditor:
    def test_absent_evidence_excludes_the_item(self):
        auditor = EvidenceAuditor(
            _Scripted('{"sufficiency":"absent","reason":"not addressed"}'), "criterion"
        )
        ruling = auditor.audit_item("Prompt Injection", "Text about energy logging.")
        assert ruling.sufficiency is Sufficiency.ABSENT
        assert not ruling.is_scoreable

    def test_thin_evidence_remains_scoreable(self):
        auditor = EvidenceAuditor(
            _Scripted('{"sufficiency":"thin","reason":"passing mention"}'), "criterion"
        )
        assert auditor.audit_item("X", "ctx").is_scoreable

    def test_empty_context_is_absent_without_a_model_call(self):
        client = _Scripted('{"sufficiency":"sufficient","reason":"x"}')
        ruling = EvidenceAuditor(client, "criterion").audit_item("X", "")
        assert ruling.sufficiency is Sufficiency.ABSENT
        assert client.calls == 0

    def test_failed_audit_retains_the_item(self):
        """An auditor that cannot decide must not silently remove items."""
        ruling = EvidenceAuditor(_Scripted("no idea"), "criterion").audit_item("X", "ctx")
        assert not ruling.ok
        assert ruling.is_scoreable

    def test_transport_failure_retains_the_item(self):
        auditor = EvidenceAuditor(_Scripted("", ok=False, error="refused"), "criterion")
        ruling = auditor.audit_item("X", "ctx")
        assert not ruling.ok
        assert ruling.is_scoreable

    def test_report_partitions_items(self):
        report = AuditReport(
            rulings=[
                EvidenceRuling("A", Sufficiency.SUFFICIENT, "ok", True),
                EvidenceRuling("B", Sufficiency.THIN, "sparse", True),
                EvidenceRuling("C", Sufficiency.ABSENT, "none", True),
            ]
        )
        assert report.scoreable == ["A", "B"]
        assert report.excluded == ["C"]
        assert report.thin == ["B"]
        assert report.exclusion_rate == pytest.approx(1 / 3)

    def test_report_explains_that_exclusion_is_not_a_low_score(self):
        report = AuditReport(
            rulings=[EvidenceRuling("C", Sufficiency.ABSENT, "none", True)]
        )
        assert "not low scores" in report.summary()

    def test_audits_a_whole_item_list(self):
        auditor = EvidenceAuditor(
            _Scripted('{"sufficiency":"sufficient","reason":"ok"}'), "criterion"
        )
        report = auditor.audit([PanelItem("A", "ctx"), PanelItem("B", "ctx")])
        assert len(report.rulings) == 2
        assert not report.excluded


class TestRubricCritic:
    def _version(self) -> RubricVersion:
        return RubricVersion(rubric=RUBRIC)

    def test_identifies_the_dominant_boundary(self):
        critique = RubricCritic(
            _Scripted('{"diagnosis":"evidence","reason":"x","revisions":[]}')
        ).critique(self._version(), [2, 2, 2, 1], [3, 3, 3, 1], ["A", "B", "C", "D"])
        assert critique.boundary.dominant_boundary == (2, 3)
        assert critique.boundary.n_disagreements == 3

    def test_proposes_a_revision_when_anchors_are_at_fault(self):
        reply = (
            '{"diagnosis":"anchors","reason":"boundary vague","revisions":'
            '[{"score":2,"anchor":"Concrete example, no mitigation named."},'
            '{"score":3,"anchor":"Names a specific mitigation or standard."}]}'
        )
        version = self._version()
        critique = RubricCritic(_Scripted(reply)).critique(
            version, [2, 2, 2], [3, 3, 3], ["A", "B", "C"]
        )
        assert critique.proposes_change
        assert critique.revised.version == 2
        assert critique.revised.parent == version.fingerprint
        assert critique.revised.fingerprint != version.fingerprint

    def test_evidence_diagnosis_proposes_nothing(self):
        critique = RubricCritic(
            _Scripted('{"diagnosis":"evidence","reason":"differing readings","revisions":[]}')
        ).critique(self._version(), [2, 2], [3, 3], ["A", "B"])
        assert critique.ok
        assert not critique.proposes_change

    def test_rejects_a_revision_that_changes_the_scale(self):
        """Adding a level makes a different instrument, voiding the comparison."""
        reply = '{"diagnosis":"anchors","reason":"needs a level","revisions":[{"score":7,"anchor":"new"}]}'
        critique = RubricCritic(_Scripted(reply)).critique(
            self._version(), [2, 2], [3, 3], ["A", "B"]
        )
        assert not critique.proposes_change
        assert "not in the declared scale" in critique.rejected_reason

    def test_rejects_a_no_op_revision(self):
        """Identical anchors would advance the version while changing nothing."""
        anchor = RUBRIC.levels[2].anchor
        reply = (
            '{"diagnosis":"anchors","reason":"looks fine actually","revisions":'
            f'[{{"score":2,"anchor":"{anchor}"}}]}}'
        )
        critique = RubricCritic(_Scripted(reply)).critique(
            self._version(), [2, 2], [3, 3], ["A", "B"]
        )
        assert not critique.proposes_change
        assert "identical" in critique.rejected_reason

    def test_no_disagreements_short_circuits(self):
        client = _Scripted('{"diagnosis":"anchors","reason":"x","revisions":[]}')
        critique = RubricCritic(client).critique(
            self._version(), [2, 2], [2, 2], ["A", "B"]
        )
        assert critique.ok
        assert client.calls == 0

    def test_unparseable_reply_fails_cleanly(self):
        critique = RubricCritic(_Scripted("hmm")).critique(
            self._version(), [2, 2], [3, 3], ["A", "B"]
        )
        assert not critique.ok
        assert not critique.proposes_change

    def test_prompt_warns_when_justifications_are_missing(self):
        client = _Scripted('{"diagnosis":"evidence","reason":"x","revisions":[]}')
        RubricCritic(client).critique(self._version(), [2, 2], [3, 3], ["A", "B"])
        assert client.calls == 1
