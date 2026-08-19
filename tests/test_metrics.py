"""
Tests for power, decomposition, stability, and self-preference.

The stability tests check against Shrout & Fleiss (1979) Table 1, whose ICC
values are published and independently verifiable. The rest assert
behavioural properties -- monotonicity, correct discrimination between
signal and noise, and refusal to overclaim on small samples.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from concord.metrics.decomposition import decompose
from concord.metrics.power import (
    analyze_power,
    minimum_detectable_kappa,
    power_curve,
    required_sample_size,
)
from concord.metrics.selfpreference import probe_paired, probe_unpaired
from concord.metrics.stability import intraclass_correlation

GPT4_RATINGS = [2, 2, 1, 1, 2, 1, 2, 2, 3]
ANTHROPIC_RATINGS = [2, 3, 1, 2, 2, 2, 2, 2, 3]

# Shrout & Fleiss (1979), Table 1: six targets rated by four judges.
SHROUT_FLEISS = [
    [9, 2, 5, 8],
    [6, 1, 3, 2],
    [8, 4, 6, 8],
    [7, 1, 2, 6],
    [10, 5, 6, 9],
    [6, 2, 4, 7],
]


class TestPower:
    def test_critical_value_explains_published_non_significance(self):
        """
        The published kappa is 0.413 with p = 0.061. The critical value should
        sit just above 0.413, which is precisely why significance was missed.
        """
        critical = minimum_detectable_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS)
        assert critical == pytest.approx(0.4327, abs=0.001)
        assert 0.413 < critical

    def test_critical_value_falls_as_items_increase(self):
        small = minimum_detectable_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS)
        large = minimum_detectable_kappa(GPT4_RATINGS * 6, ANTHROPIC_RATINGS * 6)
        assert large < small

    def test_stricter_alpha_raises_the_bar(self):
        lenient = minimum_detectable_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS, alpha=0.10)
        strict = minimum_detectable_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS, alpha=0.01)
        assert strict > lenient

    def test_power_increases_with_sample_size(self):
        uniform = [1 / 3] * 3
        small = power_curve(uniform, 10, [0.6], n_simulations=800)[0.6]
        large = power_curve(uniform, 60, [0.6], n_simulations=800)[0.6]
        assert large > small

    def test_power_increases_with_effect_size(self):
        curve = power_curve([1 / 3] * 3, 20, [0.2, 0.5, 0.8], n_simulations=800)
        assert curve[0.2] < curve[0.8]

    def test_required_sample_size_falls_as_effect_grows(self):
        uniform = [1 / 3] * 3
        for_weak = required_sample_size(uniform, 0.4, n_simulations=500)
        for_strong = required_sample_size(uniform, 0.8, n_simulations=500)
        assert for_weak is not None and for_strong is not None
        assert for_strong <= for_weak

    def test_rejects_impossible_kappa_target(self):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            required_sample_size([0.5, 0.5], 1.5)

    def test_rejects_empty_marginal(self):
        with pytest.raises(ValueError, match="positive total mass"):
            power_curve([0.0, 0.0], 10)

    def test_analyze_power_flags_sample_size_artefact(self):
        result = analyze_power(GPT4_RATINGS, ANTHROPIC_RATINGS, n_simulations=600)
        assert result.is_observed_significant is False
        assert any("sample-size artefact" in note for note in result.notes)

    def test_summary_renders(self):
        result = analyze_power(GPT4_RATINGS, ANTHROPIC_RATINGS, n_simulations=400)
        assert "Critical kappa" in result.summary()


class TestDecomposition:
    def test_refuses_to_overclaim_on_three_discordant_pairs(self):
        """
        All three disagreements in the published table point the same way, but
        the sign test gives p = 0.25. The library must not report this as an
        established offset.
        """
        result = decompose(GPT4_RATINGS, ANTHROPIC_RATINGS, "GPT-4", "Anthropic")
        assert result.n_discordant == 3
        assert result.sign_test_p == pytest.approx(0.25, abs=0.001)
        assert result.is_offset_established is False

    def test_detects_genuine_systematic_offset(self):
        base = [1, 2, 1, 2, 1, 2, 3, 1, 2, 3]
        shifted = [value + 1 for value in base]
        result = decompose(base, shifted)
        assert result.is_offset_established is True
        assert result.systematic_share == pytest.approx(1.0)

    def test_identifies_noise_as_non_systematic(self):
        rng = np.random.default_rng(5)
        a = rng.integers(1, 6, 40).tolist()
        b = rng.integers(1, 6, 40).tolist()
        result = decompose(a, b)
        assert result.is_offset_established is False
        assert result.systematic_share < 0.25

    def test_perfect_agreement_has_no_discordance(self):
        result = decompose([1, 2, 3], [1, 2, 3])
        assert result.n_discordant == 0
        assert result.direction == "none (perfect agreement)"

    def test_direction_label_follows_the_data(self):
        assert "rater_b" in decompose([1, 1, 1, 1], [2, 2, 2, 1]).direction
        assert "rater_a" in decompose([2, 2, 2, 1], [1, 1, 1, 1]).direction

    def test_rank_correlation_computed_when_variance_exists(self):
        result = decompose(GPT4_RATINGS, ANTHROPIC_RATINGS)
        assert result.spearman_rho is not None
        assert result.spearman_rho == pytest.approx(0.6793, abs=0.001)

    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError, match="same items"):
            decompose([1, 2, 3], [1, 2])

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="zero items"):
            decompose([], [])

    def test_single_item_has_zero_spread(self):
        assert decompose([2], [3]).sd_difference == 0.0


class TestStability:
    @pytest.mark.parametrize(
        "form,expected_icc,expected_low,expected_high",
        [
            ("ICC1", 0.1657, -0.13, 0.72),
            ("ICC2", 0.2898, 0.02, 0.76),
            ("ICC3", 0.7148, 0.34, 0.95),
        ],
    )
    def test_matches_shrout_fleiss(self, form, expected_icc, expected_low, expected_high):
        result = intraclass_correlation(SHROUT_FLEISS, form=form)
        assert result.icc == pytest.approx(expected_icc, abs=0.001)
        assert result.ci_low == pytest.approx(expected_low, abs=0.01)
        assert result.ci_high == pytest.approx(expected_high, abs=0.01)

    def test_confidence_interval_brackets_estimate(self):
        """Guards a real bug where the ICC2 upper bound fell below the estimate."""
        for form in ("ICC1", "ICC2", "ICC3"):
            result = intraclass_correlation(SHROUT_FLEISS, form=form)
            assert result.ci_low <= result.icc <= result.ci_high, form

    def test_perfect_repeatability(self):
        result = intraclass_correlation([[5, 5], [3, 3], [8, 8], [1, 1]])
        assert result.icc == pytest.approx(1.0)
        assert result.exact_repeat_rate == pytest.approx(1.0)
        assert result.is_stable

    def test_noise_is_not_stable(self):
        rng = np.random.default_rng(2)
        matrix = [[float(rng.integers(1, 6)), float(rng.integers(1, 6))] for _ in range(30)]
        result = intraclass_correlation(matrix)
        assert not result.is_stable

    def test_no_between_item_variance_is_undefined(self):
        result = intraclass_correlation([[5, 5], [5, 5], [5, 5]])
        assert math.isnan(result.icc)
        assert any("no between-item variance" in note for note in result.notes)

    def test_rejects_too_few_items(self):
        with pytest.raises(ValueError, match="at least 2 items"):
            intraclass_correlation([[1, 2]])

    def test_rejects_single_session(self):
        with pytest.raises(ValueError, match="at least 2 sessions"):
            intraclass_correlation([[1], [2]])

    def test_rejects_ragged_matrix_with_clear_message(self):
        with pytest.raises(ValueError, match="differing session counts"):
            intraclass_correlation([[1, 2], [3]])

    def test_rejects_unknown_form(self):
        with pytest.raises(ValueError, match="Unknown ICC form"):
            intraclass_correlation(SHROUT_FLEISS, form="ICC9")  # type: ignore[arg-type]


class TestSelfPreference:
    def test_detects_clear_paired_preference(self):
        own = [4, 4, 3, 4, 5, 4, 3, 4, 4, 5, 4, 3]
        other = [3, 3, 2, 3, 4, 2, 2, 3, 3, 4, 3, 2]
        result = probe_paired(own, other, "Judge", "family")
        assert result.is_self_preference_detected
        assert result.p_value < 0.05

    def test_no_preference_on_random_scores(self):
        rng = np.random.default_rng(4)
        own = rng.integers(1, 6, 25).tolist()
        other = rng.integers(1, 6, 25).tolist()
        result = probe_paired(own, other)
        assert not result.is_self_preference_detected

    def test_harsher_on_own_family_is_not_self_preference(self):
        own = [2, 2, 1, 2, 3, 2, 1, 2, 2, 3, 2, 1]
        other = [4, 4, 3, 4, 5, 4, 3, 4, 4, 5, 4, 3]
        result = probe_paired(own, other)
        assert result.p_value < 0.05
        assert not result.is_self_preference_detected
        assert any("LOWER" in note for note in result.notes)

    def test_small_sample_cannot_reach_significance(self):
        """With three differing pairs, no result should be declared significant."""
        result = probe_paired([3, 3, 4, 3, 5], [3, 3, 3, 2, 4])
        assert result.test_name.startswith("Sign test")
        assert not result.is_self_preference_detected
        assert any("fewer than six" in note for note in result.notes)

    def test_identical_scores_give_null_result(self):
        result = probe_paired([3, 3, 3], [3, 3, 3])
        assert result.p_value == 1.0
        assert result.effect_size == 0.0

    def test_unpaired_detects_separation(self):
        result = probe_unpaired([4, 5, 4, 5, 4, 5], [2, 3, 2, 3, 2, 3])
        assert result.is_self_preference_detected
        assert result.effect_size == pytest.approx(1.0)

    def test_unpaired_warns_about_uncontrolled_difficulty(self):
        result = probe_unpaired([4, 5, 4], [2, 3, 2])
        assert any("not controlled" in note for note in result.notes)

    def test_paired_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError, match="matched items"):
            probe_paired([1, 2, 3], [1, 2])

    def test_unpaired_rejects_empty_group(self):
        with pytest.raises(ValueError, match="at least one score"):
            probe_unpaired([], [1, 2])
