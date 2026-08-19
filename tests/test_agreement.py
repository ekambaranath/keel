"""
Tests for agreement metrics.

Where possible these check against externally published values rather than
against the implementation's own output, since a test that only asserts
"the code does what the code does" catches nothing.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from concord.metrics.agreement import (
    analyze_pair,
    bootstrap_ci,
    cohen_kappa,
    cohen_kappa_standard_error_null,
    confusion_matrix,
    fleiss_kappa,
    krippendorff_alpha,
    landis_koch_band,
    weight_matrix,
)

# Published in Jonnala, Parida & Thomas (2025), IJBAN 12(1), Table 1.
GPT4_RATINGS = [2, 2, 1, 1, 2, 1, 2, 2, 3]
ANTHROPIC_RATINGS = [2, 3, 1, 2, 2, 2, 2, 2, 3]


class TestCohenKappa:
    def test_reproduces_published_value(self):
        """The published kappa must fall out of the published table."""
        assert cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS) == pytest.approx(
            0.413, abs=0.001
        )

    def test_perfect_agreement_is_one(self):
        assert cohen_kappa([1, 2, 3, 1, 2], [1, 2, 3, 1, 2]) == pytest.approx(1.0)

    def test_agreement_at_chance_is_near_zero(self):
        rng = np.random.default_rng(11)
        a = rng.integers(1, 4, 4000).tolist()
        b = rng.integers(1, 4, 4000).tolist()
        assert abs(cohen_kappa(a, b)) < 0.05

    def test_systematic_disagreement_is_negative(self):
        assert cohen_kappa([1, 1, 2, 2], [2, 2, 1, 1]) < 0

    def test_no_variance_returns_nan(self):
        """Both raters using one category leaves no chance variance to explain."""
        assert math.isnan(cohen_kappa([1, 1, 1], [1, 1, 1]))

    def test_symmetry(self):
        forward = cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS)
        backward = cohen_kappa(ANTHROPIC_RATINGS, GPT4_RATINGS)
        assert forward == pytest.approx(backward)


class TestWeightedKappa:
    def test_quadratic_weighting_on_published_data(self):
        value = cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS, weights="quadratic")
        assert value == pytest.approx(0.597, abs=0.001)

    def test_weighted_exceeds_unweighted_for_near_miss_disagreements(self):
        """When disagreements are all one step apart, weighting should reward that."""
        unweighted = cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS)
        weighted = cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS, weights="quadratic")
        assert weighted > unweighted

    def test_invariant_to_unused_end_categories(self):
        """
        Declaring extra rubric levels nobody used must not move the estimate.

        Unused categories have zero marginal mass, so they contribute nothing
        to observed or expected disagreement, and the (k-1) weight
        normalisation cancels in the ratio.
        """
        used = cohen_kappa(
            GPT4_RATINGS, ANTHROPIC_RATINGS, categories=[1, 2, 3], weights="quadratic"
        )
        full = cohen_kappa(
            GPT4_RATINGS,
            ANTHROPIC_RATINGS,
            categories=[0, 1, 2, 3, 4],
            weights="quadratic",
        )
        assert used == pytest.approx(full, abs=1e-12)

    def test_linear_between_unweighted_and_quadratic(self):
        unweighted = cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS, weights="none")
        linear = cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS, weights="linear")
        quadratic = cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS, weights="quadratic")
        assert unweighted < linear < quadratic

    def test_weight_matrix_shape_and_diagonal(self):
        matrix = weight_matrix(4, "quadratic")
        assert matrix.shape == (4, 4)
        assert np.allclose(np.diag(matrix), 0.0)
        assert matrix[0, 3] == pytest.approx(1.0)

    def test_weight_matrix_rejects_single_category(self):
        with pytest.raises(ValueError, match="at least 2 categories"):
            weight_matrix(1, "quadratic")

    def test_unknown_scheme_rejected(self):
        with pytest.raises(ValueError, match="Unknown weight scheme"):
            weight_matrix(3, "cubic")  # type: ignore[arg-type]


class TestStandardError:
    def test_reproduces_published_p_value(self):
        """Published p = 0.061 must follow from the published kappa."""
        from scipy import stats

        kappa = cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS)
        se = cohen_kappa_standard_error_null(GPT4_RATINGS, ANTHROPIC_RATINGS)
        p_value = 2 * (1 - stats.norm.cdf(abs(kappa / se)))
        assert p_value == pytest.approx(0.061, abs=0.001)

    def test_standard_error_shrinks_with_sample_size(self):
        small = cohen_kappa_standard_error_null([1, 2, 3] * 4, [1, 2, 3] * 4)
        large = cohen_kappa_standard_error_null([1, 2, 3] * 40, [1, 2, 3] * 40)
        assert large < small


class TestFleissKappa:
    def test_perfect_agreement(self):
        assert fleiss_kappa([[1, 1, 1], [2, 2, 2], [3, 3, 3]]) == pytest.approx(1.0)

    def test_rejects_unequal_rater_counts(self):
        with pytest.raises(ValueError, match="same number of raters"):
            fleiss_kappa([[1, 1, 1], [2, 2]])

    def test_rejects_single_rating_per_item(self):
        with pytest.raises(ValueError, match="at least 2 ratings"):
            fleiss_kappa([[1], [2]])

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="zero items"):
            fleiss_kappa([])


class TestKrippendorffAlpha:
    """
    Cross-checked against the `krippendorff` reference package during
    development; these fixtures pin the resulting values.
    """

    RATER_A = [None, None, None, None, None, 3, 4, 1, 2, 1, 1, 3]
    RATER_B = [1, None, 2, 1, 3, 3, 4, 3, None, None, None, None]
    RATER_C = [None, None, 2, 1, 3, 4, 4, None, 2, 1, 1, 3]

    def test_nominal(self):
        value = krippendorff_alpha(
            [self.RATER_A, self.RATER_B, self.RATER_C], level="nominal"
        )
        assert value == pytest.approx(0.762712, abs=1e-5)

    def test_ordinal(self):
        value = krippendorff_alpha(
            [self.RATER_A, self.RATER_B, self.RATER_C], level="ordinal"
        )
        assert value == pytest.approx(0.823826, abs=1e-5)

    def test_ordinal_and_interval_differ_in_general(self):
        data = [[1, 1, 2, 5, 5, 3, 1, 4], [1, 2, 2, 4, 5, 3, 2, 4]]
        ordinal = krippendorff_alpha(data, level="ordinal")
        interval = krippendorff_alpha(data, level="interval")
        assert ordinal != pytest.approx(interval)

    def test_handles_missing_data(self):
        value = krippendorff_alpha([[1, 2, None, 3], [1, 2, 3, 3]], level="nominal")
        assert not math.isnan(value)

    def test_rejects_ragged_input(self):
        with pytest.raises(ValueError, match="one entry per item"):
            krippendorff_alpha([[1, 2, 3], [1, 2]])

    def test_rejects_all_singleton_units(self):
        with pytest.raises(ValueError, match="two or more raters"):
            krippendorff_alpha([[1, None], [None, 2]])

    def test_unknown_level_rejected(self):
        with pytest.raises(ValueError, match="Unknown measurement level"):
            krippendorff_alpha([[1, 2], [1, 2]], level="ratio")  # type: ignore[arg-type]


class TestValidation:
    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="same items"):
            cohen_kappa([1, 2, 3], [1, 2])

    def test_empty_input(self):
        with pytest.raises(ValueError, match="zero items"):
            cohen_kappa([], [])

    def test_missing_values_give_actionable_error(self):
        with pytest.raises(ValueError, match="krippendorff"):
            cohen_kappa([1, None, 3], [1, 2, 3])

    def test_rating_outside_declared_categories(self):
        with pytest.raises(ValueError, match="not in the declared category set"):
            cohen_kappa([1, 2, 9], [1, 2, 3], categories=[1, 2, 3])


class TestConfusionMatrix:
    def test_rows_sum_to_one(self):
        matrix, _ = confusion_matrix(GPT4_RATINGS, ANTHROPIC_RATINGS)
        assert matrix.sum() == pytest.approx(1.0)

    def test_categories_sorted_when_inferred(self):
        _, categories = confusion_matrix([3, 1, 2], [1, 2, 3])
        assert categories == [1, 2, 3]


class TestBootstrap:
    def test_interval_brackets_point_estimate(self):
        low, high, usable = bootstrap_ci(
            GPT4_RATINGS, ANTHROPIC_RATINGS, n_resamples=2000
        )
        point = cohen_kappa(GPT4_RATINGS, ANTHROPIC_RATINGS)
        assert low <= point <= high
        assert usable > 0

    def test_deterministic_under_fixed_seed(self):
        first = bootstrap_ci(GPT4_RATINGS, ANTHROPIC_RATINGS, n_resamples=500, seed=7)
        second = bootstrap_ci(GPT4_RATINGS, ANTHROPIC_RATINGS, n_resamples=500, seed=7)
        assert first == second

    def test_interval_narrows_with_more_items(self):
        pattern_a = [1, 2, 3, 1, 2, 3]
        pattern_b = [1, 2, 3, 1, 3, 3]
        small = bootstrap_ci(pattern_a, pattern_b, n_resamples=3000, seed=3)
        large = bootstrap_ci(pattern_a * 10, pattern_b * 10, n_resamples=3000, seed=3)
        assert (large[1] - large[0]) < (small[1] - small[0])


class TestAnalyzePair:
    def test_ordinal_selects_weighted_statistic(self):
        result = analyze_pair(GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="ordinal")
        assert result.weights == "quadratic"
        assert result.value == pytest.approx(0.597, abs=0.001)

    def test_nominal_selects_unweighted_statistic(self):
        result = analyze_pair(GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="nominal")
        assert result.weights == "none"
        assert result.value == pytest.approx(0.413, abs=0.001)

    def test_weights_field_is_not_inferrable_from_name(self):
        """
        Guards a real bug: 'unweighted' contains 'weighted' as a substring,
        so any downstream check that string-matches the display name is wrong.
        """
        result = analyze_pair(GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="nominal")
        assert "weighted" in result.statistic.lower()
        assert result.weights == "none"

    def test_reports_ci_including_chance_for_small_sample(self):
        result = analyze_pair(
            GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="ordinal", n_resamples=3000
        )
        assert result.ci_includes_chance is True

    def test_records_p_value_caveat_when_weighted(self):
        result = analyze_pair(GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="ordinal")
        assert any("unweighted kappa" in note for note in result.notes)

    def test_summary_is_renderable(self):
        result = analyze_pair(GPT4_RATINGS, ANTHROPIC_RATINGS, scale_type="ordinal")
        assert "kappa" in result.summary().lower()


class TestLandisKoch:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (-0.1, "poor (worse than chance)"),
            (0.10, "slight"),
            (0.30, "fair"),
            (0.50, "moderate"),
            (0.70, "substantial"),
            (0.90, "almost perfect"),
        ],
    )
    def test_bands(self, value, expected):
        assert landis_koch_band(value) == expected
