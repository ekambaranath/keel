"""
Test-retest stability of a single judge.

Inter-rater agreement asks whether two judges concur. Test-retest asks
something more basic and often skipped: does *one* judge give the same
answer twice?

This matters more for LLM judges than for human ones. Sampling temperature,
non-deterministic kernels, silent model updates behind an API, and
prompt-position effects all mean a model can score the same item
differently on Tuesday than it did on Monday. If a judge is unstable
against itself, its agreement with any other judge is capped by that
instability -- you cannot agree with someone else more reliably than you
agree with yourself.

The instrument is the intraclass correlation coefficient. Three forms are
implemented because they answer different questions:

  ICC(1,1)  one-way random. Each item rated by a different, randomly
            chosen set of raters.
  ICC(2,1)  two-way random, absolute agreement. The same raters (or
            sessions) score every item, and you care about absolute
            agreement -- a constant offset counts against you. This is the
            right default for repeated runs of the same judge.
  ICC(3,1)  two-way mixed, consistency. Same raters, but only the
            consistency of ordering matters; a constant offset is forgiven.

Following Shrout & Fleiss (1979) and the reporting guidance in Koo & Li (2016).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from scipy import stats

ICCForm = Literal["ICC1", "ICC2", "ICC3"]


@dataclass
class StabilityResult:
    """Test-retest stability for one judge across repeated sessions."""

    form: ICCForm
    icc: float
    n_items: int
    n_sessions: int
    ci_low: float | None = None
    ci_high: float | None = None
    f_statistic: float | None = None
    p_value: float | None = None
    mean_square_rows: float | None = None
    mean_square_error: float | None = None
    mean_square_columns: float | None = None
    exact_repeat_rate: float | None = None
    notes: list[str] = field(default_factory=list)

    def interpretation(self) -> str:
        """Koo & Li (2016) descriptive bands for reliability studies."""
        if np.isnan(self.icc):
            return "undefined"
        if self.icc < 0.50:
            return "poor"
        if self.icc < 0.75:
            return "moderate"
        if self.icc < 0.90:
            return "good"
        return "excellent"

    @property
    def is_stable(self) -> bool:
        """
        Whether the judge is stable enough to be used as a measuring instrument.

        The 0.75 cut is the conventional lower edge of "good" reliability.
        Below it, repeated runs of the same judge disagree enough that
        downstream agreement statistics inherit substantial noise.
        """
        return not np.isnan(self.icc) and self.icc >= 0.75

    def summary(self) -> str:
        lines = [
            f"{self.form} = {self.icc:.4f} ({self.interpretation()})",
            f"{self.n_items} items x {self.n_sessions} sessions",
        ]
        if self.ci_low is not None:
            lines.append(f"95% CI [{self.ci_low:.4f}, {self.ci_high:.4f}]")
        if self.exact_repeat_rate is not None:
            lines.append(f"Exact repeat rate: {self.exact_repeat_rate:.1%}")
        return "\n".join(lines)


def _anova_components(matrix: np.ndarray) -> dict[str, float]:
    """
    Two-way ANOVA decomposition for an items x sessions rating matrix.

    Returns the mean squares needed by every ICC form.
    """
    n, k = matrix.shape
    grand_mean = matrix.mean()
    row_means = matrix.mean(axis=1)
    col_means = matrix.mean(axis=0)

    ss_total = float(np.square(matrix - grand_mean).sum())
    ss_rows = float(k * np.square(row_means - grand_mean).sum())
    ss_cols = float(n * np.square(col_means - grand_mean).sum())
    ss_error = ss_total - ss_rows - ss_cols

    # Floating-point subtraction can push a true zero slightly negative.
    if -1e-10 < ss_error < 0:
        ss_error = 0.0

    df_rows = n - 1
    df_cols = k - 1
    df_error = df_rows * df_cols
    df_within = n * (k - 1)

    return {
        "ms_rows": ss_rows / df_rows if df_rows > 0 else float("nan"),
        "ms_cols": ss_cols / df_cols if df_cols > 0 else float("nan"),
        "ms_error": ss_error / df_error if df_error > 0 else float("nan"),
        # Within-subject MS pools column and error variation; ICC(1,1) uses it.
        "ms_within": (ss_cols + ss_error) / df_within if df_within > 0 else float("nan"),
        "df_rows": float(df_rows),
        "df_cols": float(df_cols),
        "df_error": float(df_error),
        "df_within": float(df_within),
    }


def _icc_confidence_interval(
    form: ICCForm,
    components: dict[str, float],
    n: int,
    k: int,
    confidence: float,
    icc_estimate: float,
) -> tuple[float, float]:
    """
    Confidence interval for an ICC.

    ICC1 and ICC3 use exact F-distribution intervals (Shrout & Fleiss 1979).
    ICC2 requires the Satterthwaite approximation because absolute agreement
    mixes two variance components, so it additionally needs the point estimate.
    """
    alpha = 1.0 - confidence
    ms_rows = components["ms_rows"]

    if form == "ICC1":
        ms_within = components["ms_within"]
        if ms_within <= 0:
            return float("nan"), float("nan")
        f_observed = ms_rows / ms_within
        f_upper = stats.f.ppf(1 - alpha / 2, n - 1, n * (k - 1))
        f_lower = stats.f.ppf(1 - alpha / 2, n * (k - 1), n - 1)
        low = (f_observed / f_upper - 1) / (f_observed / f_upper + (k - 1))
        high = (f_observed * f_lower - 1) / (f_observed * f_lower + (k - 1))
        return float(low), float(high)

    ms_error = components["ms_error"]
    if ms_error <= 0:
        return float("nan"), float("nan")

    if form == "ICC3":
        f_observed = ms_rows / ms_error
        f_upper = stats.f.ppf(1 - alpha / 2, n - 1, (n - 1) * (k - 1))
        f_lower = stats.f.ppf(1 - alpha / 2, (n - 1) * (k - 1), n - 1)
        low = (f_observed / f_upper - 1) / (f_observed / f_upper + (k - 1))
        high = (f_observed * f_lower - 1) / (f_observed * f_lower + (k - 1))
        return float(low), float(high)

    # ICC2: absolute agreement. The interval must account for between-session
    # variance as well as residual error, so the denominator degrees of freedom
    # are a Satterthwaite approximation rather than the plain (n-1)(k-1) used
    # for ICC3. Formula follows McGraw & Wong (1996), Table 7.
    ms_cols = components["ms_cols"]
    icc_point = icc_estimate

    if np.isnan(icc_point) or np.isclose(icc_point, 1.0):
        return float("nan"), float("nan")

    a = k * icc_point / (n * (1.0 - icc_point))
    b = 1.0 + k * icc_point * (n - 1) / (n * (1.0 - icc_point))

    v_numerator = (a * ms_cols + b * ms_error) ** 2
    v_denominator = (a * ms_cols) ** 2 / (k - 1) + (b * ms_error) ** 2 / (
        (n - 1) * (k - 1)
    )
    if v_denominator <= 0:
        return float("nan"), float("nan")
    v = v_numerator / v_denominator

    f_lower_critical = stats.f.ppf(1 - alpha / 2, n - 1, v)
    f_upper_critical = stats.f.ppf(1 - alpha / 2, v, n - 1)

    common = k * ms_cols + (k * n - k - n) * ms_error

    low_denominator = f_lower_critical * common + n * ms_rows
    high_denominator = common + n * f_upper_critical * ms_rows

    low = (
        n * (ms_rows - f_lower_critical * ms_error) / low_denominator
        if low_denominator != 0
        else float("nan")
    )
    high = (
        n * (f_upper_critical * ms_rows - ms_error) / high_denominator
        if high_denominator != 0
        else float("nan")
    )

    return float(low), float(high)


def intraclass_correlation(
    ratings: Sequence[Sequence[float]],
    form: ICCForm = "ICC2",
    confidence: float = 0.95,
) -> StabilityResult:
    """
    Intraclass correlation for an items x sessions matrix.

    `ratings` is item-major: one inner sequence per item, containing that
    item's score in each session. Every item needs the same number of
    sessions.
    """
    rows = [list(row) for row in ratings]
    if not rows:
        raise ValueError("Cannot compute ICC on zero items.")

    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError(
            "Ratings must form a rectangular items x sessions matrix, but items have "
            f"differing session counts {sorted(widths)}. Every item needs the same "
            "number of sessions."
        )

    try:
        matrix = np.asarray(rows, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Ratings must be numeric to compute an ICC: {error}"
        ) from error

    if matrix.ndim != 2:
        raise ValueError(
            "Ratings must form a rectangular items x sessions matrix; "
            "every item needs the same number of sessions."
        )
    n_items, n_sessions = matrix.shape
    if n_items < 2:
        raise ValueError("ICC requires at least 2 items.")
    if n_sessions < 2:
        raise ValueError("ICC requires at least 2 sessions per item.")
    if np.isnan(matrix).any():
        raise ValueError("Missing ratings are not supported; supply a complete matrix.")

    components = _anova_components(matrix)
    ms_rows = components["ms_rows"]
    ms_error = components["ms_error"]
    ms_cols = components["ms_cols"]
    ms_within = components["ms_within"]

    result = StabilityResult(
        form=form,
        icc=float("nan"),
        n_items=n_items,
        n_sessions=n_sessions,
        mean_square_rows=ms_rows,
        mean_square_error=ms_error,
        mean_square_columns=ms_cols,
    )

    # No between-item variance means every item scored alike; ICC undefined.
    if ms_rows == 0:
        result.notes.append(
            "All items received the same mean score, so there is no between-item "
            "variance for the ICC to explain. Stability is undefined here."
        )
        result.exact_repeat_rate = _exact_repeat_rate(matrix)
        return result

    if form == "ICC1":
        denominator = ms_rows + (n_sessions - 1) * ms_within
        result.icc = (ms_rows - ms_within) / denominator if denominator != 0 else float("nan")
    elif form == "ICC3":
        denominator = ms_rows + (n_sessions - 1) * ms_error
        result.icc = (ms_rows - ms_error) / denominator if denominator != 0 else float("nan")
    elif form == "ICC2":
        denominator = (
            ms_rows
            + (n_sessions - 1) * ms_error
            + n_sessions * (ms_cols - ms_error) / n_items
        )
        result.icc = (ms_rows - ms_error) / denominator if denominator != 0 else float("nan")
    else:
        raise ValueError(f"Unknown ICC form: {form!r}. Use ICC1, ICC2, or ICC3.")

    # F test against the null of zero reliability.
    reference = ms_within if form == "ICC1" else ms_error
    if reference > 0:
        result.f_statistic = float(ms_rows / reference)
        df_denominator = (
            components["df_within"] if form == "ICC1" else components["df_error"]
        )
        result.p_value = float(
            1.0 - stats.f.cdf(result.f_statistic, components["df_rows"], df_denominator)
        )
    elif ms_rows > 0:
        result.notes.append(
            "Zero residual variance: every session reproduced the same scores exactly."
        )
        result.icc = 1.0

    low, high = _icc_confidence_interval(
        form, components, n_items, n_sessions, confidence, result.icc
    )
    if not np.isnan(low):
        # Clip to the interpretable range; the exact formula can stray outside it.
        result.ci_low = float(max(-1.0, low))
        result.ci_high = float(min(1.0, high))

    result.exact_repeat_rate = _exact_repeat_rate(matrix)

    if not result.is_stable and not np.isnan(result.icc):
        result.notes.append(
            f"{form} = {result.icc:.3f} is below the 0.75 'good' threshold. This judge "
            "does not reproduce its own scores reliably, which places a ceiling on any "
            "agreement it can show with another judge."
        )

    return result


def _exact_repeat_rate(matrix: np.ndarray) -> float:
    """Fraction of items scored identically across every session."""
    identical = np.all(matrix == matrix[:, [0]], axis=1)
    return float(identical.mean())


def analyze_stability(
    ratings: Sequence[Sequence[float]],
    form: ICCForm = "ICC2",
    confidence: float = 0.95,
) -> StabilityResult:
    """Convenience wrapper; see `intraclass_correlation` for details."""
    return intraclass_correlation(ratings, form=form, confidence=confidence)
