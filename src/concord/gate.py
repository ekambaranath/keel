"""
The reliability gate.

Most evaluation tooling computes a number and hands it over. This module
does something deliberately different: it can decline.

The reasoning is that a headline metric carries an implicit claim -- that
it means something. When the judge layer beneath it is unreliable, or the
sample is too small to distinguish the result from chance, or the wrong
statistic was applied to the scale, that implicit claim is false. Emitting
the number anyway launders an unreliable measurement into an apparently
solid finding, and everything downstream inherits the error without any
signal that it happened.

So the gate evaluates the reliability evidence and returns one of:

  PASS    Reliability is adequate. Report the metric.
  WARN    Report the metric, but these caveats must travel with it.
  BLOCK   Do not report a headline number. Report the diagnostics instead.

BLOCK is not a failure of the pipeline; it is the pipeline working. A
blocked run tells you exactly what to fix -- more items, a weighted
statistic, an independent judge -- which a bare p-value never does.

Thresholds are conventions, not laws, and every one of them is overridable
via GateThresholds. What is not overridable is that the reasoning is
recorded: each finding names the check, the observed value, the threshold
it was compared against, and what to do about it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .metrics.agreement import AgreementResult
from .metrics.decomposition import DecompositionResult
from .metrics.power import PowerResult
from .metrics.selfpreference import SelfPreferenceResult
from .metrics.stability import StabilityResult
from .metrics.validity import DiscriminationResult, PositionInvarianceResult


class Severity(str, Enum):
    """How badly a single check went."""

    PASS = "PASS"
    WARN = "WARN"
    BLOCK = "BLOCK"


class Decision(str, Enum):
    """The gate's overall verdict, taken as the worst individual severity."""

    PASS = "PASS"
    WARN = "WARN"
    BLOCK = "BLOCK"


@dataclass(frozen=True)
class GateThresholds:
    """
    Tunable cut-points for the reliability checks.

    Defaults follow common convention: 0.61 as the lower edge of
    "substantial" agreement (Landis & Koch), 0.75 as the lower edge of
    "good" reliability (Koo & Li), 0.80 as conventional target power.
    """

    minimum_agreement: float = 0.61
    minimum_agreement_hard: float = 0.40
    minimum_stability: float = 0.75
    minimum_items: int = 10
    minimum_items_hard: int = 5
    target_power: float = 0.80
    significance_level: float = 0.05
    # A judge that often fails to return a parseable score leaves a sample
    # skewed toward whatever it found easy to score. These bound that.
    maximum_failure_rate: float = 0.10
    maximum_failure_rate_hard: float = 0.25
    # Validity: a rubric whose scale is barely used, or a judge responding to
    # anchor order, can still yield high agreement. These bound both.
    minimum_discrimination_ratio: float = 0.60
    minimum_position_stability: float = 0.80
    block_on_self_preference: bool = True
    block_on_ci_including_chance: bool = True


@dataclass
class Finding:
    """One check's outcome, with enough context to act on it."""

    check: str
    severity: Severity
    message: str
    observed: Any = None
    threshold: Any = None
    remedy: str | None = None

    def render(self) -> str:
        marker = {Severity.PASS: "[ok]", Severity.WARN: "[warn]", Severity.BLOCK: "[block]"}
        line = f"{marker[self.severity]:8s} {self.check}: {self.message}"
        if self.remedy:
            line += f"\n{'':8s}   -> {self.remedy}"
        return line


@dataclass
class GateReport:
    """Everything the gate concluded, and whether a metric may be reported."""

    decision: Decision
    findings: list[Finding] = field(default_factory=list)
    headline_metric: str | None = None
    headline_value: float | None = None
    suppressed_value: float | None = None
    thresholds: GateThresholds = field(default_factory=GateThresholds)

    @property
    def may_report_headline(self) -> bool:
        return self.decision is not Decision.BLOCK

    @property
    def blocking_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.BLOCK]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.WARN]

    def render(self) -> str:
        lines = [f"GATE DECISION: {self.decision.value}", ""]

        if self.may_report_headline and self.headline_value is not None:
            lines.append(f"{self.headline_metric} = {self.headline_value:.4f}")
        elif self.suppressed_value is not None:
            lines.append(
                f"{self.headline_metric} withheld "
                f"(computed value {self.suppressed_value:.4f} is not reportable "
                "as a standalone finding)."
            )
        lines.append("")

        for finding in self.findings:
            lines.append(finding.render())

        if self.blocking_findings:
            lines.append("")
            lines.append("To obtain a reportable metric, address the [block] items above.")

        return "\n".join(lines)


def _worst(severities: list[Severity]) -> Decision:
    if any(s is Severity.BLOCK for s in severities):
        return Decision.BLOCK
    if any(s is Severity.WARN for s in severities):
        return Decision.WARN
    return Decision.PASS


def evaluate(
    agreement: AgreementResult,
    power: PowerResult | None = None,
    stability: StabilityResult | None = None,
    self_preference: SelfPreferenceResult | None = None,
    decomposition: DecompositionResult | None = None,
    failure_rate: float | None = None,
    discrimination: DiscriminationResult | None = None,
    position_invariance: PositionInvarianceResult | None = None,
    thresholds: GateThresholds | None = None,
) -> GateReport:
    """
    Run every applicable reliability check and return an overall decision.

    Only `agreement` is required. Each additional piece of evidence enables
    further checks; absent evidence produces an explicit WARN rather than
    silently passing, because "we didn't measure it" and "we measured it and
    it was fine" are very different epistemic positions.

    `failure_rate` is the proportion of judge calls that produced no usable
    score. Supply it when the ratings came from a live panel.
    """
    limits = thresholds or GateThresholds()
    findings: list[Finding] = []

    findings.append(_check_scale_statistic_match(agreement))
    findings.append(_check_sample_size(agreement, limits))
    findings.append(_check_agreement_level(agreement, limits))

    if failure_rate is not None:
        findings.append(_check_failure_rate(failure_rate, limits))

    if discrimination is not None:
        findings.append(_check_discrimination(discrimination, limits))

    if position_invariance is not None:
        findings.append(_check_position_invariance(position_invariance, limits))

    ci_finding = _check_confidence_interval(agreement, limits)
    if ci_finding is not None:
        findings.append(ci_finding)

    if power is not None:
        findings.extend(_check_power(power, limits))
    else:
        findings.append(
            Finding(
                check="power",
                severity=Severity.WARN,
                message="No power analysis supplied, so it is unknown whether this "
                "design could detect the agreement it is claiming.",
                remedy="Run concord.metrics.power.analyze_power() on the same ratings.",
            )
        )

    if stability is not None:
        findings.append(_check_stability(stability, limits))
    else:
        findings.append(
            Finding(
                check="stability",
                severity=Severity.WARN,
                message="No test-retest data supplied; judge self-consistency is unmeasured.",
                remedy="Re-run the judge over the same items and pass the result to "
                "concord.metrics.stability.analyze_stability().",
            )
        )

    if self_preference is not None:
        findings.append(_check_self_preference(self_preference, limits))

    if decomposition is not None:
        finding = _check_decomposition(decomposition)
        if finding is not None:
            findings.append(finding)

    decision = _worst([f.severity for f in findings])

    report = GateReport(
        decision=decision,
        findings=findings,
        headline_metric=agreement.statistic,
        thresholds=limits,
    )
    if decision is Decision.BLOCK:
        report.suppressed_value = agreement.value
    else:
        report.headline_value = agreement.value

    return report


# --------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------


def _check_scale_statistic_match(agreement: AgreementResult) -> Finding:
    """An ordinal rubric scored with unweighted kappa discards the ordering."""
    is_ordered = agreement.scale_type in ("ordinal", "interval")
    is_weighted = agreement.weights != "none"

    if is_ordered and not is_weighted:
        return Finding(
            check="scale/statistic match",
            severity=Severity.BLOCK,
            message=(
                f"Scale is {agreement.scale_type} but an unweighted statistic was used. "
                "Unweighted kappa treats a one-level disagreement as identically severe "
                "to a four-level one, discarding the ordering the rubric encodes."
            ),
            observed=agreement.statistic,
            threshold="weighted statistic required for ordered scales",
            remedy="Recompute with quadratic weights: "
            "analyze_pair(..., scale_type='ordinal').",
        )

    if not is_ordered and is_weighted:
        return Finding(
            check="scale/statistic match",
            severity=Severity.BLOCK,
            message=(
                "Scale is nominal but a weighted statistic was used. Weighting implies "
                "the categories have an order; on a nominal scale that ordering is "
                "arbitrary and the weights are meaningless."
            ),
            observed=agreement.statistic,
            threshold="unweighted statistic required for nominal scales",
            remedy="Recompute with analyze_pair(..., scale_type='nominal'), or declare "
            "the scale ordinal if the categories really are ordered.",
        )

    return Finding(
        check="scale/statistic match",
        severity=Severity.PASS,
        message=f"{agreement.statistic} is appropriate for a {agreement.scale_type} scale.",
        observed=agreement.statistic,
    )


def _check_sample_size(agreement: AgreementResult, limits: GateThresholds) -> Finding:
    n = agreement.n_items

    if n < limits.minimum_items_hard:
        return Finding(
            check="sample size",
            severity=Severity.BLOCK,
            message=f"Only {n} items rated; below the hard floor of "
            f"{limits.minimum_items_hard}. No agreement statistic is meaningful here.",
            observed=n,
            threshold=limits.minimum_items_hard,
            remedy=f"Rate at least {limits.minimum_items} items.",
        )

    if n < limits.minimum_items:
        return Finding(
            check="sample size",
            severity=Severity.WARN,
            message=f"{n} items is below the recommended minimum of "
            f"{limits.minimum_items}. Estimates will be very wide.",
            observed=n,
            threshold=limits.minimum_items,
            remedy=f"Rate at least {limits.minimum_items} items for a stable estimate.",
        )

    return Finding(
        check="sample size",
        severity=Severity.PASS,
        message=f"{n} items meets the minimum of {limits.minimum_items}.",
        observed=n,
        threshold=limits.minimum_items,
    )


def _check_agreement_level(agreement: AgreementResult, limits: GateThresholds) -> Finding:
    value = agreement.value

    if np.isnan(value):
        return Finding(
            check="agreement level",
            severity=Severity.BLOCK,
            message="Agreement is undefined -- typically because one rater used a "
            "single category throughout, leaving no variance for chance to explain.",
            observed="nan",
            remedy="Check whether the judge is producing degenerate output.",
        )

    if value < limits.minimum_agreement_hard:
        return Finding(
            check="agreement level",
            severity=Severity.BLOCK,
            message=f"Agreement is {value:.4f} ({agreement.interpretation()}), below the "
            f"hard floor of {limits.minimum_agreement_hard}. The judges are not "
            "measuring the same construct.",
            observed=value,
            threshold=limits.minimum_agreement_hard,
            remedy="Revise the rubric or judge prompts; the disagreement is too large "
            "for the scores to be pooled.",
        )

    if value < limits.minimum_agreement:
        return Finding(
            check="agreement level",
            severity=Severity.WARN,
            message=f"Agreement is {value:.4f} ({agreement.interpretation()}), below the "
            f"{limits.minimum_agreement} 'substantial' threshold.",
            observed=value,
            threshold=limits.minimum_agreement,
            remedy="Consider rubric clarification or adjudication of boundary cases.",
        )

    return Finding(
        check="agreement level",
        severity=Severity.PASS,
        message=f"Agreement is {value:.4f} ({agreement.interpretation()}).",
        observed=value,
        threshold=limits.minimum_agreement,
    )


def _check_confidence_interval(
    agreement: AgreementResult, limits: GateThresholds
) -> Finding | None:
    if agreement.ci_low is None or agreement.ci_high is None:
        return Finding(
            check="confidence interval",
            severity=Severity.WARN,
            message="No confidence interval available, so the precision of the "
            "estimate is unknown.",
            remedy="Increase bootstrap resamples, or rate more items.",
        )

    if agreement.ci_includes_chance:
        severity = (
            Severity.BLOCK if limits.block_on_ci_including_chance else Severity.WARN
        )
        return Finding(
            check="confidence interval",
            severity=severity,
            message=(
                f"95% CI [{agreement.ci_low:.4f}, {agreement.ci_high:.4f}] includes zero, "
                "so the data are compatible with chance-level agreement."
            ),
            observed=(agreement.ci_low, agreement.ci_high),
            threshold="interval must exclude 0",
            remedy="Rate more items to narrow the interval.",
        )

    return Finding(
        check="confidence interval",
        severity=Severity.PASS,
        message=f"95% CI [{agreement.ci_low:.4f}, {agreement.ci_high:.4f}] excludes chance.",
        observed=(agreement.ci_low, agreement.ci_high),
    )


def _check_power(power: PowerResult, limits: GateThresholds) -> list[Finding]:
    findings: list[Finding] = []

    if power.is_underpowered:
        findings.append(
            Finding(
                check="power (detectability)",
                severity=Severity.BLOCK,
                message=(
                    f"Critical kappa is {power.critical_kappa:.4f} -- above the "
                    f"{limits.minimum_agreement} 'substantial' threshold. This design "
                    "could not have detected substantial agreement even if it existed."
                ),
                observed=power.critical_kappa,
                threshold=limits.minimum_agreement,
                remedy=f"Rate more items"
                + (
                    f" (about {power.n_required_for_target} for 80% power)."
                    if power.n_required_for_target
                    else "."
                ),
            )
        )
    else:
        findings.append(
            Finding(
                check="power (detectability)",
                severity=Severity.PASS,
                message=f"Critical kappa is {power.critical_kappa:.4f}; the design can "
                "detect substantial agreement.",
                observed=power.critical_kappa,
                threshold=limits.minimum_agreement,
            )
        )

    if power.achieved_power is not None and not np.isnan(power.achieved_power):
        if power.achieved_power < limits.target_power:
            findings.append(
                Finding(
                    check="power (achieved)",
                    severity=Severity.WARN,
                    message=(
                        f"Power to detect kappa = {power.power_target:.2f} is "
                        f"{power.achieved_power:.1%}, below the {limits.target_power:.0%} target."
                    ),
                    observed=power.achieved_power,
                    threshold=limits.target_power,
                    remedy=(
                        f"About {power.n_required_for_target} items would reach 80% power."
                        if power.n_required_for_target
                        else "Rate more items."
                    ),
                )
            )
        else:
            findings.append(
                Finding(
                    check="power (achieved)",
                    severity=Severity.PASS,
                    message=f"Power to detect kappa = {power.power_target:.2f} is "
                    f"{power.achieved_power:.1%}.",
                    observed=power.achieved_power,
                    threshold=limits.target_power,
                )
            )

    return findings


def _check_failure_rate(failure_rate: float, limits: GateThresholds) -> Finding:
    """
    Judge calls that produced no usable score.

    This matters more than it first appears. Failed items are not missing at
    random -- a judge is likeliest to hedge, refuse, or ramble on exactly the
    items that are genuinely ambiguous. Excluding them leaves an agreement
    statistic computed on the easy subset, which will look better than the
    judge deserves and carries no trace of the exclusion.
    """
    if failure_rate > limits.maximum_failure_rate_hard:
        return Finding(
            check="judge failure rate",
            severity=Severity.BLOCK,
            message=(
                f"{failure_rate:.1%} of judge calls produced no usable score, above the "
                f"{limits.maximum_failure_rate_hard:.0%} hard limit. The surviving items "
                "are likely the easy ones, so any agreement computed on them is optimistic."
            ),
            observed=failure_rate,
            threshold=limits.maximum_failure_rate_hard,
            remedy="Tighten the output format instruction, raise max_attempts, or use a "
            "model that follows structured-output instructions more reliably.",
        )

    if failure_rate > limits.maximum_failure_rate:
        return Finding(
            check="judge failure rate",
            severity=Severity.WARN,
            message=(
                f"{failure_rate:.1%} of judge calls produced no usable score, above the "
                f"{limits.maximum_failure_rate:.0%} target. Excluded items may not be "
                "missing at random."
            ),
            observed=failure_rate,
            threshold=limits.maximum_failure_rate,
            remedy="Inspect the failed items -- if they cluster on ambiguous cases, the "
            "rubric anchors need sharpening.",
        )

    return Finding(
        check="judge failure rate",
        severity=Severity.PASS,
        message=f"{failure_rate:.1%} of judge calls failed to parse, within the "
        f"{limits.maximum_failure_rate:.0%} target.",
        observed=failure_rate,
        threshold=limits.maximum_failure_rate,
    )


def _check_discrimination(
    discrimination: DiscriminationResult, limits: GateThresholds
) -> Finding:
    """
    Whether the rubric uses the scale it declares.

    This is a validity check, not a reliability one, and agreement statistics
    are blind to it: kappa is computed on the observed marginals, so a rubric
    that puts almost everything on one level simply looks like a rubric with
    those marginals. Two judges defaulting to the same level agree strongly
    while measuring almost nothing.
    """
    effective = discrimination.effective_levels
    declared = len(discrimination.declared_levels)
    # Ratio rather than an absolute count, so the check is scale-independent:
    # 2.5 effective levels is healthy on a 3-point rubric and poor on a 5-point one.
    ratio = effective / declared if declared else 0.0

    if ratio < limits.minimum_discrimination_ratio:
        return Finding(
            check="anchor discrimination",
            severity=Severity.WARN,
            message=(
                f"The scale behaves as though it has {effective:.2f} levels rather "
                f"than the {declared} declared ({ratio:.0%} of declared granularity) "
                f"(coverage {discrimination.coverage:.0%}, "
                f"modal share {discrimination.modal_share:.0%}"
                + (
                    f", levels {sorted(discrimination.unused_levels)} never used"
                    if discrimination.unused_levels
                    else ""
                )
                + "). Agreement here partly reflects a shared default rather than "
                "discrimination between items."
            ),
            observed=round(ratio, 4),
            threshold=limits.minimum_discrimination_ratio,
            remedy="Sharpen the anchor wording so the unused levels become reachable, "
            "then re-run and compare agreement across rubric versions.",
        )

    return Finding(
        check="anchor discrimination",
        severity=Severity.PASS,
        message=f"The scale behaves as {effective:.2f} effective levels of "
        f"{declared} declared ({ratio:.0%} of declared granularity).",
        observed=round(ratio, 4),
        threshold=limits.minimum_discrimination_ratio,
    )


def _check_position_invariance(
    invariance: PositionInvarianceResult, limits: GateThresholds
) -> Finding:
    """
    Whether scores survive reordering the anchors.

    A judge partly responding to presentation order is not measuring the
    construct, and no amount of agreement between two such judges fixes that.
    """
    rate = invariance.stability_rate

    if rate < limits.minimum_position_stability:
        return Finding(
            check="position invariance",
            severity=Severity.BLOCK,
            message=(
                f"Only {rate:.0%} of items kept their score when the anchors were "
                f"presented in reverse order (threshold "
                f"{limits.minimum_position_stability:.0%})"
                + (
                    "; every shift moved the same direction, the signature of an "
                    "ordering effect."
                    if invariance.directional
                    else "."
                )
                + " Part of what this judge responds to is layout rather than evidence."
            ),
            observed=rate,
            threshold=limits.minimum_position_stability,
            remedy="Randomise anchor order across items, or use a judge less "
            "sensitive to presentation.",
        )

    return Finding(
        check="position invariance",
        severity=Severity.PASS,
        message=f"{rate:.0%} of scores unchanged when anchors were reversed.",
        observed=rate,
        threshold=limits.minimum_position_stability,
    )


def _check_stability(stability: StabilityResult, limits: GateThresholds) -> Finding:
    if np.isnan(stability.icc):
        return Finding(
            check="judge stability",
            severity=Severity.WARN,
            message="Test-retest ICC is undefined, usually because every item received "
            "the same score.",
            observed="nan",
        )

    if stability.icc < limits.minimum_stability:
        return Finding(
            check="judge stability",
            severity=Severity.BLOCK,
            message=(
                f"{stability.form} = {stability.icc:.4f} ({stability.interpretation()}), "
                f"below the {limits.minimum_stability} threshold. The judge does not "
                "reproduce its own scores, which caps any agreement it can show with "
                "another judge."
            ),
            observed=stability.icc,
            threshold=limits.minimum_stability,
            remedy="Lower sampling temperature, pin the model version, or average "
            "across repeated runs before comparing judges.",
        )

    return Finding(
        check="judge stability",
        severity=Severity.PASS,
        message=f"{stability.form} = {stability.icc:.4f} ({stability.interpretation()}).",
        observed=stability.icc,
        threshold=limits.minimum_stability,
    )


def _check_self_preference(
    self_preference: SelfPreferenceResult, limits: GateThresholds
) -> Finding:
    if self_preference.is_self_preference_detected:
        severity = Severity.BLOCK if limits.block_on_self_preference else Severity.WARN
        return Finding(
            check="self-preference",
            severity=severity,
            message=(
                f"{self_preference.judge} scored its own family "
                f"{self_preference.mean_difference:+.4f} higher "
                f"(p = {self_preference.p_value:.4f}). Results involving "
                f"{self_preference.judge_family} as both judge and candidate are confounded."
            ),
            observed=self_preference.mean_difference,
            threshold=limits.significance_level,
            remedy="Re-run with a judge from an unrelated model family.",
        )

    return Finding(
        check="self-preference",
        severity=Severity.PASS,
        message="No significant self-preference detected "
        + (
            f"(p = {self_preference.p_value:.4f})."
            if self_preference.p_value is not None
            else "."
        ),
        observed=self_preference.mean_difference,
    )


def _check_decomposition(decomposition: DecompositionResult) -> Finding | None:
    """
    Report the structure of disagreement, when there is enough of it to structure.

    A established directional offset is informative rather than fatal: it
    means the judges rank alike and differ in calibration, which is
    correctable. An unestablished one-sided pattern is reported as an
    observation only -- never promoted to a finding.
    """
    if decomposition.n_discordant == 0:
        return None

    if decomposition.is_offset_established:
        return Finding(
            check="disagreement structure",
            severity=Severity.WARN,
            message=(
                f"Disagreement is directional ({decomposition.direction}, sign test "
                f"p = {decomposition.sign_test_p:.4f}), indicating a calibration offset "
                "rather than random noise."
            ),
            observed=decomposition.mean_difference,
            remedy="Recalibrate one judge, or model the offset explicitly, rather than "
            "treating the disagreement as irreducible noise.",
        )

    one_sided = decomposition.n_higher_a == 0 or decomposition.n_higher_b == 0
    if one_sided:
        return Finding(
            check="disagreement structure",
            severity=Severity.PASS,
            message=(
                f"All {decomposition.n_discordant} disagreement(s) point the same way "
                f"({decomposition.direction}), but with so few discordant pairs this is "
                f"not statistically established (sign test p = "
                f"{decomposition.sign_test_p:.4f}). Recorded as an observation only."
            ),
            observed=decomposition.mean_difference,
        )

    return Finding(
        check="disagreement structure",
        severity=Severity.PASS,
        message="Disagreement shows no significant directional component; it is "
        "consistent with random inconsistency.",
        observed=decomposition.mean_difference,
    )
