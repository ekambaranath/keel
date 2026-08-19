"""
End-to-end: run a panel of judges, then certify whether to trust it.

This is the piece that closes the loop. The metrics modules analyse ratings
that came from somewhere; the judges package produces ratings; this module
joins them so a single call goes from "here are some items and some models"
to "here is a score you may or may not report, and why".

The ordering is the point. Scores come out first, then the evidence about
whether those scores mean anything, then a decision. A pipeline that
reported the score without the second and third steps would be the exact
thing Concord exists to argue against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from . import gate
from .gate import GateReport, GateThresholds
from .judges.judge import Judge
from .judges.panel import Panel, PanelItem, PanelResult
from .judges.rubric import Rubric
from .metrics.agreement import AgreementResult, analyze_pair
from .metrics.decomposition import DecompositionResult, decompose
from .metrics.power import PowerResult, analyze_power
from .metrics.stability import StabilityResult, analyze_stability
from .metrics.validity import DiscriminationResult, analyze_discrimination


@dataclass
class PipelineResult:
    """A panel run together with the reliability verdict on it."""

    panel: PanelResult
    judge_a: str
    judge_b: str
    items_scored: list[str]
    agreement: AgreementResult
    power: PowerResult | None = None
    stability: StabilityResult | None = None
    decomposition: DecompositionResult | None = None
    discrimination: DiscriminationResult | None = None
    report: GateReport | None = None
    notes: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = ["PANEL", "-" * 74, self.panel.summary(), ""]

        excluded = len(self.panel.item_names) - len(self.items_scored)
        if excluded:
            lines.append(
                f"{excluded} item(s) excluded from agreement: at least one judge "
                "failed to return a usable score."
            )
            lines.append("")

        lines.append("SCORES")
        lines.append("-" * 74)
        first, second, _ = self.panel.complete_pairs(self.judge_a, self.judge_b)
        width = max((len(name) for name in self.items_scored), default=10)
        lines.append(f"{'item'.ljust(width)}  {self.judge_a:>12}  {self.judge_b:>12}")
        for name, left, right in zip(self.items_scored, first, second):
            lines.append(f"{name.ljust(width)}  {left:>12}  {right:>12}")
        lines.append("")

        if self.stability is not None:
            lines.append("JUDGE SELF-CONSISTENCY")
            lines.append("-" * 74)
            lines.append(self.stability.summary())
            lines.append("")

        if self.discrimination is not None:
            lines.append("RUBRIC DISCRIMINATION")
            lines.append("-" * 74)
            lines.append(self.discrimination.summary())
            lines.append("")

        if self.decomposition is not None:
            lines.append("DISAGREEMENT STRUCTURE")
            lines.append("-" * 74)
            lines.append(self.decomposition.summary())
            lines.append("")

        if self.report is not None:
            lines.append("RELIABILITY GATE")
            lines.append("-" * 74)
            lines.append(self.report.render())

        for note in self.notes:
            lines.append("")
            lines.append(f"note: {note}")

        return "\n".join(lines)


def run_pipeline(
    judges: Sequence[Judge],
    rubric: Rubric,
    items: Sequence[PanelItem],
    repeats: int = 3,
    scale_type: str = "ordinal",
    max_workers: int = 4,
    thresholds: GateThresholds | None = None,
    n_resamples: int = 10_000,
    n_simulations: int = 2_000,
    progress=None,
) -> PipelineResult:
    """
    Score items with a judge panel, then run the full reliability diagnostic.

    Requires at least two judges: agreement is a property of a pair, and a
    single judge scoring alone produces a number with nothing to check it
    against.
    """
    if len(judges) < 2:
        raise ValueError(
            "Reliability analysis needs at least two judges -- a lone judge's "
            "scores cannot be checked against anything."
        )

    panel = Panel(judges, rubric, max_workers=max_workers)
    panel_result = panel.run(items, repeats=repeats, progress=progress)

    judge_a, judge_b = panel_result.judge_labels[0], panel_result.judge_labels[1]
    first, second, kept = panel_result.complete_pairs(judge_a, judge_b)

    notes: list[str] = []
    if len(panel_result.judge_labels) > 2:
        notes.append(
            f"Panel has {len(panel_result.judge_labels)} judges; pairwise analysis "
            f"here covers {judge_a} and {judge_b}. Krippendorff's alpha over all "
            "judges is available via concord.krippendorff_alpha()."
        )

    if len(kept) < 2:
        raise ValueError(
            f"Only {len(kept)} item(s) were scored successfully by both judges. "
            "Agreement cannot be computed. Check the panel's failure rate and the "
            "judges' output format."
        )

    categories = rubric.valid_scores
    agreement = analyze_pair(
        first,
        second,
        scale_type=scale_type,  # type: ignore[arg-type]
        categories=categories,
        n_resamples=n_resamples,
    )

    power: PowerResult | None = None
    try:
        power = analyze_power(
            first, second, categories=categories, n_simulations=n_simulations
        )
    except ValueError as error:
        notes.append(f"Power analysis unavailable: {error}")

    stability: StabilityResult | None = None
    if repeats >= 2:
        matrix = panel_result.retest_matrix(judge_a)
        if len(matrix) >= 2:
            try:
                stability = analyze_stability(matrix)
            except ValueError as error:
                notes.append(f"Stability analysis unavailable: {error}")
        else:
            notes.append(
                f"Only {len(matrix)} item(s) were scored successfully in all "
                f"{repeats} repeats; stability needs at least 2."
            )
    else:
        notes.append(
            "Ran with repeats=1, so judge self-consistency was not measured. "
            "Use repeats=3 or more to measure it."
        )

    structure: DecompositionResult | None = None
    if scale_type in ("ordinal", "interval"):
        try:
            structure = decompose(first, second, judge_a, judge_b)
        except ValueError as error:
            notes.append(f"Decomposition unavailable: {error}")

    discrimination: DiscriminationResult | None = None
    try:
        discrimination = analyze_discrimination(first + second, categories)
    except ValueError as error:
        notes.append(f"Discrimination analysis unavailable: {error}")

    report = gate.evaluate(
        agreement,
        power,
        stability=stability,
        decomposition=structure,
        failure_rate=panel_result.failure_rate,
        discrimination=discrimination,
        thresholds=thresholds,
    )

    return PipelineResult(
        panel=panel_result,
        judge_a=judge_a,
        judge_b=judge_b,
        items_scored=kept,
        agreement=agreement,
        power=power,
        stability=stability,
        decomposition=structure,
        discrimination=discrimination,
        report=report,
        notes=notes,
    )
