"""
Concord -- a reliability layer for LLM-as-judge evaluation.

Evaluation pipelines that use a language model as a judge report a headline
number: an agreement coefficient, a pass rate, a rubric score. What they
rarely report is whether the judge underneath that number can be trusted --
whether it agrees with itself across runs, whether the sample was large
enough to distinguish the result from chance, whether the statistic even
matches the scale it was applied to.

Concord measures those things and, when they fall short, withholds the
headline number rather than laundering an unreliable measurement into an
apparently solid finding.

Typical use:

    from concord import analyze_pair, analyze_power, evaluate

    agreement = analyze_pair(judge_a, judge_b, scale_type="ordinal")
    power = analyze_power(judge_a, judge_b)
    report = evaluate(agreement, power)

    if report.may_report_headline:
        print(f"{report.headline_metric} = {report.headline_value:.4f}")
    else:
        print(report.render())
"""

from .gate import (
    Decision,
    Finding,
    GateReport,
    GateThresholds,
    Severity,
    evaluate,
)
from .metrics.agreement import (
    AgreementResult,
    analyze_pair,
    cohen_kappa,
    fleiss_kappa,
    krippendorff_alpha,
)
from .metrics.decomposition import DecompositionResult, decompose
from .metrics.power import (
    PowerResult,
    analyze_power,
    minimum_detectable_kappa,
    power_curve,
    required_sample_size,
)
from .metrics.selfpreference import (
    SelfPreferenceResult,
    probe_paired,
    probe_unpaired,
)
from .metrics.stability import (
    StabilityResult,
    analyze_stability,
    intraclass_correlation,
)
from .judges.client import OllamaClient, SimulatedClient, build_client
from .judges.judge import Judge, JudgeVerdict
from .judges.panel import Panel, PanelItem, PanelResult
from .judges.rubric import Rubric, RubricLevel, regulatory_coverage_rubric
from .pipeline import PipelineResult, run_pipeline
from .agents.adjudicator import Adjudication, Adjudicator
from .agents.controller import AdaptiveController, ControllerResult, ControllerStep
from .agents.evidence_auditor import AuditReport, EvidenceAuditor, Sufficiency
from .agents.rubric_critic import RubricCritic, RubricCritique
from .core.provenance import (
    CircularityError,
    InstrumentMismatchError,
    Provenance,
    RubricVersion,
    ScoreSet,
)
from .metrics.validity import (
    DiscriminationResult,
    PositionInvarianceResult,
    analyze_discrimination,
    analyze_position_invariance,
)

__version__ = "0.1.0"

__all__ = [
    "AgreementResult",
    "analyze_pair",
    "cohen_kappa",
    "fleiss_kappa",
    "krippendorff_alpha",
    "PowerResult",
    "analyze_power",
    "minimum_detectable_kappa",
    "power_curve",
    "required_sample_size",
    "DecompositionResult",
    "decompose",
    "StabilityResult",
    "analyze_stability",
    "intraclass_correlation",
    "SelfPreferenceResult",
    "probe_paired",
    "probe_unpaired",
    "Decision",
    "Finding",
    "GateReport",
    "GateThresholds",
    "Severity",
    "evaluate",
    # Judges
    "OllamaClient",
    "SimulatedClient",
    "build_client",
    "Judge",
    "JudgeVerdict",
    "Panel",
    "PanelItem",
    "PanelResult",
    "Rubric",
    "RubricLevel",
    "regulatory_coverage_rubric",
    # Pipeline
    "PipelineResult",
    "run_pipeline",
    # Agents
    "Adjudication",
    "Adjudicator",
    "AdaptiveController",
    "ControllerResult",
    "ControllerStep",
    "AuditReport",
    "EvidenceAuditor",
    "Sufficiency",
    "RubricCritic",
    "RubricCritique",
    # Core invariants
    "CircularityError",
    "InstrumentMismatchError",
    "Provenance",
    "RubricVersion",
    "ScoreSet",
    # Validity
    "DiscriminationResult",
    "PositionInvarianceResult",
    "analyze_discrimination",
    "analyze_position_invariance",
    "__version__",
]
