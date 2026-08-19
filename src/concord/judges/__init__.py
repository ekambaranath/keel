"""LLM judge orchestration: clients, rubrics, single judges, and panels."""

from .client import ModelResponse, OllamaClient, SimulatedClient, build_client
from .judge import Judge, JudgeVerdict, build_judge_graph
from .panel import Panel, PanelItem, PanelResult
from .rubric import (
    ParsedScore,
    Rubric,
    RubricLevel,
    build_prompt,
    build_repair_prompt,
    parse_response,
    regulatory_coverage_rubric,
)

__all__ = [
    "ModelResponse",
    "OllamaClient",
    "SimulatedClient",
    "build_client",
    "Judge",
    "JudgeVerdict",
    "build_judge_graph",
    "Panel",
    "PanelItem",
    "PanelResult",
    "ParsedScore",
    "Rubric",
    "RubricLevel",
    "build_prompt",
    "build_repair_prompt",
    "parse_response",
    "regulatory_coverage_rubric",
]
