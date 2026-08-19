"""
Command-line interface.

Three commands:

    concord studies              list the bundled studies
    concord replicate <study>    reproduce a study's published statistics,
                                 then run the full reliability diagnostic
    concord analyze <file.json>  run the diagnostic on your own ratings

`replicate` always reproduces the published numbers before it says anything
else. If that step fails, it stops -- a tool that computes a different value
from the paper it is analysing has no standing to comment on the paper.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import gate
from .metrics.agreement import analyze_pair
from .metrics.decomposition import decompose
from .metrics.power import analyze_power
from .metrics.stability import analyze_stability
from .studies.registry import (
    available_studies,
    load_study,
    verify_replication,
)

RULE = "=" * 74
THIN = "-" * 74


def _print_header(text: str) -> None:
    print(RULE)
    print(text)
    print(RULE)


def command_studies(_: argparse.Namespace) -> int:
    studies = available_studies()
    if not studies:
        print("No studies bundled.")
        return 0

    print("Bundled studies:\n")
    for study_id in studies:
        study = load_study(study_id)
        print(f"  {study_id}")
        print(f"      {study.title}")
        print(f"      {', '.join(study.authors)} ({study.year})")
        print()
    return 0


def command_replicate(args: argparse.Namespace) -> int:
    try:
        study = load_study(args.study)
    except FileNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    _print_header(f"REPLICATION: {study.id}")
    print(study.citation)
    print()

    # --- Step 1: reproduce what the paper reported -------------------------
    print("STEP 1 -- Reproducing published statistics")
    print(THIN)
    checks = verify_replication(study)
    for check in checks:
        print(check.render())

    if not all(check.matches for check in checks):
        print()
        print("Replication FAILED. The transcribed ratings do not reproduce the")
        print("published statistics, so no further analysis is warranted.")
        return 1

    print()
    print("Replication exact. Proceeding to reliability diagnostics.")
    print()

    keys = study.rater_keys()
    labels = study.rater_labels()
    first = study.ratings(keys[0])
    second = study.ratings(keys[1])

    # --- Step 2: statistic appropriate to the scale ------------------------
    print("STEP 2 -- Selecting a statistic appropriate to the scale")
    print(THIN)
    if study.scale_note:
        print(f"Scale note: {study.scale_note}")
        print()

    as_nominal = analyze_pair(
        first, second, scale_type="nominal", categories=study.categories_used,
        n_resamples=args.resamples,
    )
    as_ordinal = analyze_pair(
        first, second, scale_type="ordinal", categories=study.categories_used,
        n_resamples=args.resamples,
    )

    print(f"  Unweighted (treats scale as nominal): {as_nominal.value:.4f} "
          f"({as_nominal.interpretation()})")
    print(f"  Quadratic-weighted (ordinal):         {as_ordinal.value:.4f} "
          f"({as_ordinal.interpretation()})")
    print()
    print("  The rubric defines ordered levels, so a one-step disagreement is a")
    print("  near miss and a three-step disagreement is not. Unweighted kappa scores")
    print("  them identically; the weighted form preserves that ordering.")

    # Robustness to the scale ambiguity, when the study records both readings.
    full_scale = study.raw["design"].get("categories_full_rubric")
    if full_scale and set(full_scale) != set(study.categories_used):
        widened = analyze_pair(
            first, second, scale_type="ordinal", categories=full_scale,
            n_resamples=200,
        )
        print()
        print(f"  Robustness: computed over the full {min(full_scale)}-{max(full_scale)} "
              f"rubric instead of only the levels used, the weighted value is "
              f"{widened.value:.4f}")
        print("  -- unchanged, because unused end categories contribute nothing to")
        print("  either observed or expected disagreement.")
    print()

    # --- Step 3: full diagnostic -------------------------------------------
    print("STEP 3 -- Reliability diagnostic")
    print(THIN)
    power = analyze_power(
        first, second, categories=study.categories_used, n_simulations=args.simulations
    )
    structure = decompose(first, second, labels[keys[0]], labels[keys[1]])
    report = gate.evaluate(as_ordinal, power, decomposition=structure)
    print(report.render())
    print()

    print("STEP 4 -- Disagreement structure")
    print(THIN)
    print(structure.summary())
    for note in structure.notes:
        print(f"  note: {note}")

    return 0


def command_analyze(args: argparse.Namespace) -> int:
    path = Path(args.ratings)
    if not path.exists():
        print(f"error: no such file: {path}", file=sys.stderr)
        return 1

    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as error:
        print(f"error: {path} is not valid JSON: {error}", file=sys.stderr)
        return 1

    for required in ("rater_a", "rater_b"):
        if required not in payload:
            print(
                f"error: {path} must contain '{required}'. Expected shape:\n"
                '  {"rater_a": [...], "rater_b": [...], "scale_type": "ordinal"}',
                file=sys.stderr,
            )
            return 1

    first = payload["rater_a"]
    second = payload["rater_b"]
    scale_type = payload.get("scale_type", "ordinal")
    categories = payload.get("categories")

    _print_header("RELIABILITY DIAGNOSTIC")
    print(f"Source: {path}")
    print(f"Items: {len(first)}   Scale: {scale_type}")
    print()

    try:
        agreement = analyze_pair(
            first, second, scale_type=scale_type, categories=categories,
            n_resamples=args.resamples,
        )
        power = analyze_power(
            first, second, categories=categories, n_simulations=args.simulations
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    structure = None
    if scale_type in ("ordinal", "interval"):
        try:
            structure = decompose(
                first,
                second,
                payload.get("label_a", "rater_a"),
                payload.get("label_b", "rater_b"),
            )
        except ValueError:
            structure = None

    stability = None
    if "retest" in payload:
        try:
            stability = analyze_stability(payload["retest"])
        except ValueError as error:
            print(f"warning: retest data unusable ({error})\n", file=sys.stderr)

    report = gate.evaluate(
        agreement, power, stability=stability, decomposition=structure
    )
    print(report.render())

    if structure is not None:
        print()
        print("Disagreement structure")
        print(THIN)
        print(structure.summary())

    return 0 if report.may_report_headline else 2


def command_panel(args: argparse.Namespace) -> int:
    """Run a live judge panel and certify its reliability."""
    from .judges.client import build_client
    from .judges.judge import Judge
    from .judges.panel import PanelItem
    from .judges.rubric import Rubric, regulatory_coverage_rubric
    from .pipeline import run_pipeline

    path = Path(args.config)
    if not path.exists():
        print(f"error: no such file: {path}", file=sys.stderr)
        return 1

    try:
        with path.open(encoding="utf-8") as handle:
            config = json.load(handle)
    except json.JSONDecodeError as error:
        print(f"error: {path} is not valid JSON: {error}", file=sys.stderr)
        return 1

    if "items" not in config:
        print(f"error: {path} must contain 'items'.", file=sys.stderr)
        return 1

    items = [
        PanelItem(name=entry["name"], context=entry.get("context", entry["name"]))
        for entry in config["items"]
    ]

    if "rubric" in config:
        rubric = Rubric.from_dict(config["rubric"])
    else:
        rubric = regulatory_coverage_rubric(
            config.get("criterion", "How well is this risk addressed?")
        )

    backend = args.backend or config.get("backend", "simulated")
    judge_configs = config.get(
        "judges",
        [{"model": "granite3.3:8b", "label": "granite-a"},
         {"model": "granite3.3:2b", "label": "granite-b"}],
    )

    _print_header("JUDGE PANEL")
    print(f"Backend: {backend}   Rubric: {rubric.name}")
    print(f"Items: {len(items)}   Repeats: {args.repeats}")
    print()

    judges = []
    for index, entry in enumerate(judge_configs):
        model = entry.get("model", "granite3.3:8b")
        label = entry.get("label", model)
        client = build_client(
            backend,
            model=model,
            host=args.host,
            **({"seed": entry.get("seed", index + 1)} if backend == "simulated" else {}),
        )

        if backend == "ollama":
            healthy, message = client.health_check()
            print(f"  {label}: {message}")
            if not healthy:
                print("\nerror: cannot proceed without a working model backend.",
                      file=sys.stderr)
                return 1
        judges.append(Judge(client, rubric, max_attempts=args.max_attempts, label=label))

    if backend == "ollama":
        print()

    def progress(done: int, total: int) -> None:
        if done % max(1, total // 10) == 0 or done == total:
            print(f"  scoring... {done}/{total}", end="\r", flush=True)

    try:
        result = run_pipeline(
            judges,
            rubric,
            items,
            repeats=args.repeats,
            max_workers=args.workers,
            n_resamples=args.resamples,
            n_simulations=args.simulations,
            progress=progress if not args.quiet else None,
        )
    except ValueError as error:
        print(f"\nerror: {error}", file=sys.stderr)
        return 1

    print(" " * 40, end="\r")
    print(result.render())

    return 0 if result.report.may_report_headline else 2


def command_auto(args: argparse.Namespace) -> int:
    """Run the adaptive controller: diagnose, plan, act, repeat."""
    from .agents.adjudicator import Adjudicator
    from .agents.controller import AdaptiveController
    from .agents.evidence_auditor import EvidenceAuditor
    from .agents.rubric_critic import RubricCritic
    from .judges.client import build_client
    from .judges.judge import Judge
    from .judges.panel import PanelItem
    from .judges.rubric import Rubric, regulatory_coverage_rubric

    path = Path(args.config)
    if not path.exists():
        print(f"error: no such file: {path}", file=sys.stderr)
        return 1

    try:
        with path.open(encoding="utf-8") as handle:
            config = json.load(handle)
    except json.JSONDecodeError as error:
        print(f"error: {path} is not valid JSON: {error}", file=sys.stderr)
        return 1

    if "items" not in config:
        print(f"error: {path} must contain 'items'.", file=sys.stderr)
        return 1

    def to_items(entries) -> list[PanelItem]:
        return [
            PanelItem(name=entry["name"], context=entry.get("context", entry["name"]))
            for entry in entries
        ]

    items = to_items(config["items"])
    reserve = to_items(config.get("reserve", []))

    rubric = (
        Rubric.from_dict(config["rubric"])
        if "rubric" in config
        else regulatory_coverage_rubric(
            config.get("criterion", "How well is this risk addressed?")
        )
    )

    backend = args.backend or config.get("backend", "simulated")
    judge_configs = config.get(
        "judges",
        [{"model": "granite3.3:8b", "label": "granite-a"},
         {"model": "granite3.3:2b", "label": "granite-b"}],
    )

    _print_header("ADAPTIVE CONTROLLER")
    print(f"Backend: {backend}   Rubric: {rubric.name}")
    print(f"Starting items: {len(items)}   Reserve: {len(reserve)}   "
          f"Max iterations: {args.max_iterations}")
    print()

    def make_client(model: str, seed: int):
        extra = {"seed": seed} if backend == "simulated" else {}
        return build_client(backend, model=model, host=args.host, **extra)

    judges = []
    for index, entry in enumerate(judge_configs):
        model = entry.get("model", "granite3.3:8b")
        label = entry.get("label", model)
        client = make_client(model, entry.get("seed", index + 1))
        if backend == "ollama":
            healthy, message = client.health_check()
            print(f"  {label}: {message}")
            if not healthy:
                print("\nerror: cannot proceed without a working backend.", file=sys.stderr)
                return 1
        judges.append(Judge(client, rubric, max_attempts=args.max_attempts, label=label))

    adjudicator = None
    if not args.no_adjudicator:
        adjudicator = Adjudicator(
            make_client(config.get("adjudicator_model", judge_configs[0].get(
                "model", "granite3.3:8b")), 99),
            rubric,
        )

    critic = None
    if not args.no_critic:
        critic = RubricCritic(
            make_client(config.get("critic_model", judge_configs[0].get(
                "model", "granite3.3:8b")), 88)
        )

    auditor = None
    if not args.no_auditor:
        auditor = EvidenceAuditor(
            make_client(config.get("auditor_model", judge_configs[0].get(
                "model", "granite3.3:8b")), 66),
            rubric.criterion,
        )

    planner_client = None
    if not args.no_planner:
        planner_client = make_client(
            config.get("planner_model", judge_configs[0].get("model", "granite3.3:8b")), 77
        )

    if backend == "ollama":
        print()

    controller = AdaptiveController(
        judges,
        rubric,
        planner_client=planner_client,
        adjudicator=adjudicator,
        critic=critic,
        auditor=auditor,
        max_iterations=args.max_iterations,
        items_per_expansion=args.expand_by,
        n_resamples=args.resamples,
        n_simulations=args.simulations,
    )

    try:
        result = controller.run(items, reserve=reserve, repeats=args.repeats)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(result.render())
    return 0 if result.goal_met else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="concord",
        description="Reliability diagnostics for LLM-as-judge evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    listing = subparsers.add_parser("studies", help="list bundled studies")
    listing.set_defaults(handler=command_studies)

    replicate = subparsers.add_parser(
        "replicate", help="reproduce a published study, then diagnose it"
    )
    replicate.add_argument("study", help="study identifier (see: concord studies)")
    replicate.add_argument("--resamples", type=int, default=10_000,
                            help="bootstrap resamples (default: 10000)")
    replicate.add_argument("--simulations", type=int, default=2_000,
                            help="power simulations (default: 2000)")
    replicate.set_defaults(handler=command_replicate)

    analyze = subparsers.add_parser("analyze", help="diagnose your own ratings")
    analyze.add_argument("ratings", help="path to a JSON file of ratings")
    analyze.add_argument("--resamples", type=int, default=10_000)
    analyze.add_argument("--simulations", type=int, default=2_000)
    analyze.set_defaults(handler=command_analyze)

    panel = subparsers.add_parser(
        "panel", help="run a live judge panel, then certify its reliability"
    )
    panel.add_argument("config", help="path to a JSON panel configuration")
    panel.add_argument(
        "--backend",
        choices=["ollama", "simulated"],
        default=None,
        help="model backend (default: from config, else 'simulated')",
    )
    panel.add_argument("--host", default="http://localhost:11434",
                        help="Ollama host (default: http://localhost:11434)")
    panel.add_argument("--repeats", type=int, default=3,
                        help="runs per judge per item, for stability (default: 3)")
    panel.add_argument("--max-attempts", type=int, default=2,
                        help="attempts per score before giving up (default: 2)")
    panel.add_argument("--workers", type=int, default=4,
                        help="concurrent requests (default: 4)")
    panel.add_argument("--resamples", type=int, default=10_000)
    panel.add_argument("--simulations", type=int, default=2_000)
    panel.add_argument("--quiet", action="store_true", help="suppress progress output")
    panel.set_defaults(handler=command_panel)

    auto = subparsers.add_parser(
        "auto", help="adaptively pursue a reportable metric (agent loop)"
    )
    auto.add_argument("config", help="path to a JSON panel configuration")
    auto.add_argument("--backend", choices=["ollama", "simulated"], default=None)
    auto.add_argument("--host", default="http://localhost:11434")
    auto.add_argument("--repeats", type=int, default=2,
                       help="starting runs per judge per item (default: 2)")
    auto.add_argument("--max-iterations", type=int, default=6,
                       help="controller iteration budget (default: 6)")
    auto.add_argument("--expand-by", type=int, default=6,
                       help="items added per expansion (default: 6)")
    auto.add_argument("--max-attempts", type=int, default=2)
    auto.add_argument("--no-planner", action="store_true",
                       help="use the deterministic policy instead of a planner model")
    auto.add_argument("--no-adjudicator", action="store_true",
                       help="disable disagreement adjudication")
    auto.add_argument("--no-critic", action="store_true",
                       help="disable rubric refinement")
    auto.add_argument("--no-auditor", action="store_true",
                       help="disable evidence sufficiency auditing")
    auto.add_argument("--resamples", type=int, default=4_000)
    auto.add_argument("--simulations", type=int, default=800)
    auto.set_defaults(handler=command_auto)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
