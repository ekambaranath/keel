"""
Panel orchestration: many judges, many items, repeated runs.

This is the layer that turns individual judge calls into something the
reliability machinery can analyse. It runs every judge over every item,
optionally several times, and assembles the results into the matrices the
agreement, stability, and decomposition modules expect.

Three design decisions carry most of the weight.

**Failures are data, not gaps.** When a judge cannot produce a parseable
score, the item is recorded as a failure and the failure rate is reported.
Quietly dropping such items biases the surviving sample toward whatever the
judge found easy, and the agreement statistic computed on that remainder
inherits the bias with no trace. A panel with a 30% failure rate is
unreliable in a way no kappa will reveal.

**Repeats measure self-consistency.** Running each judge over each item more
than once turns test-retest stability from an assumption into a measurement.
This is the check most LLM-as-judge pipelines skip, and it is the one that
most often fails: a judge that disagrees with itself cannot agree with
anyone else.

**Concurrency is bounded and ordered.** Requests run in a thread pool
because they are IO-bound on the model server, but results are reassembled
in deterministic item order so that two runs of the same panel produce
comparable matrices.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .judge import Judge, JudgeVerdict
from .rubric import Rubric


@dataclass
class PanelItem:
    """One thing to be scored."""

    name: str
    context: str


@dataclass
class PanelResult:
    """Everything a panel run produced."""

    judge_labels: list[str]
    item_names: list[str]
    repeats: int
    # verdicts[judge_label][item_name] -> list of verdicts, one per repeat
    verdicts: dict[str, dict[str, list[JudgeVerdict]]] = field(default_factory=dict)

    # ---------------------------------------------------------------- stats

    @property
    def total_calls(self) -> int:
        return len(self.judge_labels) * len(self.item_names) * self.repeats

    @property
    def failure_count(self) -> int:
        return sum(
            1
            for judge in self.verdicts.values()
            for runs in judge.values()
            for verdict in runs
            if not verdict.ok
        )

    @property
    def failure_rate(self) -> float:
        return self.failure_count / self.total_calls if self.total_calls else 0.0

    @property
    def total_latency_seconds(self) -> float:
        return sum(
            verdict.latency_seconds
            for judge in self.verdicts.values()
            for runs in judge.values()
            for verdict in runs
        )

    @property
    def repair_count(self) -> int:
        """Calls that needed more than one attempt."""
        return sum(
            1
            for judge in self.verdicts.values()
            for runs in judge.values()
            for verdict in runs
            if verdict.attempts > 1
        )

    def parse_method_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for judge in self.verdicts.values():
            for runs in judge.values():
                for verdict in runs:
                    counts[verdict.parse_method] = counts.get(verdict.parse_method, 0) + 1
        return counts

    def failure_rate_by_judge(self) -> dict[str, float]:
        rates = {}
        for label, items in self.verdicts.items():
            runs = [v for run_list in items.values() for v in run_list]
            failures = sum(1 for v in runs if not v.ok)
            rates[label] = failures / len(runs) if runs else 0.0
        return rates

    # ------------------------------------------------------------ matrices

    def scores(self, judge_label: str, repeat_index: int = 0) -> list[int | None]:
        """One judge's scores across all items, for a single repeat."""
        if judge_label not in self.verdicts:
            available = ", ".join(self.judge_labels)
            raise KeyError(f"Unknown judge {judge_label!r}. Available: {available}")

        column: list[int | None] = []
        for item in self.item_names:
            runs = self.verdicts[judge_label].get(item, [])
            if repeat_index < len(runs) and runs[repeat_index].ok:
                column.append(runs[repeat_index].score)
            else:
                column.append(None)
        return column

    def complete_pairs(
        self, judge_a: str, judge_b: str, repeat_index: int = 0
    ) -> tuple[list[int], list[int], list[str]]:
        """
        Items both judges scored successfully, plus the item names kept.

        Agreement statistics need complete pairs. Returning the retained item
        names alongside the scores makes the exclusion visible rather than
        implicit.
        """
        first = self.scores(judge_a, repeat_index)
        second = self.scores(judge_b, repeat_index)

        kept_a: list[int] = []
        kept_b: list[int] = []
        kept_names: list[str] = []
        for name, left, right in zip(self.item_names, first, second):
            if left is not None and right is not None:
                kept_a.append(left)
                kept_b.append(right)
                kept_names.append(name)
        return kept_a, kept_b, kept_names

    def retest_matrix(self, judge_label: str) -> list[list[float]]:
        """
        Items x repeats matrix for one judge, for stability analysis.

        Only items scored successfully in every repeat are included, since
        ICC requires a complete matrix.
        """
        if self.repeats < 2:
            raise ValueError(
                f"Stability needs at least 2 repeats; this panel ran {self.repeats}. "
                "Re-run with repeats=3 or more."
            )

        matrix: list[list[float]] = []
        for item in self.item_names:
            runs = self.verdicts[judge_label].get(item, [])
            if len(runs) == self.repeats and all(v.ok for v in runs):
                matrix.append([float(v.score) for v in runs])
        return matrix

    def summary(self) -> str:
        lines = [
            f"Judges: {', '.join(self.judge_labels)}",
            f"Items: {len(self.item_names)}   Repeats: {self.repeats}   "
            f"Calls: {self.total_calls}",
            f"Failures: {self.failure_count} ({self.failure_rate:.1%})",
            f"Repairs needed: {self.repair_count}",
            f"Total model time: {self.total_latency_seconds:.1f}s",
        ]
        methods = self.parse_method_counts()
        if methods:
            rendered = ", ".join(f"{k}={v}" for k, v in sorted(methods.items()))
            lines.append(f"Parse methods: {rendered}")
        return "\n".join(lines)


class Panel:
    """A set of judges scoring a shared set of items against one rubric."""

    def __init__(
        self,
        judges: Sequence[Judge],
        rubric: Rubric,
        max_workers: int = 4,
    ):
        if not judges:
            raise ValueError("A panel needs at least one judge.")

        labels = [judge.label for judge in judges]
        if len(set(labels)) != len(labels):
            raise ValueError(
                f"Judge labels must be unique; got {labels}. Pass label= to "
                "distinguish two judges using the same model."
            )

        self.judges = list(judges)
        self.rubric = rubric
        self.max_workers = max(1, max_workers)

    def run(
        self,
        items: Sequence[PanelItem],
        repeats: int = 1,
        progress: Callable[[int, int], None] | None = None,
    ) -> PanelResult:
        """
        Score every item with every judge, `repeats` times each.

        Calls are dispatched concurrently but results are keyed by
        (judge, item, repeat) and reassembled in the original item order, so
        the output is independent of completion order.
        """
        if not items:
            raise ValueError("Cannot run a panel with no items.")
        if repeats < 1:
            raise ValueError("repeats must be at least 1.")

        item_list = list(items)
        result = PanelResult(
            judge_labels=[judge.label for judge in self.judges],
            item_names=[item.name for item in item_list],
            repeats=repeats,
            verdicts={
                judge.label: {item.name: [] for item in item_list}
                for judge in self.judges
            },
        )

        tasks = [
            (judge, item, repeat)
            for judge in self.judges
            for item in item_list
            for repeat in range(repeats)
        ]
        total = len(tasks)
        completed = 0

        # Keyed collection, so out-of-order completion cannot scramble repeats.
        collected: dict[tuple[str, str, int], JudgeVerdict] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._score_one, judge, item, repeat): (
                    judge.label,
                    item.name,
                    repeat,
                )
                for judge, item, repeat in tasks
            }
            for future in as_completed(futures):
                key = futures[future]
                collected[key] = future.result()
                completed += 1
                if progress:
                    progress(completed, total)

        for (judge_label, item_name, repeat), verdict in sorted(
            collected.items(), key=lambda entry: entry[0][2]
        ):
            result.verdicts[judge_label][item_name].append(verdict)

        return result

    def _score_one(self, judge: Judge, item: PanelItem, repeat: int) -> JudgeVerdict:
        """
        Score one item once, converting any unexpected exception into a
        recorded failure.

        A thread pool that lets exceptions escape loses the whole run over one
        bad item. Recording the failure keeps the rest of the panel intact and
        keeps the failure visible in the failure rate.
        """
        # Vary the prompt context slightly per repeat so a deterministic
        # backend does not collapse repeated runs into an identical call.
        context = item.context if repeat == 0 else f"{item.context}\n[run {repeat + 1}]"
        try:
            return judge.score_item(item.name, context)
        except Exception as error:  # noqa: BLE001 - recorded rather than raised
            return JudgeVerdict(
                judge=judge.label,
                item_name=item.name,
                score=None,
                justification=None,
                ok=False,
                attempts=0,
                parse_method="none",
                latency_seconds=0.0,
                error=f"{type(error).__name__}: {error}",
            )
