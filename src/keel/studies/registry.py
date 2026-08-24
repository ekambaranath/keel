"""
Published studies available for replication.

Each entry carries the ratings exactly as printed in the source paper,
along with the statistics that paper reported. Running a study first
reproduces the published numbers -- if that check fails, the transcription
is wrong and nothing downstream can be trusted -- and only then applies the
additional diagnostics.

That ordering is deliberate. A tool that reports a different number from
the paper it claims to analyse has no standing to comment on the paper's
methodology. Replication is the price of admission.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATA_DIRECTORY = Path(__file__).parent / "data"


@dataclass
class ReplicationCheck:
    """One published value compared against what this library computes."""

    name: str
    published: float
    computed: float
    tolerance: float

    @property
    def matches(self) -> bool:
        return abs(self.published - self.computed) <= self.tolerance

    def render(self) -> str:
        mark = "MATCH" if self.matches else "MISMATCH"
        return (
            f"  {self.name:24s} published {self.published:.4f}  "
            f"computed {self.computed:.4f}  [{mark}]"
        )


@dataclass
class Study:
    """A published rating study, loaded from disk."""

    id: str
    title: str
    authors: list[str]
    venue: str
    year: int
    doi: str
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def citation(self) -> str:
        names = ", ".join(self.authors)
        return f"{names} ({self.year}). {self.title}. {self.venue}. doi:{self.doi}"

    @property
    def item_names(self) -> list[str]:
        return [item["name"] for item in self.raw["items"]]

    def ratings(self, rater_key: str) -> list[int]:
        """Ratings from one judge, in the source table's row order."""
        if rater_key not in self.raw["raters"]:
            available = ", ".join(self.raw["raters"])
            raise KeyError(f"Unknown rater {rater_key!r}. Available: {available}")
        return [item[rater_key] for item in self.raw["items"]]

    def rater_labels(self) -> dict[str, str]:
        return {key: value["label"] for key, value in self.raw["raters"].items()}

    def rater_keys(self) -> list[str]:
        return list(self.raw["raters"])

    @property
    def measurement_level(self) -> str:
        return self.raw["design"]["measurement_level"]

    @property
    def categories_used(self) -> list[int]:
        return self.raw["design"]["categories_used"]

    @property
    def published_statistics(self) -> dict[str, float]:
        return self.raw["published_statistics"]

    @property
    def scale_note(self) -> str | None:
        return self.raw["design"].get("scale_note")


def available_studies() -> list[str]:
    """Identifiers of every study bundled with the library."""
    if not DATA_DIRECTORY.exists():
        return []
    return sorted(path.stem for path in DATA_DIRECTORY.glob("*.json"))


def load_study(study_id: str) -> Study:
    """Load a study by identifier."""
    path = DATA_DIRECTORY / f"{study_id}.json"
    if not path.exists():
        known = ", ".join(available_studies()) or "none installed"
        raise FileNotFoundError(f"No study named {study_id!r}. Available: {known}")

    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    return Study(
        id=payload["id"],
        title=payload["title"],
        authors=payload["authors"],
        venue=payload["venue"],
        year=payload["year"],
        doi=payload["doi"],
        raw=payload,
    )


def verify_replication(study: Study) -> list[ReplicationCheck]:
    """
    Recompute the study's published statistics from its transcribed ratings.

    Imported locally to keep this module free of a hard dependency on the
    metrics package at import time.
    """
    from ..metrics.agreement import (
        cohen_kappa,
        cohen_kappa_standard_error_null,
        confusion_matrix,
    )
    import numpy as np
    from scipy import stats

    keys = study.rater_keys()
    if len(keys) != 2:
        raise ValueError(
            f"Replication currently supports two-rater studies; {study.id} has {len(keys)}."
        )

    first = study.ratings(keys[0])
    second = study.ratings(keys[1])
    targets = study.raw["replication_targets"]
    tolerance = float(targets.get("tolerance", 0.001))

    matrix, _ = confusion_matrix(first, second, study.categories_used)
    observed_agreement = float(np.trace(matrix))
    kappa = cohen_kappa(first, second, study.categories_used)

    checks = [
        ReplicationCheck(
            "observed agreement",
            float(targets["observed_agreement"]),
            observed_agreement,
            tolerance,
        ),
        ReplicationCheck(
            "Cohen's kappa", float(targets["cohens_kappa"]), kappa, tolerance
        ),
    ]

    if "p_value" in targets:
        se = cohen_kappa_standard_error_null(first, second, study.categories_used)
        p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(kappa / se))))
        checks.append(
            ReplicationCheck("p-value", float(targets["p_value"]), p_value, tolerance)
        )

    return checks
