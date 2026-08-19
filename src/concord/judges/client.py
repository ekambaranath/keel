"""
Model clients for the judge panel.

Two backends:

  OllamaClient      Talks to a local Ollama server. This is what runs in
                    anger -- point it at granite3.3:8b or whatever you have
                    pulled, and it makes real HTTP calls to /api/generate.

  SimulatedClient   Produces deterministic, judge-shaped responses without
                    any server. Not a stand-in for real judgment -- it
                    exists so the orchestration, parsing, retry, and
                    reliability machinery can be exercised and tested
                    offline, in CI, and on machines that have never run a
                    model.

The simulator deliberately misbehaves some of the time: it emits chatty
preambles, occasional out-of-range scores, and the odd unparseable reply.
A judge harness that has only ever been tested against well-formed output
will fall over the first time a real model decides to explain itself before
answering.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ModelResponse:
    """One completion, successful or not."""

    text: str
    model: str
    latency_seconds: float
    ok: bool = True
    error: str | None = None


class ModelClient(Protocol):
    """Minimal interface a judge needs from a model backend."""

    name: str

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        ...


# --------------------------------------------------------------------------
# Real Ollama
# --------------------------------------------------------------------------


@dataclass
class OllamaClient:
    """
    Client for a local Ollama server.

    Defaults to IBM's Granite. Temperature defaults to 0 because a judge
    should be as reproducible as the backend allows -- but note that
    temperature 0 does not guarantee determinism on all hardware, which is
    exactly why the panel measures test-retest stability rather than
    assuming it.
    """

    model: str = "granite3.3:8b"
    host: str = "http://localhost:11434"
    temperature: float = 0.0
    timeout_seconds: int = 120
    num_predict: int = 300
    name: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self.name = self.model

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        import requests

        started = time.monotonic()
        payload = {
            "model": self.model,
            "prompt": user_prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        }

        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            body = response.json()
        except requests.exceptions.ConnectionError:
            return ModelResponse(
                text="",
                model=self.model,
                latency_seconds=time.monotonic() - started,
                ok=False,
                error=(
                    f"Could not reach Ollama at {self.host}. Start it with "
                    "`ollama serve`, and confirm the model is pulled with "
                    f"`ollama pull {self.model}`."
                ),
            )
        except requests.exceptions.Timeout:
            return ModelResponse(
                text="",
                model=self.model,
                latency_seconds=time.monotonic() - started,
                ok=False,
                error=f"Ollama timed out after {self.timeout_seconds}s.",
            )
        except Exception as error:  # noqa: BLE001 - surfaced to the caller as data
            return ModelResponse(
                text="",
                model=self.model,
                latency_seconds=time.monotonic() - started,
                ok=False,
                error=f"{type(error).__name__}: {error}",
            )

        return ModelResponse(
            text=body.get("response", ""),
            model=self.model,
            latency_seconds=time.monotonic() - started,
            ok=True,
        )

    def health_check(self) -> tuple[bool, str]:
        """Check the server is up and the model is pulled."""
        import requests

        try:
            response = requests.get(f"{self.host}/api/tags", timeout=10)
            response.raise_for_status()
            available = [m["name"] for m in response.json().get("models", [])]
        except Exception as error:  # noqa: BLE001
            return False, (
                f"Ollama not reachable at {self.host} ({type(error).__name__}). "
                "Start it with `ollama serve`."
            )

        # Ollama reports names as "granite3.3:8b"; accept a bare-name match too.
        base = self.model.split(":")[0]
        if not any(name == self.model or name.split(":")[0] == base for name in available):
            listing = ", ".join(available) if available else "none"
            return False, (
                f"Model {self.model!r} is not pulled. Available: {listing}. "
                f"Run `ollama pull {self.model}`."
            )
        return True, f"Ollama reachable; {self.model} available."


# --------------------------------------------------------------------------
# Offline simulator
# --------------------------------------------------------------------------


@dataclass
class SimulatedClient:
    """
    Deterministic judge-shaped responses, no server required.

    Scores are derived by hashing the item text together with the model name
    and a seed, so the same inputs always yield the same output while
    different models disagree in a stable, reproducible way.

    `leniency` shifts a model's scores up or down, letting you construct
    panels with a known calibration offset -- useful for checking that the
    decomposition module actually detects one.

    `noise` is the probability that a repeated call drifts by one level,
    which is what makes test-retest stability measurable in the demo.
    """

    model: str = "simulated"
    leniency: int = 0
    noise: float = 0.0
    malformed_rate: float = 0.08
    seed: int = 20250817
    name: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self.name = self.model

    def _hash_unit(self, *parts: str) -> float:
        """Stable pseudo-random float in [0, 1) from the given parts."""
        digest = hashlib.sha256("||".join(parts).encode("utf-8")).hexdigest()
        return int(digest[:12], 16) / float(16**12)

    def _base_identity(self, user_prompt: str) -> str:
        """
        The prompt stripped of run-specific markers.

        The panel appends a per-repeat marker so that deterministic backends
        do not collapse repeated calls. For the simulator that marker must be
        excluded from the base score, or every repeat would draw an entirely
        independent value and test-retest stability would be near zero by
        construction -- which is not how a real judge at low temperature
        behaves. Real judges mostly repeat exactly and drift occasionally.
        """
        lines = [
            line
            for line in user_prompt.split("\n")
            if not line.strip().startswith("[run ")
        ]
        return "\n".join(lines)

    def generate(self, system_prompt: str, user_prompt: str) -> ModelResponse:
        started = time.monotonic()

        # Callers ask for three different response shapes. A simulator that
        # only ever emits score JSON would silently force the adjudicator and
        # planner down their fallback paths, so those code paths would never
        # actually be exercised in a demo or test run.
        role = self._detect_role(system_prompt)
        if role == "adjudicator":
            return self._adjudication_response(user_prompt, started)
        if role == "planner":
            return self._plan_response(user_prompt, started)
        if role == "auditor":
            return self._audit_response(user_prompt, started)
        if role == "critic":
            return self._critic_response(user_prompt, started)

        return self._score_response(user_prompt, started)

    @staticmethod
    def _detect_role(system_prompt: str) -> str:
        lowered = system_prompt.lower()
        if "adjudicating" in lowered:
            return "adjudicator"
        if "controller of an evaluation panel" in lowered:
            return "planner"
        if "adequate to score a topic" in lowered:
            return "auditor"
        if "diagnose scoring rubrics" in lowered:
            return "critic"
        return "judge"

    def _adjudication_response(self, user_prompt: str, started: float) -> ModelResponse:
        """Resolve toward one of the two disputed scores, or escalate."""
        identity = self._base_identity(user_prompt)
        draw = self._hash_unit("adjudicate", self.model, str(self.seed), identity)

        disputed = [
            int(match)
            for match in re.findall(r"scored (\d+)", user_prompt)
        ]

        if draw < 0.30 or len(disputed) < 2:
            payload = {
                "action": "escalate",
                "score": None,
                "reason": "Both readings are defensible under the current anchors.",
            }
        else:
            chosen = disputed[0] if draw < 0.65 else disputed[1]
            payload = {
                "action": "resolve",
                "score": chosen,
                "reason": "One justification maps more directly onto the anchor wording.",
            }

        return ModelResponse(
            text=json.dumps(payload),
            model=self.model,
            latency_seconds=time.monotonic() - started,
            ok=True,
        )

    def _plan_response(self, user_prompt: str, started: float) -> ModelResponse:
        """Pick an applicable action, preferring the one the prompt offers first."""
        match = re.search(r"Actions currently applicable:\s*(.+)", user_prompt)
        applicable = (
            [token.strip() for token in match.group(1).split(",")] if match else ["stop"]
        )
        applicable = [token for token in applicable if token] or ["stop"]

        # Prefer a remedial action over stopping while one is available.
        remedial = [action for action in applicable if action != "stop"]
        draw = self._hash_unit("plan", self.model, str(self.seed), user_prompt)
        if remedial:
            chosen = remedial[int(draw * len(remedial)) % len(remedial)]
        else:
            chosen = "stop"

        payload = {
            "action": chosen,
            "reason": f"Selected {chosen} to address the current blocking finding.",
        }
        return ModelResponse(
            text=json.dumps(payload),
            model=self.model,
            latency_seconds=time.monotonic() - started,
            ok=True,
        )

    def _audit_response(self, user_prompt: str, started: float) -> ModelResponse:
        """Rule on evidence sufficiency; a minority of items come back absent."""
        draw = self._hash_unit("audit", self.model, str(self.seed), self._base_identity(user_prompt))
        if draw < 0.12:
            payload = {"sufficiency": "absent", "reason": "The evidence does not address this topic."}
        elif draw < 0.30:
            payload = {"sufficiency": "thin", "reason": "The topic is touched on only in passing."}
        else:
            payload = {"sufficiency": "sufficient", "reason": "The evidence directly addresses the topic."}
        return ModelResponse(text=json.dumps(payload), model=self.model,
                             latency_seconds=time.monotonic() - started, ok=True)

    def _critic_response(self, user_prompt: str, started: float) -> ModelResponse:
        """Diagnose anchors vs evidence, proposing wording for the disputed boundary."""
        draw = self._hash_unit("critic", self.model, str(self.seed), user_prompt)
        match = re.search(r"concentrate on the (\d+)/(\d+) boundary", user_prompt)
        if draw < 0.35 or not match:
            payload = {"diagnosis": "evidence",
                       "reason": "The evaluators read the source differently; the anchors are clear.",
                       "revisions": []}
        else:
            low, high = int(match.group(1)), int(match.group(2))
            payload = {
                "diagnosis": "anchors",
                "reason": f"The boundary between levels {low} and {high} is not testable as written.",
                "revisions": [
                    {"score": low, "anchor": f"Level {low}: names the issue with at least one concrete example, but specifies no mitigation or standard."},
                    {"score": high, "anchor": f"Level {high}: names at least one specific mitigation, standard, or procedure by which compliance could be checked."},
                ],
            }
        return ModelResponse(text=json.dumps(payload), model=self.model,
                             latency_seconds=time.monotonic() - started, ok=True)

    def _score_response(self, user_prompt: str, started: float) -> ModelResponse:
        identity = self._base_identity(user_prompt)

        # The item drives the score, not the model. Two competent judges
        # applying the same rubric to the same evidence should mostly agree;
        # a simulator whose judges score independently would produce
        # chance-level agreement and misrepresent what a real panel does.
        item_draw = self._hash_unit("item", identity)

        if item_draw < 0.10:
            score = 0
        elif item_draw < 0.32:
            score = 1
        elif item_draw < 0.70:
            score = 2
        elif item_draw < 0.92:
            score = 3
        else:
            score = 4

        # Model-specific perturbation: judges differ on a minority of items,
        # which is what leaves something for the agreement statistic to find.
        disagree_draw = self._hash_unit("disagree", self.model, str(self.seed), identity)
        if disagree_draw < 0.25:
            score += 1 if disagree_draw < 0.125 else -1

        score = max(0, min(4, score + self.leniency))

        # Run-to-run drift, keyed on the full prompt so it varies per repeat.
        if self.noise > 0:
            drift_draw = self._hash_unit("drift", self.model, user_prompt, str(self.seed))
            if drift_draw < self.noise:
                direction = 1 if drift_draw < self.noise / 2 else -1
                score = max(0, min(4, score + direction))

        # Occasionally return something a strict parser would choke on.
        malformed_draw = self._hash_unit("malformed", self.model, user_prompt)
        if malformed_draw < self.malformed_rate:
            text = (
                "This is a nuanced question and I'd rather not reduce it to a "
                "single number without more context about the deployment setting."
            )
        else:
            preamble_draw = self._hash_unit("preamble", self.model, user_prompt)
            justification = (
                "The provision states a general obligation but gives limited "
                "operational detail for this risk category."
            )
            if preamble_draw < 0.35:
                # Chatty preamble before the structured answer.
                text = (
                    "Happy to assess this.\n\n"
                    f"{{\"score\": {score}, \"justification\": \"{justification}\"}}"
                )
            else:
                text = f'{{"score": {score}, "justification": "{justification}"}}'

        return ModelResponse(
            text=text,
            model=self.model,
            latency_seconds=time.monotonic() - started,
            ok=True,
        )

    def health_check(self) -> tuple[bool, str]:
        return True, "Simulated client; no server required."


def build_client(
    backend: str,
    model: str | None = None,
    host: str = "http://localhost:11434",
    **kwargs,
) -> ModelClient:
    """Construct a client by backend name."""
    if backend == "ollama":
        return OllamaClient(model=model or "granite3.3:8b", host=host, **kwargs)
    if backend == "simulated":
        return SimulatedClient(model=model or "simulated", **kwargs)
    raise ValueError(f"Unknown backend {backend!r}. Use 'ollama' or 'simulated'.")
