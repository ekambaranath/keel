# Concord

**Run a panel of LLM judges — then certify whether to trust them.**

Evaluation pipelines that use a language model as a judge report a headline
number: an agreement coefficient, a rubric score, a pass rate. What they rarely
report is whether the judge underneath that number can be trusted.

Concord does both halves. It orchestrates a panel of judges over a scored
rubric, then measures the reliability of what came back — and when the evidence
is inadequate it **withholds the headline number** rather than letting an
unreliable measurement pass downstream as a finding.

```bash
concord auto my_panel.json           # agent loop: diagnose, plan, act, re-measure
concord panel my_panel.json          # run judges once, then certify them
concord replicate jonnala_ijban_2025 # reproduce a published study, then diagnose it
```

---

## Two halves

**The judge layer** runs models as scorers. Built on LangGraph, backed by
Ollama (default: IBM Granite), with retry and repair for malformed output,
bounded concurrency, and repeated runs to measure self-consistency.

**The reliability layer** audits the resulting scores: agreement, statistical
power, disagreement structure, judge stability, self-preference — and a gate
that decides whether a headline metric may be reported at all.

**The validity layer** asks whether the instrument measures what it claims. A
rubric can produce high agreement while barely using its own scale, and a judge
can respond to anchor order rather than evidence. Agreement statistics are blind
to both.

**The agent layer** acts on the diagnosis instead of merely reporting it. Five
agents: judges score, an auditor rules on whether evidence exists to score
against, a critic diagnoses whether disagreement comes from ambiguous anchors, an
adjudicator settles what remains, and a controller decides which of them to
deploy next.

The connection between them is the point. Scores come out first, then the
evidence about whether those scores mean anything, then a decision — and then,
optionally, action.

---

## Why this exists

Five questions sit underneath every LLM-as-judge result. Most pipelines answer
none of them:

1. **Does the statistic match the scale?** Unweighted kappa on an ordinal rubric
   treats a one-level disagreement as identically severe to a four-level one. It
   discards the ordering the rubric was built to encode.
2. **Could this design have detected agreement at all?** A non-significant result
   from nine items means something completely different from one from ninety.
3. **Is the disagreement directional or random?** Two judges who rank items
   identically but calibrate differently are *correctable*. Two judges who
   disagree unpredictably are not. Kappa scores both the same.
4. **Does the judge agree with itself?** A judge that scores the same item
   differently across runs places a hard ceiling on any agreement it can show
   with another judge.
5. **What happened to the items that failed?** A judge is likeliest to hedge or
   ramble on exactly the ambiguous items. Silently dropping them leaves an
   agreement statistic computed on the easy subset, with no trace of the
   exclusion.

Concord answers all five, plus whether a judge systematically favours its own
model family.

---

## The judge layer

### Running a panel

```json
{
  "backend": "ollama",
  "criterion": "How thoroughly does the EU AI Act address this risk?",
  "judges": [
    { "model": "granite3.3:8b", "label": "granite-8b" },
    { "model": "granite3.3:2b", "label": "granite-2b" }
  ],
  "items": [
    { "name": "Fairness", "context": "Provisions on non-discrimination..." },
    { "name": "Explainability", "context": "Requirements for interpretability..." }
  ]
}
```

```bash
ollama serve
ollama pull granite3.3:8b
concord panel my_panel.json --repeats 3
```

`--backend simulated` runs the whole pipeline with no server at all, using a
deterministic stand-in. That exists so the orchestration and reliability
machinery can be tested in CI and demoed on a machine that has never run a
model — not as a substitute for real judgment.

### What each judge does

Scoring one item is a small state machine, not a single call, because real
models return prose when you asked for JSON, wrap answers in code fences, drift
outside the rubric range, or hedge instead of committing:

```
score -> validate -> [parsed?] ---------> finalize
                  \-> [failed, retries left?] -> repair -> validate
                  \-> [failed, exhausted]     -> finalize (recorded as failure)
```

Built with LangGraph, with genuine state — attempt count, last raw reply, which
parse strategy worked — and conditional routing between the repair and terminal
paths.

Two design decisions carry weight here. The **repair prompt restates the item
and its evidence in full**, because the repair turn is a fresh request with no
conversation history: a prompt saying only "your last reply was malformed" would
ask the model to score something it can no longer see. And **failures are
recorded, never dropped**, because failed items are not missing at random and
the failure rate is itself a reliability signal that reaches the gate.

Parsing is tiered — structured JSON, then a labelled score, then a bare digit,
then honest failure — and which strategy succeeded is reported, so a run leaning
on the loose fallbacks is visible rather than silently trusted.

---

## Reliability is not validity

Judges can be perfectly consistent and still measure the wrong thing — two
judges who both misread the same anchor agree completely. Concord checks two
validity failures that no agreement statistic can see.

**Anchor discrimination.** A rubric that never assigns its extreme levels and
puts most items on one level is not using the scale it declares. Run against the
bundled study's published table:

```
Declared scale: 0-4 (5 levels)
Levels used: [1, 2, 3]   never used: [0, 4]
Coverage: 60%   modal share: 61%
Effective levels: 2.54 of 5 declared (51% of declared granularity)
```

A five-point instrument behaving as a 2.54-point one. Kappa is computed on the
observed marginals, so it simply does not notice — and the remedy is
constructive: sharpen the anchors until the unused levels become reachable.

**Position invariance.** Present the anchors in reverse order and check whether
scores survive. A judge measuring the construct returns the same score; a judge
partly responding to layout does not.

---

## The agent layer

Five agents, each doing a job that genuinely requires reading text and forming a
judgment. Everything else — kappa, ICC, power, thresholds — is computation and is
deliberately not an agent.

| Agent | Guards | Question it answers |
|---|---|---|
| **Judge** | — | What score does this evidence earn? |
| **Evidence Auditor** | inputs | Is there anything here to score at all? |
| **Rubric Critic** | the instrument | Do the judges disagree because the anchors are vague? |
| **Adjudicator** | outputs | What is the defensible final score? |
| **Controller** | the process | Which of the above should run next? |

### Evidence Auditor

A rubric asks how well a source addresses a topic, presuming retrieval found
something. When it did not, a judge asked to score anyway still returns a number,
and it enters the table indistinguishable from a real measurement. Two very
different facts get one column:

```
score 1, evidence present   "the source addresses this, but vaguely"
score 1, evidence absent    "we retrieved nothing about this"
```

The first is a finding about the source; the second about the retrieval. Items
ruled ABSENT are excluded and reported separately — never dropped, because a
corpus silent on a third of your rubric is itself a result.

### Rubric Critic

Judges disagree for two reasons calling for opposite responses: they read the
*evidence* differently (nothing fixes this), or they read the *anchors*
differently (cheap to fix, and it improves every future run). Telling them apart
means reading the justifications, which is why it is an agent.

The critic finds where disagreements cluster — repeatedly 2-vs-3, say — and
proposes sharper wording for that boundary. Two constraints keep the proposal
legitimate: it **may not change the scale** (adding a level builds a different
instrument and voids the comparison), and a revision reproducing the current
anchors is **rejected as a no-op** rather than advancing the version counter
while changing nothing.

### Adjudicator, and what it may not do

The adjudicator produces the final defensible score set and escalates genuine
ambiguity to humans. It is **barred from feeding any reliability statistic**, and
that bar is enforced in code rather than by discipline:

```python
class Provenance(Enum): RAW, ADJUDICATED, IMPUTED

def require_raw(self, operation: str) -> None:
    if self.provenance is not Provenance.RAW:
        raise CircularityError(...)
```

Computing agreement on scores a third model already reconciled measures the
reconciliation, not the judges. A pipeline that adjudicates and then reports
improved kappa has not improved anything — it has laundered a reconciliation into
a measurement.

The same reasoning versions the rubric. Anchors define the instrument, so scores
taken before and after a revision carry different fingerprints. Comparing them is
the point of refinement; pooling them averages two different rulers, and raises.

---

## The controller

The controller acts:

```
diagnose -> plan -> act -> diagnose -> ...
```

A real cyclic LangGraph, with a goal ("produce a metric the gate will allow"),
a bounded budget, and a termination condition. A trajectory looks like this:

```
[iteration 1] BLOCK  metric=withheld  items=6   repeats=2
    blocking: confidence interval
    action:   add_items (model)
[iteration 2] BLOCK  metric=withheld  items=14  repeats=2
    blocking: confidence interval
    action:   add_items (model)
[iteration 3] BLOCK  metric=withheld  items=22  repeats=2
    blocking: confidence interval
    action:   add_items (model)
[iteration 4] BLOCK  metric=withheld  items=30  repeats=2
    blocking: judge stability            <- the problem changed
    action:   add_repeats (model)        <- so the plan changed
```

That fourth step is the point: the controller solved the power problem, noticed
a *different* finding was now blocking, and switched remedy. Replanning, not
retrying.

**Actions** map to causes, not symptoms:

| Blocking finding | Action |
|---|---|
| low power, wide interval | `add_items` |
| poor self-consistency | `add_repeats` |
| low agreement, weak discrimination | `refine_rubric` |
| items with no evidence | `audit_evidence` |
| metric reportable | `finalize` |

Note what is absent: adjudication is **not** offered as a remedy for low
agreement. It cannot help — reconciling disagreements leaves the raw scores
untouched, and if it did feed back it would be circular. Low agreement is an
instrument problem, and only `refine_rubric` addresses it.

A full run:

```
[iteration 1] BLOCK  items=14  blocking: agreement level, confidence interval
    action: audit_evidence   -> excluded 1 item with no supporting evidence
[iteration 2] BLOCK  items=13  blocking: agreement level, confidence interval
    action: refine_rubric    -> anchors revised to v2 (56450674e1103fcd)
[iteration 3] PASS   items=13  metric=0.7895
    action: finalize         -> 5 disagreements resolved, 0 escalated
```

Agreement moved from blocking to 0.7895 because the *instrument* was sharpened —
not because more data was collected.

**The planner** asks a model to choose the next action, validated against the
actions actually applicable right now. If the model is unreachable, replies
unparseably, or proposes something inapplicable, a deterministic policy takes
over — an agent whose control flow depends on well-formed JSON is an agent that
stops working the first time it doesn't get any. Which path was taken is recorded
on every step, so a run that quietly fell back for all six iterations is visible.

**The controller refuses to retry.** An action is dropped from the available set
once it has been tried and the finding it addresses is still blocking. Adding
items to a panel whose judges are measuring different constructs will never fix
the agreement — it just buys a tighter interval around a bad number.

**The adjudicator** reads both judges' scores *and their justifications*, then
resolves or **escalates**. Escalation is the important case: an adjudicator that
always resolves is a tiebreaker with extra steps, converting every disagreement
into apparent consensus and hiding the rubric defects that caused them. Escalated
items are carried out of the run as work for a human. An adjudicator proposing a
score neither judge gave is treated as an escalation too — that is re-scoring,
not adjudicating.

---

## The gate

The architectural commitment is that Concord can decline to answer.

| Decision | Meaning |
|---|---|
| `PASS` | Reliability is adequate. Report the metric. |
| `WARN` | Report it, but these caveats travel with it. |
| `BLOCK` | Do not report a headline number. Report the diagnostics instead. |

`BLOCK` is not a pipeline failure — it's the pipeline working. A blocked run
names exactly what to fix: more items, a weighted statistic, a steadier judge.
A bare p-value never does that.

Every finding records the check, the observed value, the threshold, and a
remedy. All thresholds are overridable via `GateThresholds`; what isn't
overridable is that the reasoning is recorded.

```
GATE DECISION: BLOCK

Quadratic-weighted Cohen's kappa withheld (computed value 0.0930 is not
reportable as a standalone finding).

[ok]     scale/statistic match: appropriate for an ordinal scale.
[ok]     sample size: 13 items meets the minimum of 10.
[block]  agreement level: 0.0930 (slight), below the hard floor of 0.4.
           -> Revise the rubric or judge prompts.
[ok]     judge failure rate: 1.2%, within the 10% target.
[block]  judge stability: ICC2 = -0.0270 (poor), below the 0.75 threshold.
           -> Lower temperature, pin the model version, or average repeats.
```

---

## Replication first

Concord ships with published studies as worked examples, and it **reproduces
their reported statistics before saying anything else**. A tool that computes a
different number from the paper it's analysing has no standing to comment on
that paper's methodology.

The bundled example is Jonnala, Parida & Thomas (2025), *EU AI Act
Underrepresented and Insufficient to Address the Risk and Vulnerabilities of
Generative AI*, IJBAN 12(1), [doi:10.4018/IJBAN.388757](https://doi.org/10.4018/IJBAN.388757)
(CC BY 4.0). Two LLM judges score the EU AI Act's coverage of nine
generative-AI risk categories on a defined rubric.

```
STEP 1 -- Reproducing published statistics
  observed agreement       published 0.6667  computed 0.6667  [MATCH]
  Cohen's kappa            published 0.4130  computed 0.4130  [MATCH]
  p-value                  published 0.0610  computed 0.0613  [MATCH]

Replication exact. Proceeding to reliability diagnostics.
```

Then the diagnostics run.

### What the diagnostics add

**Choosing the statistic for the scale.** The rubric defines ordered levels, so
a one-step disagreement is a near miss and a three-step disagreement is not.
The weighted form preserves that:

| Statistic | Value |
|---|---|
| Unweighted (treats scale as nominal) | 0.4130 |
| **Quadratic-weighted (ordinal)** | **0.5970** |

This is not a correction of an error — it's the statistic that ordinal rubrics
call for, and it reports a *higher* reliability than the unweighted form.

**The result is robust to a scale ambiguity.** Computed over the full 0–4
rubric rather than only the levels actually used, the weighted value is
identical to twelve decimal places. Unused end categories contribute nothing to
either observed or expected disagreement, and the weight normalisation cancels
in the ratio. There's a test pinning this.

**Why significance was missed, precisely.** Critical kappa for this design is
**0.4327**; observed is **0.4130**. Significance was missed by 0.02 kappa
points. That's a sample-size artefact, not evidence the judges disagree — and
about 13 items would have reached 80% power.

**What the tool refuses to claim.** All three disagreements favour one judge,
which looks like a calibration offset. The sign test gives p = 0.25. Concord
reports this as an *observation, not a finding*, and a regression test asserts
`is_offset_established is False`. Restraint is enforced in code, not just prose.

---

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

Requires Python 3.10+, numpy, scipy, langgraph, and requests.

For live judging, install [Ollama](https://ollama.com) and pull a model:

```bash
ollama serve
ollama pull granite3.3:8b
```

Everything runs without Ollama using `--backend simulated`.

---

## Use

### On a bundled study

```bash
concord studies                      # list what's available
concord replicate jonnala_ijban_2025 # replicate, then diagnose
```

### On your own ratings

```json
{
  "rater_a": [2, 2, 1, 1, 2, 1, 2, 2, 3],
  "rater_b": [2, 3, 1, 2, 2, 2, 2, 2, 3],
  "scale_type": "ordinal",
  "label_a": "gpt-4",
  "label_b": "claude",
  "retest": [[2, 2], [2, 3], [1, 1]]
}
```

```bash
concord analyze ratings.json
```

Exit code is `0` on PASS/WARN and `2` on BLOCK, so it drops into CI directly.

### As a library

```python
from concord import analyze_pair, analyze_power, analyze_stability, evaluate

agreement = analyze_pair(judge_a, judge_b, scale_type="ordinal")
power = analyze_power(judge_a, judge_b)
stability = analyze_stability(retest_matrix)

report = evaluate(agreement, power, stability=stability)

if report.may_report_headline:
    print(f"{report.headline_metric} = {report.headline_value:.4f}")
else:
    print(report.render())
```

---

## What's measured

| Module | Provides |
|---|---|
| `judges.client` | Ollama backend (IBM Granite by default) with health checks; deterministic offline simulator |
| `judges.rubric` | Rubric definition with written anchors, prompt construction, tiered response parsing |
| `judges.judge` | LangGraph scoring state machine with parse-failure repair |
| `judges.panel` | Multi-judge orchestration, bounded concurrency, repeats, failure accounting |
| `pipeline` | Panel run straight through to a gated verdict |
| `core.provenance` | Circularity barrier and instrument fingerprinting, enforced by type |
| `metrics.validity` | Anchor discrimination and position invariance |
| `agents.evidence_auditor` | Rules whether evidence can support a score at all |
| `agents.rubric_critic` | Diagnoses anchor ambiguity, proposes sharper wording |
| `agents.adjudicator` | Final defensible scores, with escalation to humans |
| `agents.controller` | Cyclic LangGraph agent loop: diagnose, plan, act, re-measure |
| `agreement` | Cohen's κ, quadratic/linear-weighted κ, Fleiss' κ, Krippendorff's α (nominal/ordinal/interval, tolerates missing data), bootstrap CIs |
| `power` | Critical (minimum detectable) κ, simulated power curves, required sample size |
| `decomposition` | Systematic calibration offset vs random inconsistency, Bland–Altman limits, rank correlation |
| `stability` | ICC(1,1)/(2,1)/(3,1) with exact confidence intervals, exact-repeat rate |
| `selfpreference` | Paired and unpaired probes for judge-family favouritism, rank-biserial effect sizes |
| `gate` | PASS/WARN/BLOCK with per-check remedies, including judge failure rate |

---

## Validation

Every statistic is checked against an external reference, not against this
library's own output:

| Component | Reference | Result |
|---|---|---|
| Cohen's κ, p-value | Published values in the bundled study | Exact to 3 dp |
| Krippendorff's α | `krippendorff` package, 30 randomised datasets with missing data and varying rater counts | Max deviation `0.0000000000` |
| ICC(1,1)/(2,1)/(3,1) | Shrout & Fleiss (1979) Table 1, cross-checked with `pingouin` | Point estimates and CIs match |

235 tests. Run them with:

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

Several tests exist specifically to pin bugs found during development — the
ICC(2,1) interval requires a Satterthwaite approximation (a naive formula
returns an upper bound *below* the point estimate), and any check that
string-matches a statistic's display name is wrong because `"unweighted"`
contains `"weighted"`.

---

## Limitations

- **Two-rater focus.** Fleiss' κ and Krippendorff's α handle more raters, but
  the gate's checks are currently built around pairs.
- **Thresholds are conventions.** 0.61 for "substantial" (Landis & Koch), 0.75
  for "good" reliability (Koo & Li), 0.80 target power. Defensible defaults, not
  laws. Override them deliberately.
- **Power simulation assumes a copy-or-draw generative model.** Clean and
  standard, but real judge disagreement may be structured differently.
- **Self-preference probes need a design.** They can only detect what your item
  set lets them; a paired design over shared items is far stronger than an
  unpaired one.
- **Bundled studies are transcribed from published tables**, not from raw
  per-item outputs, which are not public. Transcription is verified by
  reproducing the published statistics.
- **The simulated backend is not a judge.** It produces deterministic,
  judge-shaped output so the orchestration and reliability machinery can be
  exercised offline. Any substantive result must come from a real model.
- **Pairwise analysis.** A panel may hold more than two judges, but the gate's
  checks currently run on the first pair. Krippendorff's alpha over all judges
  is available directly.

---

## References

Cohen (1960); Cohen (1968) weighted kappa; Fleiss (1971); Krippendorff (2004);
Landis & Koch (1977); Shrout & Fleiss (1979); McGraw & Wong (1996); Koo & Li
(2016); Bland & Altman (1986).

## License

MIT.
