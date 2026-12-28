# Running experiments in langres

## Zero-network first run

```bash
uv run python examples/research/first_experiment.py
```

This is the smallest real matrix: one `Retrieve` recipe, the bundled
`tiny_fixture`, its test split, and seed 0. It uses `FakeEmbedder`, writes a
local run log and stage cache under `runs/first-experiment/`, returns an
`ExperimentReport`, and enforces `budget_usd=0.0`. No optional tracker, model
download, API key, or network is involved.

## Architecture experiment runner

`Experiment` is the architecture-first surface for reproducible benchmark
matrices. It consumes named architecture factories, resolves datasets through
the existing benchmark registry, expands benchmark × split × seed × repeat
cells, captures every attempt in the existing `RunStore`, and returns one
immutable `ExperimentReport`.

```python
from langres.core import ERModel
from langres.core.spend import SpendMonitor
from langres.experiments import ArchitectureFactory, EvaluationProtocol, Experiment

def build(threshold: float, monitor: SpendMonitor) -> ERModel:
    return ERModel.from_topology(
        ops=make_ops(threshold),
        replay_boundary=2,  # index of the tunable Select
        monitor=monitor,
    )

protocol = EvaluationProtocol(
    benchmark_ids=("amazon_google", "abt_buy"),
    split_ids=("train", "test"),
    fixed_test_set_id="research-v1",
    split_seeds=(0, 1, 2),
    threshold_split_id="train",
    test_split_id="test",
    threshold_grid=(0.4, 0.5, 0.6),
    hardware_cohort="cpu-local",
    benchmark_version="1",
)

report = Experiment(
    architectures=[ArchitectureFactory(name="MyTopology", factory=build)],
    protocol=protocol,
    store="runs/experiments.jsonl",
    cache_dir="runs/stage-cache",
    tracker=None,       # or "trackio"
    budget_usd=None,    # ordinary runs may be uncapped
).run()
```

Pass `reproduction_path="runs/my-experiment.json"` to emit both a validated
JSON handoff and a sibling `my-experiment.models/` directory containing safe
`ERModel.save()` artifacts. `langres experiments reproduce
runs/my-experiment.json` reconstructs every model in a clean process and checks
that its execution plan still matches the bundle. Use `langres experiments
verify runs/my-experiment.json` when only schema/report validation is wanted.
Keep the JSON and sibling model directory together when moving the handoff; the
bundle stores relative artifact paths and never imports artifact-supplied
Python.

The current benchmark registry exposes an actual `train`/`test` split. The
runner therefore requires `threshold_split_id="train"` and never relabels that
data as validation. Thresholds are selected on train; test remains untouched.
The selected recipe cut maximizes **pair F1** on train. The declared threshold
grid remains the baseline and fallback. When the replay checkpoint exposes
scored rows, the runner also checks every observed score breakpoint in one
sorted pass, so a narrow reranker score distribution cannot hide the useful cut
between two grid values. This does not rerun or rebill the embedder/reranker.
The selected threshold, strategy, score range, scored-pair count, and breakpoint
count are logged as run parameters. B-Cubed is still reported for the resulting
clusters, but it is not used to tune a matcher cut: on singleton-heavy data its
high all-singleton floor can otherwise select a threshold that predicts no true
pairs.
An official publication protocol may use the matrix label `"official"`, but its
`ExperimentRun.evaluation_split_id` still records `"test"`.

Replay is explicit, not inferred. `replay_boundary` points at the tunable
`Select`; execution checkpoints immediately before it. Every later stage must
be another `Select` or the terminal conceptual `Cluster` operation
(`ClusterStage` implementation class), so replay cannot silently
rerun or rebill a downstream scorer. Every prefix stage must also have a
registered `OpSpec`: the replay identity hashes the complete serialized stage
configuration, and an opaque custom stage is rejected instead of risking reuse
after an output-affecting configuration change. Checkpoint cache identity ends
at the prefix boundary and is therefore independent of the downstream
`Select` threshold or threshold-grid ordering. The local
`StageArtifactStore` commits those checkpoints atomically and immutably, checks
their payload hash and full plan/cache/input identity on load, and quarantines a
corrupt entry before recomputation. Input fingerprints preserve row order, and
duplicate pair identities fail before cache commit.

Architecture factories receive the experiment's shared `SpendMonitor`, so an
optional `budget_usd` covers all model instances built during threshold replay.
Paid official-proof runs require complete factory estimates and reject an
over-budget matrix before loading benchmark data or building a model. Ordinary
runs retain optional budgeting: incomplete estimates may proceed, while a
complete over-budget estimate still fails preflight. Tuning and evaluation
measurements, calls, tokens, and known costs are aggregated in the final row;
unknown cost remains `None`, never a fabricated zero. Budget overruns persist
recoverable partial generation measurements, tokens, judgements, measured
spend, and the cap flag, even though the exception still stops that cell.
Generation accounting reads sanitized post-parse rows captured before threshold
selection, so rejected matches and abstentions remain billable without retaining
raw model output. Price snapshots match exact resource/model identities; a
shorter overlapping model name cannot steal another model's tariff. Resume
accepts a completed attempt only when both its evaluation identity and complete
protocol snapshot match. Architecture `variant_id` participates in recipe
identity and resume selection, so two variants sharing a display name cannot
reuse each other's attempt. A resumed row rehydrates its stored cost and stage
measurements rather than fabricating a cheaper report. Factory failures that
happen before an execution plan exists are still persisted as failed, linked
attempts, and failed report-row identities retain the architecture
`variant_id`.
The paid official proof remains separately guarded by
`EvaluationProtocol.official_proof()` (five topologies, two datasets, 18 cells,
USD 20 stopping threshold); it requires exactly one factory for each named
topology and stochastic
cache semantics for the repeated LLM topologies. Every matrix also rejects
duplicate `(name, variant_id)` factories before execution. When Git provenance
cannot be read, cache identity falls back to a hash of the installed langres
sources and is marked dirty rather than claiming reusable clean code. Concurrent
same-bytes checkpoint commits are idempotent. Tracker publication is optional
plumbing: a tracker failure leaves the local completed attempt intact and marks
publication incomplete in run warnings. Persisted failure text redacts complete
authorization header values, including bearer tokens.

## Matrices: benchmarks × splits × seeds × repeats

`EvaluationProtocol` declares the statistical question. `Experiment` expands
it exactly; it does not invent a validation alias or omit failed cells.

```bash
# Print the 16-cell plan only.
uv run python examples/research/experiment_matrix.py

# Execute two fake-resource recipes × two local synthetic benchmarks × train/test × two seeds.
uv run python examples/research/experiment_matrix.py --execute
```

Use `architecture_repeats` for stochastic resource repeats. Retry attempts live
in `RunStore`; they are not additional samples in `ExperimentReport`.

## Compatible cohorts and infrastructure effects

Quality rows are directly comparable only when their `evaluation_id` matches:
the same datasets and fixed test identity, splits, seeds, threshold policy,
metrics, and aggregation. Performance rows additionally require the same
`hardware_cohort` and materially equivalent runtime configuration.

Keep separate cohorts when any of these changes:

- CPU/GPU/accelerator type or count;
- dtype, quantization, batch size, or worker count;
- cold versus warm model/cache state;
- provider, endpoint region, or request concurrency;
- library/runtime version that changes kernels or execution.

Infrastructure can change wall latency, throughput, loaded memory, and observed
cost without changing pair or cluster quality. Conversely, quantization or a
different remote provider may change both. `report.cohorts` groups by
evaluation and hardware cohort; aggregate and Pareto views do not license
cross-cohort speed claims. State the cohort next to every performance number.

Each stage records its input-based throughput together with an explicit unit:
`records` for `Retrieve`, `pairs` for downstream operations. The runner never
labels output-pair production as generic throughput. Embedder measurements carry
dimension, dtype, declared quantization, vector bytes, and—when the loaded
backend exposes them—parameter count, loaded tensor bytes, and cached/local
artifact bytes. Runtime facts include the installed model/vector library
versions. Per-item p50/p95 fields stay `None` when only a batch duration exists;
no percentile is manufactured from one aggregate timer. These numeric stage
facts are persisted in `RunStore` and published to Trackio under `stages.*`.

The generated [fake-resource smoke table](generated/research_smoke_table.md) is
mechanically produced by
`examples/research/generate_smoke_table.py` from a real local
`ExperimentReport`. Its latency is machine-specific and its fake-resource
quality is only a contract check.

## Reprice stored tokens without repeating inference

Token usage is an immutable measured fact; pricing is a time-stamped
interpretation. Apply a new `PriceSnapshot` to the stored `TokenUsage`:

```bash
uv run python examples/research/reprice_tokens.py
```

`PriceSnapshot.reprice()` returns `complete=False` and names missing rates or
usage instead of treating unknown facts as zero. Preserve the original price
snapshot and observed charge alongside any derived estimate.

## Local Trackio reproduction

Install `langres[trackio]`, then mirror a fresh execution to Trackio's local
SQLite store:

```bash
uv run python examples/research/trackio_reproduction.py
```

The script constructs `TrackioTracker(local_only=True)`, which suppresses
Settings and environment Space fallbacks, so it requires no token and makes no
Hub request. The `RunStore` and protocol remain the reproduction source of
truth; Trackio is a view. Quality, funnel, token/cost, and numeric stage
measurements are mirrored into that view; runtime/library strings are logged as
parameters. Setting a Space id is a separate, credentialed publication action.

## Guarded official paid proof

Planning is safe and free:

```bash
uv run python examples/research/official_paid_proof.py
```

It prints the exact five-topology × two-dataset, 18-cell plan, paid concurrency
1, and the USD 20 stopping threshold, then exits before dataset/model loading
or network. The shared ledger checks after each provider response, so actual
spend can exceed USD 20 by at most the cost of one in-flight provider call;
concurrency one keeps that overshoot bound to one call.
Paid execution is outside CI and requires both `--execute-paid` and the literal
confirmation phrase printed by the command. The script then resolves dataset
fingerprints, requires full 40-hex immutable embedder/reranker commit revisions,
and passes the experiment's one shared `SpendMonitor` into every operation
chain. Never automate the confirmation.

The sections below document scorer-specific compatibility APIs. New
architecture comparisons should use `Experiment` and `ArchitectureFactory`
above. Use this material when maintaining code that literally calls
`run_methods` or `evaluate_judge_on_candidates`. Everything below runs at
**$0** with DSPy's `DummyLM` — no API key, no network. See the full runnable
script:

- **`examples/research/m4_experiment_loop.py`** — the whole loop end-to-end, zero-spend.
  Run it: `uv run python examples/research/m4_experiment_loop.py`.

## Legacy compatibility: method and matcher evaluation surfaces

Pick by **what you are measuring** and **how expensive the matcher is**.

### (a) `run_methods` — full-pipeline race, for cheap zero-spend methods

```python
from langres.core.benchmark import run_methods
from langres.data.amazon_google import AmazonGoogleBenchmark

table = run_methods(AmazonGoogleBenchmark(), ["rapidfuzz", "embedding_cosine"], budget=0.0)
print(table.best().method)          # winner by pair-F1
print(table.to_markdown())          # BCubed-F1 + pair-F1 + cost per method
```

- **What it measures:** the *full pipeline* — block → match → tune threshold →
  cluster → grade **BCubed F1** (post-clustering) *and* pair-F1.
- **How it works:** for each method it builds a resolver factory
  (`make_resolver_factory`) and runs `run_method`, which calls
  `resolver_factory(threshold)` **repeatedly** — once per grid threshold while
  tuning, again for the pair curve, again for test. Each call rebuilds the module
  and **re-scores** the candidates.
- **When to use:** **cheap, zero-spend** methods (`rapidfuzz`, `embedding_cosine`,
  `weighted_average`, …) where rebuild-and-re-judge-per-threshold is free.
- **`budget=0.0`** asserts genuine zero spend — a **post-hoc** guard that raises
  *after* a method runs if its measured spend was charged, not a pre-flight block.

### (b) `evaluate_judge_on_candidates` — pairwise-F1 for a compiled/paid matcher, scored once

```python
from langres.core.benchmark import evaluate_judge_on_candidates

result, judgements = evaluate_judge_on_candidates(
    compiled_judge,        # a Matcher instance (e.g. a compiled DSPyMatcher)
    candidates,            # a FIXED candidate set (a pair split, or a blocked band)
    gold_pairs,            # set[frozenset[str]] — order-independent true matches
    grid=(0.1, 0.3, 0.5, 0.7, 0.9),
)
print(result.pair.f1, result.pair.precision, result.pair.recall, result.best_threshold)
```

- **What it measures:** **pairwise precision/recall/F1** on a *fixed* candidate set
  at the best-F1 grid threshold, plus the full PR curve. No blocking, no
  clustering — so the number is directly **comparable to pairwise-F1 SOTA** with no
  blocking-recall ceiling or clustering amplification.
- **How it works:** takes a **matcher instance**, scores the candidate set **exactly
  once**, and grades it. Returns `(JudgePairEval, list[PairwiseJudgement])` — the
  graded summary plus the raw judgements (kept in-process for error-map analysis).
- **When to use:** a **compiled and/or paid** matcher — this is the **DSPy
  experimentation surface** and the SOTA-comparable precision measurement. For a
  paid matcher, pass a `BudgetedModuleRunner` via `runner=` to monitor spend (enforced
  between calls — one in-flight call can overrun the cap by its own cost); this
  surface keeps the full cost knobs (`runner=` / `price_per_token_or_pair=` /
  `cost_track_fn=`) and hands you the raw judgements back. The `evaluate()`
  one-liner below is spend-capped too, but takes the simpler `budget_usd=` and
  builds the runner for you — a one-liner shouldn't make you construct one.

> **One-liner for the common case.** When you just want honest pair-level P/R/F1
> for a judge over a fixed candidate set — spend-capped by default, no raw
> judgements back — `evaluate(judge, candidates, gold_pairs)` — import it from the
> curated `langres.eval` facade (`from langres.eval import evaluate`; re-exported
> from `langres.core.benchmark`) — is the thin wrapper over
> `evaluate_judge_on_candidates` that returns only the `JudgePairEval` (default
> grid `DEFAULT_PAIR_GRID`; `slice_fn=` forwarded). The spend cap is the
> **default**, not an opt-in: `budget_usd=` resolves to `DEFAULT_BUDGET_USD` =
> $1.00 (free string/embedding judges never reach it). And with the default
> `threshold=None` it sweeps the grid for `best_threshold` while emitting a
> one-shot `UserWarning` that the number is argmax-fitted to the same gold it
> reports on (optimistically biased) — pass `threshold=<float>` to grade once at
> a fixed, honest cut. Reach for `evaluate_judge_on_candidates` when you need the
> raw judgements back or a caller-owned runner / custom cost. See
> [`docs/BENCHMARKS.md`](BENCHMARKS.md#3-score-your-own-data) for the
> bring-your-own-data walkthrough.

> **KISS warning — do NOT race a compiled/paid LLM judge through `run_methods`.**
> `run_methods`/`run_method` call the resolver factory *per grid threshold* and
> **rebuild the module uncompiled, then re-judge every time**. For a compiled DSPy
> judge that throws away your compilation; for a paid judge it multiplies spend by
> the grid size for an identical set of judgements. Use
> `evaluate_judge_on_candidates` (judged **once**) for anything compiled or paid.
>
> The same warning applies to the **trained family** (`fellegi_sunter` /
> `random_forest`, W1.2): `run_methods`/`run_method` rebuild an *unfit* module
> per grid threshold, and both judges raise `ValueError` from `forward()` until
> fit — so racing them through `run_methods` always crashes. That is exactly why
> neither name is in `ZERO_SPEND_METHODS`/`ALL_METHODS`; see "The fit seam"
> below.

## The fit seam: judges that need `Resolver.fit(...)` before scoring

Some judges are *learned*, not just configured — they need to see data before
`forward()` can score anything. `Resolver.fit(records, labels=...)` is the one
seam for this, and it dispatches on which of two runtime-checkable protocols
(`langres.core.fit`) the judge implements:

- **`UnsupervisedFitMixin.fit_unlabeled(candidates)`** — learns with **no**
  labels. `FellegiSunterMatcher` (classical Fellegi-Sunter EM) is the first
  example: it binarizes each `ComparisonVector`'s similarities into
  agree/disagree itself (never asking the comparator to emit `MISMATCH` — that
  would change `combine_present` scoring for every other judge), estimates
  u-probabilities from **random pairs** of the entities it saw (not the
  blocked candidates themselves, which are match-enriched and would bias u
  upward), and learns m-probabilities + the match prior via log-space EM.
  Called with `resolver.fit(records)` — no `labels=`.
- **`SupervisedFitMixin.fit(candidates, labels)`** — learns **with** labels.
  `RandomForestMatcher` (a Magellan-style sklearn `RandomForestClassifier` over
  `ComparisonVector.similarities`) is the example: `resolver.fit(records,
  labels=[...])`, positionally aligned with the blocked candidates. Omitting
  `labels=` raises — a trainable module that silently never trains is exactly
  the footgun this hook exists to prevent.

```python
from langres.core.resolver import Resolver
from langres.methods import make_resolver_factory

# fellegi_sunter: unsupervised (no labels)
resolver = make_resolver_factory("fellegi_sunter", benchmark)(0.5)
resolver.fit(train_records)                     # fit_unlabeled under the hood
judgements = resolver.predict(test_records)      # score_type="prob_fs"

# random_forest: supervised (labels positionally aligned with candidates)
resolver = make_resolver_factory("random_forest", benchmark)(0.5)
candidates = list(resolver._candidates(train_records))
labels = [is_match(c) for c in candidates]       # your gold lookup
resolver.fit(train_records, labels=labels)        # fit under the hood
judgements = resolver.predict(test_records)      # score_type="prob_rf"
```

Once fit, evaluate either judge the same way as a compiled DSPy judge — judged
**once** via `evaluate_judge_on_candidates(resolver.module, candidates,
gold_pairs, grid)` — never via `run_methods`.

RF's fitted forest is **not pickled**: `Resolver.save` persists it as a strict
per-tree JSON array representation (an sklearn-version guard refuses to load
across a minor-version boundary). FS's fitted state (`prior`/`m_prob`/`u_prob`)
is plain JSON floats — no sidecar file needed. Both round-trip through a
fresh-process `Resolver.load` (see `tests/core/judges/test_fellegi_sunter_judge.py`
/ `tests/core/modules/test_random_forest_judge.py`).

## The DSPy loop: build → compile → evaluate

```python
from dspy.utils.dummies import DummyLM        # zero-spend; swap for dspy.LM when paid
from langres.core.matchers.dspy_judge import DSPyMatcher
from langres.core.benchmark import evaluate_judge_on_candidates

# 1. build
judge = DSPyMatcher(lm=DummyLM([...]), model="dummy", entity_noun="product")

# 2. compile  (BootstrapFewShot is the zero-spend path; "mipro" for MIPROv2)
judge.compile(trainset, optimizer="bootstrap")   # trainset = list[dspy.Example]

# 3. evaluate the COMPILED judge, once
result, judgements = evaluate_judge_on_candidates(judge, test_candidates, test_gold, grid)
```

- **Candidates** come from a fixed pair split via
  `langres.data.amazon_google.load_amazon_google_pair_splits()` — it returns
  `{"train"/"valid"/"test": [(amazon_id, google_id, label), ...]}`. Look each id up
  in the corpus (`load_amazon_google()`) to build `ERCandidate`s and the
  `gold_pairs` frozenset (see `build_candidates` in the example).
- **`trainset`** is `list[dspy.Example]` with `left`/`right` inputs (the same
  rendering `forward` uses) and a boolean `match` — see `to_trainset` in the
  example.
- **Paid runs:** swap `DummyLM` for a real `dspy.LM`. Keep the same three steps; add
  a `runner=BudgetedModuleRunner(...)` to `evaluate_judge_on_candidates` and a
  `SpendMonitor` (below) so spend stays capped and observed.

## Data-driven thresholds (kill the magic constants)

Don't hand-set `0.5`. Derive the operating point from the score distribution:

```python
from langres.training.calibration import derive_threshold

scores = [j.score for j in judgements]
labels = [frozenset({j.left_id, j.right_id}) in gold_pairs for j in judgements]
threshold = derive_threshold(scores, labels, method="youden")   # or "percentile"
```

`derive_threshold` maximizes Youden's J over the ROC curve (needs both classes in
`labels`) and clamps the result into the observed score range. Derive on a **train**
band and report on **held-out test** so the threshold isn't tuned on the pairs it's
measured on — see `examples/research/m4_calibration.py` for the honest held-out version.

### …or let `fit()` do it: `fit(derive_threshold=True)`

The snippet above is the primitive. If your labels are id-keyed, the model can
derive and apply the cut itself, holding out for you:

```python
resolver.fit(records, pairs=labeled_pairs, split=0.3, seed=0, derive_threshold=True)

print(resolver.fit_report_.to_markdown())
# - Threshold: 0.8824 (derived from 0.5000 by youden on 18 labeled pairs,
#                      chosen on train, held-out, applied to the clusterer)
#
# ## Threshold selection (chosen on train)
# - incumbent 0.5000: selection F1 0.5217, held-out F1 0.5714
# - derived 0.8824 — KEPT: selection F1 1.0000, held-out F1 1.0000
```

It is **opt-in**: the default leaves the constructed threshold alone, which is the
right no-data fallback. What it changes is that a user who *does* have labels no
longer resolves at a constant nobody measured.

**Measured, so you can decide whether to switch it on.** Across the whole
9-benchmark portfolio × 2 $0 scorers × 3 seeds (54 cells, every number graded on
a corpus-disjoint held-out split), `fit(derive_threshold=True)` **improves 45
cells, ties 7 (the race declined, so nothing moved), and loses 2** — both on the
12-record `tiny_fixture`, whose held-out corpus holds a single gold pair. On the
8 real benchmarks the shipped outcome never loses at any seed for either scorer;
the wins run from +0.0011 to **+0.8887** pair-F1. Those are outcomes of *derive
then race*: the raw Youden candidate alone is 45 better / 1 tied / **8 worse**,
and the race declined 7 times and was right all 7 — catching 6 real-benchmark
regressions that a plain derive-and-apply would have shipped.
Full per-benchmark table, the caveats, and what deriving does *not* fix:
[`docs/research/20260728_threshold_default.md`](research/20260728_threshold_default.md).

> **"Then why not just ship a better constant?"** That question got its own
> follow-up study, because the first one measured the *derived* cut and never a
> shared replacement constant — so its medians were a prior, not a finding.
> Sweeping a **fixed** constant per score family (corpus-disjoint splits,
> leave-one-benchmark-out selection, pre-registered ship rule) landed split:
> `sim_cos`'s shipped default moved `0.5` → **`0.90`**, while `heuristic`
> **kept `0.5`** — a better constant exists for it on the median, but it reliably
> damages `abt_buy`, so the rule rejected it. Note the portfolio is the
> **expanded** one: that follow-up runs 60 cells over 10 benchmarks, including
> `febrl_dedup`, which landed after the 54-cell study above and is the registry's
> only deduplication benchmark — a material scope difference, not a re-run.
>
> **Read the `heuristic` result precisely.** What was rejected is *the candidate
> the median-F1 selector chose* (≈`0.74`). The sweep never searched for the best
> constant **subject to** the safety clause, so it is not evidence that no safe
> constant exists — review checked the committed artifact and found `t≈0.52`
> (also `0.51`, `0.54`) satisfies the stated aggregate criteria post hoc. Those
> are not grounds to ship anything: they were found by inspecting the artifact
> rather than by a pre-registered safety-constrained selector, which is the
> difference between a finding and a fishing expedition. But they do mean the
> honest claim is "the selected candidate was not safe", not "no free constant
> is safe".
>
> Note the honest scoreboard too — deriving does **not** simply dominate a
> constant: on that study's ladder the rejected constant scores higher than the
> derived cut on a majority of benchmarks (the exact count is generated beneath
> that table). What deriving buys is the case a constant cannot cover (it wins on
> `abt_buy`, the benchmark that vetoes the constant), not a uniform
> improvement.
> [`docs/research/20260728_threshold_constant.md`](research/20260728_threshold_constant.md).

> **Do not trust the report's held-out numbers on a *dense* label set.** That
> study also found that `align_pairs`' entity-disjoint split — which assigns
> whole union-find components — holds out **zero** pairs in 26 of 27
> (benchmark, seed) rows when the labels are a blocked-candidate dump, because a
> k-NN candidate graph is essentially one component. Selection itself runs on
> `train` and never reads `valid` — but `split=` is not inert either: pairs moved
> into `valid` leave `train`, so a nonempty split derives the cut from a smaller
> sample. `fit` gives a `UserWarning` when nothing, less than half of the
> requested `split`, or more than 1.5 times it was held out. Even without one, `valid` holds the smaller
> components, which often have a higher share of matches than `train`, so a
> `held_out_f1` can look better than on real data.

**It derives, then races — it does not just apply.** A derived cut is not
automatically a better cut. Youden's J maximizes `tpr - fpr`, which is flat
across a wide separating gap, so on cleanly-separated data it happily returns a
cut that ties on `train` and is *worse* on unseen pairs. We measured exactly
that: held-out pair-F1 **1.0000 → 0.8000** on a fixture where `0.5` was already
optimal. So the candidate has to beat the incumbent's pair-F1 to be applied; a
tie keeps the incumbent, and `fit_report_.threshold_fit.source` reads
`"declined"` with the rejected candidate still reported:

```
# - Threshold: 0.5000 (kept: the cut derived from 16 labeled pairs 0.8824
#                      did not beat it on train)
```

**The race runs on `train`, never on `valid`.** Picking the winner on the
held-out split would make that split a selection set and silently downgrade the
reported P/R/F1 from a held-out estimate to an optimistic one. `train` was
already spent deriving the candidate, so selecting there costs no further
honesty — and both `held_out_f1` values in the report stay clean. The residual
gap, stated rather than hidden: a cut chosen on `train` can still fail to
generalise; selecting there bounds the risk, it does not remove it. A three-way
derive/select/report split would close it, and is deliberately left as follow-on
work — at the label counts this targets (a handful of corrections out of a review
loop) three splits would make every number noise.

Five more things worth knowing:

- **It needs `pairs=`, not `labels=`.** `pairs=` is what carries the
  entity-disjoint `split=`. With a split, the cut is derived on `train` and the
  report's P/R/F1 grade it on `valid`, which the cut never saw. Without one the
  cut is still derived — and the report says `IN-SAMPLE`, and computes no
  metrics at all, because an in-sample number here would only flatter the cut.
- **It fits matchers that have no fit hook.** `WeightedAverageMatcher`,
  `RapidfuzzMatcher` and the **score-only** LLM judges have nothing to train, so
  `fit(pairs=...)` refuses them — but their *threshold* is a real fittable
  parameter, and those are exactly the pipelines with nothing else to fit.
  A *decision-based* judge is the exception and is refused: an
  `LLMMatcher(response_parser="binary_yes_no")` emits an explicit `decision`, and
  `predicted_match` gives that precedence over the score, so no cut you fit could
  change what `resolve()` does. Note the refusal happens after the labeled pairs
  are scored on the classic path, so on a paid judge it costs those calls before
  it fails.
- **It knows where your model keeps its cut.** A classic four-slot model writes
  `clusterer.threshold`; a research recipe / `from_topology` chain has no
  clusterer at all and writes its terminal `ThresholdSelect`.
  `fit_report_.threshold_fit.applied_to` says which.
- **Youden's J is symmetric in cost; ER usually is not.** It maximizes
  `tpr - fpr`, weighting a false merge exactly as badly as a false split. In
  entity resolution a false merge propagates through transitive closure and can
  poison a whole cluster, while a false split leaves two records that can still
  be merged later. If that asymmetry matters to you, treat the derived cut as a
  starting point and move it **up**, or call `derive_threshold` yourself with
  `method="percentile"`. (The race uses pair-F1, which inherits the same
  symmetry.)
- **On an explicit `_ops` chain, deriving costs a full pass over `data`.** A
  chain's Source owns retrieval, so — unlike a classic model, which scores only
  the labeled candidates — it must run over every record. It runs the *prefix*
  ending at the fitted `ThresholdSelect`, not the whole chain: anything
  downstream of the cut (a reranker `Score`, say) is skipped, both because it
  cannot influence a threshold applied before it and because its scores would
  overwrite the ones the cut actually reads. So budget for every `Score` *above*
  the fitted cut, and none below it. Cheap for a local scorer; with a paid
  `Score` in that prefix, size `budget_usd` for it.

Needs the `[trained]` extra (scikit-learn). On a core-only install it raises a
directed `ImportError` rather than quietly keeping the default — identical code
must not produce a different threshold depending on which extras are installed.

The derived threshold survives `save`/`load`; its **provenance does not**
(`fit_report_` is a fit-time artifact and is never serialized). Keep
`fit_report_.model_dump_json()` beside the artifact if you need to show where the
number came from.

## Budget monitoring (`SpendMonitor`, ≤ $5)

```python
from langres.clients.openrouter import SpendMonitor

monitor = SpendMonitor(budget_usd=5.0)     # warns at 80%, raises past the cap
monitor.add(result.cost.usd_total)         # accumulate honest per-run spend
monitor.check()                            # warn / raise on cumulative spend
print(f"${monitor.spent:.2f} spent, ${monitor.remaining:.2f} left")
```

`SpendMonitor` is a KISS cumulative-cost **ledger** — it observes and warns/raises,
it does not throttle the LM. For a hard pre-flight cap on the run itself, wrap the
judge in a `BudgetedModuleRunner` and pass it to `evaluate_judge_on_candidates`. On
the zero-spend `DummyLM` path both report **$0.00**.

## Persisting & comparing runs (`capture_run` + `RunStore`)

Every surface above scores a run, prints it, and forgets it — no run id, no
config/data snapshot, no way to compare against last week's run. `capture_run`
adds the missing spine: it wraps a run, gives it a content-addressed identity, and
persists one JSONL line you can read back and diff across sessions. It is
**dependency-free** (stdlib + pydantic) and writes nothing unless you pass a `store`.

```python
from langres.architectures import FuzzyString
from langres.core import RunContext, RunStore, capture_run, compute_recipe_id

context = RunContext(
    experiment="fuzzy-string-sweep",
    resolver_config={"architecture": "FuzzyString", "threshold": 0.6},   # config snapshot (hashed)
    dataset_name="toy-companies",
    seeds={"split": 13},                                     # named seeds (hashed)
)

with capture_run(context, store=RunStore("runs/langres_runs.jsonl")) as run:
    result = FuzzyString(threshold=0.6).dedupe(records)
    run.log_metrics({"f1": 0.75}, metric_definition="pair_f1", headline_metric=0.75)
    run.record_cost(0.0)               # = SpendMonitor.spent for a paid architecture

runs = RunStore("runs/langres_runs.jsonl").read()            # list[RunRecord]
```

**What a `RunRecord` captures** — one frozen line per attempt:

- **Identity.** `recipe_id` = `sha256` over the *recipe fields* (`resolver_config`,
  `dataset_name`, `dataset_fingerprint`, `llm_model`, `seeds`, …); `attempt_id` =
  a unique `recipe_id` + start timestamp + nonce is the record PK. A resumed
  cell mints a new attempt; it never reopens a terminal attempt.
- **Config snapshot** — `resolver_config` (best-effort; `None` for a bespoke run
  with no registered config) plus `llm_model` / `blocking_k` / `method` / `budget_usd`.
- **Provenance, recorded but *not* hashed** — `git_sha` + `git_dirty`,
  `lockfile_hash`, `langres_version`, `python_version`, `platform`. So a dirty tree
  or a `uv.lock` bump does **not** mint a new `recipe_id`: it stays a dedup key over
  the *logical* experiment (config + data + seeds), stable across code churn.
- **Metrics** (`metrics` opaque dict + `metric_definition` + `headline_metric` +
  `per_seed_metrics`), **cost** (`spend_usd`, `budget_exceeded`), **artifacts**, and
  **status** (`running` / `completed` / `failed` / `budget_exceeded` — `running` is
  written at *start*, so a crashed run leaves a visible lone line).

**The API.** `capture_run(context, *, store=None, tracker=NoOpTracker(),
recipe_id=None, evaluation_id=None, cache_id=None, protocol=None,
attempt_id=None, suppress_error_details=False)` computes the
legacy recipe identity unless a new experiment `recipe_id` is supplied, writes
the `running` line, yields a handle (`log_metrics` / `record_cost` /
`record_measurements` / `log_artifact` / `set_status`), then finalizes the
terminal record on exit. The experiment fields are optional, so existing callers
and old JSONL rows remain valid. `store` accepts a path or a `RunStore`;
**`store=None` writes nothing**.
`RunStore.read()` collapses each attempt's `running`+terminal lines
**last-wins-by-`attempt_id`** and takes an `fcntl.flock` per append, so several
agents can write one file safely. Pass `tracker=` (an `ExperimentTracker`) to *also*
mirror params/metrics into MLflow or W&B; omit it for the JSONL-only path.
(`git_sha()` and `dataset_fingerprint()` live in `langres.tracking.runs`.)

**How the tracking `Settings` take effect (today).** `Settings` reads
`RUN_STORE_PATH`, `MLFLOW_TRACKING_URI`, and `MLFLOW_EXPERIMENT`, but they are
*not* auto-applied by `capture_run`:

- `RUN_STORE_PATH` is **not** wired as a default `store` yet — `capture_run`'s
  `store` still defaults to `None` (writes nothing), so you pass it explicitly:
  `capture_run(context, store=Settings().run_store_path)`. Threading it as the
  zero-config default is deferred to the benchmark/harness wrap.
- `MLFLOW_TRACKING_URI` / `MLFLOW_EXPERIMENT` are consumed by the **MLflow
  tracker** (`resolve_tracker("mlflow")` / `MlflowTracker`), not by `capture_run`
  — they take effect only when you pass that tracker. Likewise `WANDB_*` is read
  by `WandbTracker`. With no tracker (`NoOpTracker`) none of these are read.

**Idempotent replay — the agent move.** LLM runs are nondeterministic, so identity
is *same recipe → same `recipe_id`*, **not** same metrics. An agent re-running a
sweep skips a config it already paid for and checks its budget in two lines:

```python
completed = [r for r in RunStore("runs/langres_runs.jsonl").read() if r.status == "completed"]
already_ran = compute_recipe_id(context) in {r.recipe_id for r in completed}   # skip if True
remaining = 5.0 - sum(r.spend_usd for r in completed)                          # budget left
```

`RunContext.parent_run_id` threads lineage — a sweep parents its per-seed children;
a DSPy-compile run parents the eval runs that reuse its compiled program.

Runnable, zero-spend end to end: **`examples/research/experiment_tracking_demo.py`**
captures a two-threshold sweep, reads it back, and prints the two-run metric diff
plus the agent two-liner. Run it:
`uv run python examples/research/experiment_tracking_demo.py`.

## Versioned experiment contracts

`langres.experiments` is the import-light contract used by the shipped
architecture-neutral `Experiment` runner. It does not replace `RunStore`; its
identities and
measurements attach to the existing `RunContext` / `RunRecord` lifecycle.

```python
from langres.experiments import (
    EvaluationProtocol,
    ExperimentReport,
    TokenUsage,
    compute_evaluation_identity,
    compute_recipe_identity,
)

protocol = EvaluationProtocol.smoke(seed=0)
evaluation = compute_evaluation_identity(protocol)
recipe = compute_recipe_identity(context)
```

The four identities answer different questions:

- `recipe_id`: same logical architecture, data, split, and seeds. The experiment
  `compute_recipe_identity(RunContext)` excludes budget/retry/concurrency policy
  and also returns `legacy_recipe_id`; the established `compute_recipe_id`
  remains unchanged for old stores and callers.
- `evaluation_id`: same protocol, metrics, fixed test set, and hardware cohort.
- `cache_id`: same immutable stage output, including clean/dirty source,
  lock/environment, execution plan and operation, input fingerprint, and every
  resource slot's base/kind/revision/adapter/provider/endpoint-safe runtime
  identity. Credential-like runtime values are detected after normalizing
  header/config spelling (`X-API-Key`, `openai-key`,
  `Ocp-Apim-Subscription-Key`, underscores, and similar forms), including
  camel-case forms (`apiKey`, `accessToken`, `clientSecret`, `privateKey`) and
  headers represented as key/value tuple sequences. Cookie, `Set-Cookie`, and
  `Authentication` header forms are credentials too and are always redacted.
  Endpoint identity retains only an explicit allowlist of routing query
  parameters, so signed-URL credentials/signatures are never hashed or
  serialized.
- `attempt_id`: one concrete execution, still minted by `capture_run`.

Deterministic cache keys exclude seeds and attempts. Seeded keys require their
seed. Stochastic keys require repeat and attempt identity: the exact output may
be resumed inside that attempt, but it cannot substitute for an independent
repeat. Clean committed source can support an official cache claim only when
commit, lock, environment, and required model revisions are pinned; local model
resources additionally require a content digest. Dirty exploratory source
includes its tree/diff hash. Identity/protocol mappings accept JSON-shaped
values only; unordered sets are rejected instead of depending on process hash
order. Non-finite numbers are rejected recursively and canonical identity JSON
uses strict JSON (`NaN`/infinity are never hashed), including `Decimal` and
non-builtin real-number values. Default mapping fields are frozen too; omitting
a mapping never leaves a mutable default inside a frozen
protocol/resource/run/measurement object.
Tuple-valued protocol identity fields reject `set`/`frozenset` before Pydantic
coercion, so their order can never vary with `PYTHONHASHSEED`.

Measurements keep unknown facts as `None`; measured zero remains `0`.
`PriceSnapshot.reprice()` derives cost from stored token facts without rerunning
inference. Cache-token discounts require their specialized rate unless the
snapshot explicitly declares base-rate fallback. The exact-zero exception is
an inclusive `input_tokens=0`: unknown cache subsets are necessarily zero and
do not make repricing incomplete. `ExperimentReport` derives its
`evaluation_id` from the protocol, rejects rows outside the declared
benchmark/split/seed/cohort, retains completed, failed, budget-exceeded, and
missing cells, rejects duplicate logical cells (retries remain run attempts),
and offers cohort-safe aggregate, constraint, Pareto, markdown, and
split-seed-instability views. Every row carries a stable `variant_id`, so two
resource/config variants of the same named architecture remain separate in
duplicate detection, aggregates, and Pareto fronts. Pareto fronts compare
per-variant architecture aggregates inside one explicitly selected
benchmark/split/hardware slice, never raw repeats or mixed datasets. Incomplete
variants are excluded by default; the explicit `include_incomplete=True` view
retains completion/observation/failure/missing/total denominators. Aggregate
completeness is checked against the protocol's planned split seeds and
immutable `architecture_repeats` mapping, so an omitted row counts as missing
even when no explicit `status="missing"` record arrived. Undeclared
architectures safely default to one repeat; observed repeat indexes never
expand the plan, and an unplanned row is rejected. Aggregate
confidence intervals explicitly say `unavailable` until paired entity/cluster
observations exist; summary rows are never treated as independent bootstrap
samples. The package's
`paired_entity_bootstrap()` computes fixed-test-set uncertainty over paired
cluster/entity units rather than dependent pair rows, and reports
`insufficient` when fewer than two resampling units exist. Cluster identifiers
and within-cluster differences are canonicalized before seeded sampling, so
permuting input rows cannot change the interval.

Ordinary protocols may omit `budget_usd`, and a zero-cost official publication
may also be uncapped. Official eligibility requires dataset
fingerprints/revisions plus per-dataset or composite test-set identity. The
same test-set rule applies to exploratory comparisons: without a composite
`fixed_test_set_id`, every declared benchmark needs its own non-empty identity.
The
separate guarded paid-proof policy requires a configured **USD 20 stopping
threshold**. Because cost is observed only after a provider response, paid
execution can overshoot that threshold by the cost of one in-flight call.
`EvaluationProtocol.official_proof(...)` expands the fixed five-topology,
two-dataset acceptance matrix to exactly 18 cells before retries only when
`paid_proof=True` and every dataset/test provenance value is non-empty: one
deterministic attempt per cell and three attempts for the two LLM topologies.
Expansion revalidates that the stopping-threshold value is USD 20 even after an
unvalidated model-copy path.
`capture_run` deep-snapshots protocol and measurement mappings once, reuses the
protocol snapshot for running and terminal records, and persists immutable
JSON-shaped values so caller mutation cannot rewrite recorded provenance. It
also validates and freezes one `RunContext` snapshot before computing
`recipe_id`; running and terminal records share that exact context object, so
mutating a caller-owned config or seed mapping cannot drift identity after the
run starts. Context tags and run artifacts, including their empty defaults and
terminal artifact updates, use the same deep-immutable snapshot contract.

## Self-tuning: the autoresearch loop (`langres.optimize`)

Every surface above measures *one* configuration you chose. The **autoresearch
loop** closes the outer loop: it **propose**s configs from a search space,
**run**s and **evaluate**s each into metrics, and **keep**s the one an
`Objective` prefers — a small, deterministic hill-climber. Because ER F1
saturates near 99%, the loop steers on a **loss-like signal, not a thresholded
F1**: `candidate_recall@budget`, `log_loss`, or a quality×cost Pareto front.

`langres.optimize` is the one-call facade; it is **import-light** (`optimize` and
`score_blocking` are root exports, but every heavy import — faiss, the benchmark
loader — is lazy inside the call, so a bare `import langres` never pulls the
[semantic] stack; `tests/test_import_budget.py` guards this).

```python
from langres import optimize
from langres.autoresearch.objective import Objective
from langres.autoresearch.search_space import SearchSpace

# 1. A SearchSpace is a declarative Cartesian grid of blocker configs. k_neighbors
#    is the INNERMOST axis, so one vector index is built per
#    (embedding_model, metric, text_field) group and reused across every k.
space = SearchSpace(
    blocker=("vector",),
    embedding_model=("all-MiniLM-L6-v2",),   # local + free ($0, offline)
    metric=("cosine", "L2"),
    text_field=("embed_text", "title"),
    k_neighbors=(5, 10, 20, 40, 80),         # ascending: recall climbs with k
)

# 2. An Objective is the immutable keep-if-better rule. Maximize a continuous
#    recall signal subject to a reduction-ratio floor (>=98.5% of the |A|x|B|
#    comparisons eliminated) — a real recall@budget tradeoff, not a saturated F1.
objective = Objective.maximize(
    "candidate_recall", subject_to=[("reduction_ratio", ">=", 0.985)]
)

# 3. optimize() loads the benchmark once, drives the loop, and persists EVERY
#    trial (accepted + rejected) to the local JSONL at store=.
result = optimize(
    space, objective, "amazon_google",
    store="tmp/autoresearch/ag_blocking.jsonl",   # gitignored; store=None writes nothing
    seed=0,
)
print(result.best_config, result.best_metrics)     # the winning feasible config
```

**Defining the `Objective` — three ergonomic constructors.** An `Objective`
bundles one or more goals with zero or more feasibility constraints
(`(metric, op, threshold)` triples, `op` in `>= <= > <`). A candidate that
violates any constraint is never kept; among feasible candidates the incumbent is
displaced only by a strict Pareto win (`>=` on every goal, `>` on at least one) —
ties and incomparable trade-offs keep the incumbent, so the loop is monotone.

```python
# single maximize goal, optionally constrained
Objective.maximize("candidate_recall", subject_to=[("reduction_ratio", ">=", 0.985)])

# single minimize goal (e.g. log_loss, cost) — the matching vertical's steering signal
Objective.minimize("log_loss")

# multi-objective Pareto front — never scalarized (recall up, work down)
Objective.pareto([("candidate_recall", "maximize"), ("reduction_ratio", "maximize")])
```

**Where results are stored — local JSONL only, today.** `optimize(store=...)`
appends **every** trial — accepted, over-budget rejects, and scorer failures — as
one line to a local `RunStore` JSONL (the same `tracking.runs` spine as
`capture_run` above), so the full audit trail is durable off-git. `store=None`
persists **nothing** (the offline path); the same `LoopResult` is returned either
way. Read the trail back with `RunStore(path).read()`:

```python
from langres.tracking.runs import RunStore

records = RunStore("tmp/autoresearch/ag_blocking.jsonl").read()   # last-wins per attempt
accepted = [r for r in records if (r.metrics or {}).get("accepted") == 1.0]
```

The `RunStore` JSONL is the durable local record; `store=None` skips it entirely
(the offline path). For a durable, off-laptop **dashboard**, pass a `tracker=`
**spec** — a backend name, an already-built instance, a sequence of either
(fan-out), or `None` (the default, no-op) — and `optimize` resolves it internally
via `resolve_tracker`, mirroring the `matcher="..."` string dispatch:

```python
# Local-first: no credentials, no network -- writes to a local trackio SQLite store.
result = optimize(space, objective, "amazon_google", tracker="trackio")

# An instance configures the backend (e.g. HF-Space sync); a sequence fans out
# to several backends at once.
from langres.tracking.trackers import TrackioTracker
result = optimize(space, objective, "amazon_google",
                   tracker=[TrackioTracker(space_id="user/space"), "mlflow"])
```

Set `HF_TOKEN` and configure a `space_id` (`TrackioTracker(space_id="user/space")` or
`TRACKIO_SPACE_ID`) to additionally sync the dashboard to a Hugging Face Space (and
`TRACKIO_DATASET_ID`/`dataset_id` for a persistent HF Dataset) — omitted, this stays
local-only. Every trial the loop already logs to `RunStore` (accepted, over-budget
rejects, and scorer failures alike) also streams to the tracker via the same
`capture_run` call, so nothing needs to be wired twice. Also deferred: swapping the
exhaustive grid proposer for an Optuna/LLAMBO one, and the **matching vertical**
(steering a judge on `log_loss` / AUC-PR) plus small-LM fine-tuning. **M1 proves the
loop on the blocking vertical only** (epic #145).

### Worked proof — climbing blocking recall@budget on amazon_google

`examples/research/blocking_recall_autoresearch.py` runs exactly the loop above
over the 20-config grid at **$0, offline** (local MiniLM embeddings, no LLM; the
benchmark is vendored). amazon_google is a genuinely hard, *unsaturated* two-source
linkage benchmark — blocking recall plateaus ~0.84, never reaching a 0.90 gate —
which is what makes the climb and the budget tradeoff honest rather than a
foregone conclusion. A measured run:

- The incumbent `candidate_recall` **climbs** as `k` grows within the winning
  `(metric, text_field)` group: **0.7568 → 0.8129 → 0.8317 → 0.8388** for
  `k = 5 → 10 → 20 → 40`.
- `k = 80` is **rejected as over-budget** — it spends ~2× the comparisons for no
  extra recall, so its `reduction_ratio` (0.9776) breaches the 0.985 floor. The
  loop keeps the best *feasible* incumbent. The budget is a real gate, not
  decoration.
- **20 trials logged (4 accepted / 16 rejected)** to the gitignored
  `tmp/autoresearch/` JSONL; ~41 s wall-clock, **$0**.

```bash
uv run --env-file .env python examples/research/blocking_recall_autoresearch.py
# needs the [semantic] extra: uv sync --all-extras --no-extra finetune
```

## W3 paid smoke — SelectMatcher vs pairwise, measured

`examples/research/w3_paid_smoke.py` is the ≤$10, SpendMonitor-capped operator run
that puts both surfaces above on a real model at once: it grades a **set-wise
`SelectMatcher`** (one LLM call per anchor group) against an ordinary **pairwise
judge** (one call per pair), same model on both arms, side by side on
Amazon-Google via `evaluate_judge_on_candidates` / `pair_pr_curve`. Verified at $0
with `DummyLM` in `tests/examples/test_w3_paid_smoke.py`; the single paid run cost
**$4.65 total** across two model points.

**The measured finding is honest and nuanced — set-wise is *not* a clean win.** It
edges *ahead* of pairwise on the frontier model (gpt-4o, +0.049 F1) but falls
*behind* on the mid-tier model (gpt-4o-mini, −0.068 F1): the one-call-per-group
task is harder multi-candidate reasoning, and a weaker judge handles it less well.
Set-wise consistently trades precision for recall, makes **3–5× fewer LLM calls**
but costs **more dollars** (token-heavy group prompts), and ComEM's published +16
F1 does **not** replicate at that magnitude here. Full two-point table, P/R split,
and reproduction commands:
[`docs/research/20260703_w3_paid_smoke_results.md`](research/20260703_w3_paid_smoke_results.md).

## Signal log — the flywheel inlet (`JudgementLog`)

Every `ERModel`'s `.compare()`/`.dedupe()` take an opt-in, keyword-only `log=` (a
`langres.JudgementLog` or a path — `None` by default, zero overhead):

```python
from langres import JudgementLog
from langres.architectures import FuzzyString

log = JudgementLog("runs/judgements.jsonl")
result = FuzzyString(threshold=0.6).dedupe(records, log=log)

rows = log.read()  # round-trips every line written
```

Every judge call appends one JSON line: pair ids, `score`, the judge's own
`decision` plus the caller's `verdict` (its `predicted_match` — a decider's
`decision`, else `score >= threshold`), the judge's `confidence` /
`confidence_source`, `model`, `cost_usd`, `decision_step`, optional explicit
topology `stage_id`, `timestamp`, and a schema-version field `"v": 4` (bumped
1→2→3 for the decision contract and 3→4 for stage-aware logging; `read()`
backfills `decision` from `verdict` for older v1/v2 rows). A retrieval or
reranking stage that does not feed a binary threshold directly records
`verdict=null`, rather than being mislabeled with a later match cut. The
`stage_id` is the exact public execution-plan step id, so experiment tooling can
join log rows to plan metadata directly. Record content is **off by
default** — pass `JudgementLog(path, features=True)` to additionally log
`reasoning` and the judge's raw `provenance` (comparison levels,
similarities, token counts, ...): this may contain PII (the record content a
judge reasoned over), and JSONL is plaintext on disk.

Implementation note: `JudgementLog` is a plain file sink, not a `Matcher`.
`log=` wraps the resolved matcher in a `LoggingMatcher` — a small boundary
component (the same pattern `SpendCappedMatcher` uses) that logs each
`PairwiseJudgement` as it streams past without materializing the whole
judgement stream. It is a transient, per-call wrapper built inside `_scorer()`
around the model's current `matcher` slot — it never touches `self.module`, so
it is intentionally excluded from a saved artifact: `.save()` persists the
model's components, never a `log=` wrapper from one past call.

This is the flywheel's inlet; the harvest half is below.

## Which pairs went wrong, and why (`failure_pairs`)

`profile_failure_mode` counts errors per slice. `failure_pairs` shows the pairs themselves.
Both read `JudgementLog` rows; put the rows of several matchers in one list to compare them.

**Give each matcher one name first.** Rows are grouped by `model`. A cascade logs the model behind each
answer, so it would count as several matchers, and rows without a `model` all count as one:
`rows = [{**row, "model": "my cascade"} for row in rows]`.

```python
from langres.data.data_profile import failure_pairs

rows = [
    {"left_id": "a1", "right_id": "b1", "score": 0.9, "verdict": True, "model": "glide"},
    {"left_id": "a2", "right_id": "b2", "score": 0.1, "verdict": False, "model": "glide"},
]
records = {
    "a1": {"name": "Sony DSC-W150 red"},
    "b1": {"name": "Sony DSC-W150 blue"},
    "a2": {"name": "Canon EOS"},
    "b2": {"name": "Nikon D60"},
}
found = failure_pairs(
    rows, gold_pairs=[], records=records, reasons={("a1", "b1"): "other colour"}
)
page = found.to_html()  # self-contained, no JavaScript; write it to a file
prompt = found.to_analyst_prompt(max_errors=100, seed=0)  # nothing is sent anywhere
```

- **Correct** means that every matcher answered and was right. If nobody was wrong but a
  matcher abstained or has no answer, the pair is **undecided**: counted on the page, not
  shown as wrong and not exported as correct.
- **Reasons come from you.** `profile_failure_mode(reasons=...)` counts the errors per
  reason. The analyst text leaves your reasons out, so that the analyst reaches its own.
- **Test the analyst's proposal on other pairs.** The text names every pair it shows, and
  the same `seed` gives the same choice. Set some pairs aside before you export.
- Page and prompt contain the full text of the records you pass.

`examples/research/failure_map.py` uses both on eight datasets.

## Flywheel harvest — verdicts + corrections → a better threshold (`langres.core.harvest`)

The outlet of the flywheel (W2.4): turn a `judgements.jsonl` log plus a
`corrections.jsonl` review-queue export into **labeled pairs**, and feed them to
`derive_threshold` — its first production caller. langres owns the contract and
the harvest; the human-review UX (the queue a reviewer clicks) stays downstream.

```python
from langres import JudgementLog
from langres.core.harvest import (
    CorrectionLog, harvest_labeled_pairs, derive_threshold_from_pairs,
)

rows = JudgementLog("runs/judgements.jsonl").read()      # the inlet's output
corrections = CorrectionLog("runs/corrections.jsonl").read()

pairs = harvest_labeled_pairs(rows, corrections)  # verdicts as weak labels,
                                                  # corrections overriding them
threshold = derive_threshold_from_pairs(pairs)    # data-driven, not hand-set
```

`harvest_labeled_pairs` emits one `LabeledPair` per judgement row; its label is
the logged `verdict` (a weak label) unless a `Correction` covers the same pair
(matched order-independently by id set), in which case the human label wins and
`source="correction"` records the override. Deriving from verdicts **alone** just
recovers the judge's own cut — self-training on your own labels teaches nothing;
the human corrections are what carry new signal.

**The two flywheel JSONL schemas:**

- `judgements.jsonl` (written by `JudgementLog`) — `{"v":1, "left_id", "right_id",
  "score", "verdict", "model", "cost_usd", "decision_step", "timestamp"}`.
- `corrections.jsonl` (the `Correction` contract, written by a review tool) —
  `{"v":1, "left_id", "right_id", "label"}` required, plus optional audit fields
  `original_score` / `original_verdict` / `reviewer` / `timestamp`.

Runnable demo: `examples/flywheel_threshold_harvest.py` reads committed
Fodors-Zagat fixtures, derives the threshold before vs. after corrections, and
scores both on a **held-out gold** split (never used to derive the threshold). 40
simulated corrections move held-out pair-F1 from ~0.56 to ~0.71 — a real gain in
the correct direction, not circular self-training. Regenerate the fixtures at $0
with `examples/data/flywheel/generate_fixtures.py`.

## See also

- `examples/research/first_experiment.py` — real zero-network first experiment.
- `examples/research/experiment_matrix.py` — multiple benchmarks, splits, seeds,
  and recipes.
- `examples/research/trackio_reproduction.py` — local-only Trackio rerun.
- `examples/research/reprice_tokens.py` — stored-token repricing.
- [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) — identity and publication
  handoff.
- [`docs/BENCHMARKS.md`](BENCHMARKS.md) — the benchmark portfolio + registry
  (`list_benchmarks` / `get_benchmark`), and the `evaluate()` bring-your-own-data
  scoring walkthrough.
- `examples/research/portfolio_race.py` — registry-driven race over every loadable
  benchmark (offline by default; optional capped LLM row).
- `examples/research/blocking_recall_autoresearch.py` — the autoresearch loop
  (`langres.optimize`) hill-climbing blocking recall@budget on amazon_google, $0/offline.
- `examples/research/m4_experiment_loop.py` — the runnable zero-spend loop documented here.
- `examples/research/m4_dspy_judge.py` — DSPyMatcher compile + save/load round-trip.
- `examples/research/m4_calibration.py` — honest held-out `derive_threshold` lift on AG.
- `examples/research/threshold_default_study.py` — should `fit(derive_threshold=True)`
  be the *default*? The whole portfolio × 2 $0 scorers × 3 seeds, graded on a
  corpus-disjoint split; `--render <json>` reprints every table from the tracked
  artifact without re-measuring.
- `examples/judgement_log_demo.py` — `JudgementLog` write-then-read round-trip.
- `examples/flywheel_threshold_harvest.py` — harvest verdicts + corrections → a
  re-derived threshold, with before/after held-out gold F1.
- `examples/research/experiment_tracking_demo.py` — persist runs with `capture_run`
  + `RunStore`, diff two runs across sessions, and the agent idempotency/budget two-liner.
- `examples/research/m3_race.py` / `examples/research/m3_zero_spend_race.py` — multi-method races.
