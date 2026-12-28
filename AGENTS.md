# Agent Guidelines for langres

> **Lean router.** Detail lives in modular rules under `.claude/rules/` and in
> `docs/`. Claude Code may auto-load those rules by scope; Hermes and other
> agents must read the relevant rule before writing code in its domain.
>
> **Keep docs in sync with code.** When a change touches behavior, paths,
> commands, conventions, or data contracts that this file, a rule, or anything
> under `docs/` describes, update the relevant doc/rule in the **same** change —
> not a follow-up. Stale docs mislead silently.

## Project Overview

**langres** is a Python entity resolution framework in early development. Its
research vocabulary is **resources** (model-bearing `Embedder`/`Reranker`/`LLM`
capabilities), **operations** (ordered `Retrieve`/`Rerank`/`Select`/
`Generate`/`Parse`/cluster transformations), and named **recipes**
(`Retrieve`, `RetrieveRerank`, `RetrieveLLM`, `RetrieveRerankLLM`). These sit
alongside the established named architectures (`FuzzyString`,
`VectorLLMCascade`) over declarative `ERModel` (`Resolver`) and low-level core
contracts. The classic Blocker/Comparator/Matcher/Clusterer slots remain a
compatibility surface; use `docs/reference/research-vocabulary.md` for the
explicit migration map. There is no `matcher="auto"` or module-level
`langres.link`/`langres.dedupe`, and no `tasks`/`flows` layer.

**Current Stage**: The initial POC — validating classical rapidfuzz, semantic
vectors, and hybrid blocking + LLM matching — is **complete**;
`docs/POC.md` is an archived historical record. langres is now a shipped 0.x
beta on PyPI under Apache-2.0.

**📋 See `docs/ROADMAP.md` for current direction and milestones** and the root
`CHANGELOG.md` for what shipped.

**Current focus**: Building production-quality `langres.core` primitives under a **tiered coverage policy** (95–100% on the `core` contract, behavior/smoke on harness code — see `.claude/rules/testing.md`). This is NOT throwaway prototype code—these components will become the foundation of the full library.

## How I Work — Rules (`.claude/rules/`)

Treat the following as the rule router. Claude Code may auto-load these files;
Hermes and other agents must load the always-on rules and read each relevant
path-scoped rule before editing files in its scope.

**Always-on:**
- `expert-knowledge.md` — verify-before-asserting, hypotheses ≠ facts, own the failure, stay in scope, **commit before the worktree disappears**, timeouts. The baseline for how to reason and act.
- `data-safety.md` — irreversible-actions guardrail; uncommitted changes are sacred.
- `context-management.md` — delegate output-heavy ops to subagents; parallelize independent work.

**Path-scoped:**
- `python-style.md` *(`**/*.py`, `pyproject.toml`)* — type hints, Pydantic-first, `uv`, no `print()`, naming.
- `component-design.md` *(`src/**`)* — the layered API (architectures → ERModel → core), design principles, lightweight & composable / SRP, common patterns, adding components (incl. the three judge-dispatch sites).
- `testing.md` *(`tests/**`)* — tiered coverage (high on `core`, behavior-focused on harness), markers, human-like dev-iteration loop.
- `token-efficiency.md` *(`.claude/agents|skills|commands/**`)* — agent cost discipline (Edit-over-Write, Grep-before-Read, JSON-between-agents, reasoning-tier).

## Skills

- `prompting-Codex-4` — expert guidance for prompting Codex 4.x models (XML patterns, behavioral fixes, extended thinking). Use when writing system prompts for the LLM judge / matching modules, or any agent definition.

## Project Structure

```
langres/
├── src/langres/
│   ├── architectures/  # Named pipelines/recipes: FuzzyString, VectorLLMCascade, Retrieve*
│   ├── resources/      # Import-light Embedder/Reranker/LLM contracts, fakes, lazy adapters and Ops
│   ├── cli.py          # langres CLI, enumerated from add_parser: info (install diagnostic) / review / export-csv / import-csv (labeling loop) / experiments, whose OWN subcommands are reproduce / verify (`langres experiments reproduce`)
│   ├── core/           # Low-level primitives + the Resolver
│   │   ├── resolver.py     # ERModel (aliased Resolver): the class + from_schema / fit / the anchor surface; no matcher="auto"
│   │   ├── _model_state.py, _model_run.py, _model_persist.py  # ERModel split by responsibility: what it IS / how it runs / how it persists
│   │   ├── _bulk_pairs.py      # the fast path of resolve/dedupe for exactly AllPairsBlocker + StringComparator (text and kind="geo" features) + WeightedAverageMatcher: numpy skips pairs that cannot reach the cut, the ordinary stages score the rest. It mirrors StringComparator.compare + feature.combine_present: change them together
│   │   ├── _artifacts.py           # save/load leaf (paths, manifest plumbing) under _model_persist
│   │   ├── inputs.py       # normalize_records: raw dicts -> (schema, normalized records); schema inference for a schema-less dedupe()/compare()
│   │   ├── results.py      # LinkVerdict / DedupeResult — architecture + backbone + score_type + threshold
│   │   ├── registry.py     # component config-registry (type_name -> class) for save/load
│   │   ├── blocker.py, blockers/   # AllPairsBlocker, VectorBlocker
│   │   ├── comparator.py           # StringComparator, ComparisonVector
│   │   ├── geo.py                  # haversine_metres (arrays, numpy) + point_distance_metres (one pair, math, much faster): distance between coordinates; change them together; not re-exported from langres.core
│   │   ├── matcher.py, matchers/   # Matcher ABC + LLMMatcher, CascadeChainMatcher, etc. Every judge CLASS is now *Matcher, but only 5 of the 12 module names carry the old `_judge` suffix (cascade_judge, dspy_judge, llm_judge, random_forest_judge, select_judge) — the rest are plain (cascade, embedding_score, fellegi_sunter, rapidfuzz, weighted_average, model_ref, transformers_backend). Grep the class, not the filename
│   │   ├── clusterer.py            # Clusterer (transitive closure)
│   │   ├── runs.py, judgement_log.py, trackers/  # → back-compat SHIMS; observability moved to langres.tracking (below). `# TEMPORARY: deleted by the W2 sweep`
│   │   ├── calibration.py, finetune.py, fit_report.py, methods_prompt.py, methods_calibrate.py  # W2 back-compat shims → langres.training.* (real modules moved; marked `# TEMPORARY: deleted by the W2 sweep`)
│   │   ├── reports.py              # inspection/evaluation report models (ScoreInspectionReport, BlockerEvaluationReport, ...)
│   │   └── usage.py                # LLMUsage + CostTrack — the token/cost leaf (imports nothing from langres)
│   ├── optimize.py     # langres.optimize / score_blocking: the import-light facade (stdlib-only module top; every engine import is lazy). A MODULE, not a package — `langres.optimize` is a CALLABLE, so a submodule under that name is unreachable by attribute traversal (`import langres.optimize.loop as l` → ImportError). The engine lives next door:
│   ├── autoresearch/   # the autoresearch ENGINE — blocking search, NOT ER modelling, so it sits outside core (depends on core one-way; core imports nothing from here)
│   │   ├── __init__.py     # docstring only — exports NOTHING, which is what keeps it import-light (factory/blocker_optimizer are heavy)
│   │   ├── objective.py / search_space.py / factory.py / loop.py  # the keep-if-better scorer, the config grid, config→blocker (HEAVY), the propose→run→evaluate→keep driver
│   │   └── blocker_optimizer.py  # BlockerOptimizer (Optuna study; optuna is dev-only — lazy-import only)
│   ├── tracking/       # observability, NOT ER modelling — beside core (one-way dep; the langres.core facade re-exports these for back-compat): runs.py (RunContext/RunStore + capture_run), judgement_log.py (JudgementLog/LoggingMatcher), factories.py (create_*_tracker), trackers/ (ExperimentTracker + lazy Mlflow/Wandb/Trackio adapters)
│   ├── experiments/    # import-light research contracts + lazy Experiment runner: protocol/identities, immutable StageArtifactStore, score-once replay, measurements/statistics/reports; extends tracking runs rather than creating another store/executor
│   ├── report/         # the shared $0 rendering seam (presentation, NOT modelling — so it sits beside core, not in it)
│   ├── plotting/       # OPTIONAL matplotlib charts over a BlockerEvaluationReport: plot_score_distribution / plot_rank_distribution / plot_recall_curve / plot_evaluation_summary. __init__ exports NOTHING (import-light) — reach them via `from langres.plotting.blockers import ...`. matplotlib is imported INSIDE each function and is NOT declared in pyproject.toml at all (no extra, not even the dev group), so callers must `pip install matplotlib` themselves — there is no `langres[plotting]`; contrast report/, which renders at $0 with stdlib-only inline SVG
│   ├── curation/       # human-in-the-loop labelling + gold-set cold-start (the dissolved langres.bootstrap). core/{review,harvest,anchor_store,canonicalizer}.py are TEMPORARY W2-sweep back-compat shims re-exporting from here
│   │   ├── review.py       # select_for_review + ReviewQueue (pick the uncertain margin)
│   │   ├── harvest.py      # Correction/CorrectionLog, harvest_labeled_pairs, derive_threshold_from_pairs, align_pairs
│   │   ├── anchor_store.py         # AnchorStore / ClusterDelta (hold the anchors; assign incoming records). Two modes: without a policy (default) fixed anchors in anchor_store.json v1; with an AssignPolicy the EntityLog is the ONLY copy of records + entities and the vector index a cache of it
│   │   ├── assign_policy.py        # AssignPolicy + decide(): the pure link / new / review rule. Leaf: scores and stores nothing
│   │   ├── entity_log.py           # EntityLog / EntityEvent / replay: append-only JSONL history of which record is in which entity + record content. Checks and stores decisions, makes none. Written by AnchorStore (with an AssignPolicy) and golden_records.py
│   │   ├── canonicalizer.py        # Canonicalizer (survivorship: fold a cluster into one golden record); .merge() -> MergedRecord with per-field provenance
│   │   ├── golden_records.py       # GoldenRecords: merged record per entity COMPUTED from an EntityLog (never stored), + merge/split/undo events
│   │   └── base.py, miners.py, models.py, labelers.py, bootstrapper.py, report.py, _pairs.py  # gold-set cold-start: Miner/Labeler, HardNegativeMiner, GoldPair/GoldSet, Bootstrapper, BootstrapReport
│   ├── training/       # fitting/calibrating a matcher (what PRODUCES a tuned model, NOT ER modelling — beside core, like report/): finetune (QLoRA, [finetune] lazy), calibration (derive_threshold/Calibrator, [trained]), fit_report (FitReport), methods_prompt (Bootstrap/MIPRO/GEPA), methods_calibrate (Platt/Isotonic). core → training is non-zero by design (resolver.fit + _exports/_training) — see tests/test_import_tangle.py
│   ├── methods.py      # method registry / _make_module_builder (benchmark path)
│   ├── hub.py          # safe save_pretrained/from_pretrained/push_to_hub adapter
│   ├── clients/        # OpenRouter client, SpendMonitor, pricing
│   ├── metrics/        # ER metrics + diagnostics (metrics/analysis/debugging/diagnostics) — they SCORE a resolution, not the modelling contract, so beside core; public via langres.eval, back-compat shims at core.metrics/.analysis/.debugging/.diagnostics
│   ├── benchmarks/     # ER benchmark HARNESS (internal plumbing) — runner.py (run_method(s)→BenchmarkTable) + judge_eval.py (evaluate/evaluate_judge_on_candidates, BudgetedModuleRunner). __init__ exports NOTHING (import-light). Reached ONLY via langres.data.get_benchmark(...) + langres.eval.evaluate(...); depends ONE-WAY on the benchmark SPEC in data/benchmark.py. Old core.benchmark path = TEMPORARY W2-sweep shim
│   └── data/           # benchmark dataset loaders (FZ, Amazon-Google, ...); benchmark.py = the benchmark SPEC (Benchmark protocol + PairTrack/gold_pairs_from_clusters a dataset carries; import-light, the langres.benchmarks harness depends on it one-way); geoer.py = GeoER place pairs and magellan_784.py = 24 small pair sets, flexer.py = product pairs with several labels each and billiger.py = German/English offers (none of them ships data, external entries in registry.py)
├── tests/              # Test suite
├── examples/           # Usage examples (quickstart_models.py is the offline quickstart)
└── docs/               # Documentation
```

**Not built yet** (roadmap — do not reference as existing): `tasks`/`flows`
modules, a general `Optimizer`, a synthetic data generator.

## Dependencies

**Core** (always installed, `uv sync`): Pydantic + pydantic-settings (validation), rapidfuzz (string similarity), networkx (graph clustering), numpy. The string-judge/`AllPairsBlocker` path works with only these.

**Extras** (opt-in, `uv sync --all-extras` or `pip install langres[semantic,llm,trained]`):
- `[semantic]` — sentence-transformers, torch, faiss-cpu, onnxruntime/optimum, qdrant-client (`VectorBlocker`, embeddings, vector indexes).
- `[llm]` — litellm, dspy-ai, openai (`LLMJudge`, DSPy-compiled judges).
- `[trained]` — scikit-learn (`RandomForestJudge`, the W1.2 trained-family judge, and `langres.training.calibration.derive_threshold`).
- `[trackio]` — local-first Trackio dashboards; no network unless a Space is configured.
- `[hub]` — remote Hugging Face artifact download/upload; local `save_pretrained`/`from_pretrained` need no Hub client.

These heavy/optional symbols resolve lazily (PEP 562 `__getattr__` in `langres/core/__init__.py` and `langres/clients/__init__.py`) so a bare `import langres` never pulls torch/litellm/faiss/scikit-learn into `sys.modules` — see `tests/test_import_budget.py`. Optuna/wandb/langfuse/ranx are dev-only (`[dependency-groups] dev`), for eval tooling, not the production `dedupe()`/`compare()` path (scikit-learn is duplicated in the dev group too, so the repo's own test suite doesn't need `--all-extras` for a bare `uv sync`).

**Dev tools**: ruff (format + lint), pytest + pytest-cov (tests), mypy (strict-mode type checking).

## Important Notes

- **Always verify claims before you assert them.** Never present an unverified hypothesis — about code, tooling, model/library capabilities, or data — as fact. Check the source, run the code, read the data first; if you can't, label it explicitly as unverified. (Detail in `.claude/rules/expert-knowledge.md`.)
- This is an **early-stage project** - expect significant changes
- Prioritize clean, testable code over premature optimization
- Document design decisions in code comments
- Focus on the core use cases: Deduplication and Entity Linking (V1 scope)

## Agent Analysis & Expert Feedback (`.agent/`)

The `.agent/` folder contains external expert analyses of the langres project:

- **`.agent/genalysis/20251029_er_use_cases_expert_analysis.md`**: Taxonomy of 18+ entity resolution use cases, mapping each to langres components, identifying gaps (incremental resolution, temporal support, streaming), and comparing langres to state-of-the-art ER systems (Dedupe.io, Splink, Zingg). Essential for understanding production requirements and missing features.
- **`.agent/genalysis/20251029_comprehensive_documentation_evaluation.md`**: Expert evaluation (7.5/10) of architecture, feasibility, critical problems (blocking scalability, DSPy cost, clustering guarantees), and production-readiness gaps.

**When to consult**: before planning new features (check if already identified as a gap); when considering production requirements; when prioritizing work (these docs separate critical from nice-to-have).

**Note on documentation structure**: Keep `AGENTS.md` concise and actionable. Substantial new guidance (>50 lines) belongs in a focused `.claude/rules/*.md` or `.agent/` doc linked from here, not inline — this keeps the always-on instructions scannable.

## Reference Documentation (`docs/`)

- **`docs/ROADMAP.md`** ⭐ **START HERE / DIRECTION** — the post-POC vision: langres as the composable ER seam; the feature-bag architecture; the use-case compass; verifiable milestones M0–M6. Read before planning new work.
- **`docs/POC.md`** — archived original POC validation plan; historical record only.
- **`docs/TECHNICAL_OVERVIEW.md`** — API reference and data contracts (`PairwiseJudgement`, `Candidate`, method signatures, expected inputs/outputs).
- **`docs/USE_CASES.md`** — use-case taxonomy and roadmap (V1 / V1.1 / out-of-scope; streaming, temporal, collective resolution).
- **`docs/DX_RESOLVER.md`** — before/after of the M0 `Resolver`: the manual lambda pipeline vs. the declarative `from_schema` + `save`/`load` path.
- **`docs/EXPERIMENTS.md`** — experimentation DX getting-started: the `run_methods` full-pipeline race vs. `evaluate_judge_on_candidates` (judged-once) for compiled/paid judges; `derive_threshold` to kill magic constants; the `SpendMonitor` budget seam.
- **`docs/REPRODUCIBILITY.md`** — identities, compatible cohorts, clean/dirty claims, local/Trackio/Hub handoff, and privacy defaults.
- **`docs/reference/research-vocabulary.md`** — canonical resources/operations/recipes vocabulary and the legacy Blocker/Matcher/Judge migration map.
- **`docs/HUGGING_FACE.md`** — validated local/Hub artifact lifecycle, immutable revision pinning, model-card facts, and claim levels.
- **`CHANGELOG.md`** (repo root) — release history (0.4.0 / 0.3.0 / 0.2.0); pre-0.2.0 POC milestone history is preserved in git history and `docs/research/`.
