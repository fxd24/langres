# Plan: a fast free pipeline, then a search over all of it

Status: draft for review, 2026-12-23. Nothing here is built.

## Why

One `dedupe` run is the unit of every experiment. Measured on an M1 Max with
`FuzzyString` on `febrl_dedup` (10 text fields, all pairs):

| Records | Pairs | langres today | Same scores in bulk, one core |
|---:|---:|---|---|
| 500 | 124,750 | 5.9 s, 0.95 GB | not measured |
| 1,000 | 499,500 | 23.9 s, 3.5 GB | 0.59 s, 0.14 GB |
| 5,000 | 12,497,500 | not run | 13.9 s, 0.84 GB |

The groups were identical on 600 records. A profile shows the time goes into building,
copying and validating Pydantic objects per pair, not into rapidfuzz.

With the per-field similarities kept in memory, a random search over 10 weights and a
cutoff ran 2,892 trials in 25 s (2,500 records, 706,518 pairs kept). That dataset is
synthetic and nearly solved by the cutoff alone, so it shows speed, not quality.

Not measured: embedding pipelines and model calls.

## Goal

1. `FuzzyString().dedupe` on 1,000 records in under 1 s and under 0.5 GB, with the same
   clusters as today.
2. Trying new weights, cutoff or clusterer on already compared pairs in milliseconds.
3. `langres.optimize` can tune the whole free pipeline, with the final score taken once
   on data the search never saw.

## Part 1: compare and score in bulk

**New leaf `core/feature_table.py`: `FeatureTable`.** Columns, not objects: left and
right record positions (int32), one float32 similarity column and one present flag per
field. Methods: `scores(weights)` and `select(mask)`. Numpy only.

**Two optional Protocols**, like `Inspectable`; `Comparator` and `Matcher` get no new
abstract method, so custom subclasses keep working:

- `BatchComparator.compare_batch(entities, left, right) -> FeatureTable`:
  `StringComparator` with `rapidfuzz.process.cpdist` / `cdist`.
- `BatchMatcher.score_batch(table) -> scores`: `WeightedAverageMatcher`, with the same
  missing-value rule and evidence floor as `combine_present`.

**Where it runs.** `dedupe` and `resolve` need only the pairs above the cutoff.
When the model is classic (no `_ops`), the blocker is `AllPairsBlocker`, comparator and
matcher support batches (exact class, not a subclass that may override scoring), and
there is no `log`, the run goes block by block (about 1 million pairs): compare, score,
keep survivors, drop the rest. Survivors become ordinary `PairRow`s for the existing
clusterer. Every other case takes today's path unchanged. `predict`, `candidates` and
`log=` still return every pair with full provenance and stay slow.

**Same results, exactly.** Python 3.12+ `sum` corrects rounding and numpy does not, and
float32 is coarser than float64. So similarities are computed in float64 for the
decision, and every pair within 1e-6 of the cutoff is rescored by the existing scalar
code. Survivor scores also come from the scalar code, so pivot clustering sees the same
order. Tests compare both paths over random schemas, weights (including zero), missing
values and cutoffs taken from actual scores, for both clusterers.

**Limits kept.** All pairs is still quadratic: about 14 s at 5,000 records. The next
gain is fewer pairs, not faster ones.

## Part 2: remember slow steps

`Prepared` holds the outcome of the expensive steps for one dataset and one config:
candidate pairs and `FeatureTable`. Changing weights, cutoff or clusterer reuses it;
changing fields, comparison algorithm or blocker rebuilds only what depends on it.
In memory first, one instance per search. No disk cache until a measured run needs it.

## Part 3: search over the whole pipeline

- `langres.optimize` keeps its blocking behaviour. A new target tunes blocker settings,
  field weights, comparison algorithm, cutoff and clusterer.
- Search strategy: random then local steps (as measured above). No new dependency;
  Optuna stays a dev tool.
- Goal function: the existing `Objective`, with quality (cluster-pairwise F1 by default,
  because pair F1 hides merged giants), seconds and dollars.
- **Honest scores.** Records are split by true entity into train, validation and test.
  The search sees train; validation picks the winner; test is scored once and the report
  says how many trials ran. The API returns no test score during the search.
- Model calls come later: they need a stored answer per pair and question first, so that
  a search never pays twice for the same question.

## Part 4: distance as a field

`FeatureSpec.kind` already reserves other kinds. Add `"geo"`: two coordinate fields to a
similarity `exp(-metres / scale)`, missing if either side has no position. First used on
GeoER (separate branch), then tuned by Part 3.

## Order and size

1. Part 1, one PR. Safe on its own.
2. Part 4, one PR, after the GeoER loader.
3. Parts 2 and 3, one PR, tested on GeoER with the published test split untouched.

## Not doing

- Replacing the `Pairs` carrier with columns everywhere. It would touch every blocker,
  matcher and op, and save nothing on paid matchers, where calls dominate.
- Rust, GPU or a new dataframe dependency.
- Changing the default cutoff here. It merges nearly everything on `febrl_dedup`
  (cluster-pairwise F1 0.3), but it was kept on earlier evidence from other datasets and
  needs its own decision.

## Checks

- Speed script `examples/research/pipeline_speed.py`: seconds and memory per stage for
  the free, embedding and (stubbed) model pipelines.
- A CI test that the bulk path is actually taken, by counting `PairRow`s built, not by
  timing.
- Equality tests above; import budget and import tangle unchanged.
