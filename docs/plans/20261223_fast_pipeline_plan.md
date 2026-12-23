# Plan: a fast free pipeline, then a search over all of it

Status: reviewed once by Codex and revised, 2026-12-23. Parts 1 and 2 are built; parts 3 and 4 are not.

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

One private numpy kernel, `core/_bulk_pairs.py`, for the exact shipped combination. No
new public Protocol until a second implementation needs one.

`resolve` and `dedupe` get one internal seam, "the pairs above the cutoff". Its default is
today's path. It uses the kernel only when **all** of these hold, else nothing changes:

- classic model (no `_ops`), no calibrator, no `log`;
- exact classes `AllPairsBlocker`, `StringComparator`, `WeightedAverageMatcher`
  (a subclass may override anything);
- unique ids, and every compared value is a `str` or empty (`resolve` accepts duplicate
  ids and odd values today, and those cases must keep their behaviour and errors).

`predict`, `candidates`, `execute`, `fit` and `log=` keep returning every pair with full
provenance, and stay slow.

The kernel still runs the real schema factory once per record, checks the spend monitor
before scoring, and works through blocks of about 1 million pairs: compare, score, keep
survivors, drop the rest. `score_type` is reported even when no pair survives.

**Same results, exactly.** Python 3.12+ `sum` corrects rounding and numpy does not. So
the kernel only preselects, with a margin of 1e-6 below the cutoff, and every survivor is
rescored by today's comparator and matcher, which make the decision. Pivot clustering
orders records by score, so it also gets today's exact scores.

Tests compare both paths over random schemas (declared and inferred), weights including
zero, missing values, cutoffs taken from actual scores and both clusterers; plus one test
per condition above showing that the slow path is taken.

**Limits kept.** All pairs is still quadratic: about 14 s at 5,000 records. If the cutoff
lets nearly every pair through, the run is as slow as today. The next gain is fewer
pairs.

## Part 2: distance as a field

Built. `FeatureSpec(kind="geo")` holds the names of both coordinate fields and a scale, and
`extra_features=` on `FuzzyString` and `from_schema` takes it. Similarity is
`exp(-metres / scale)`; missing if either side has no position. Text-only models are saved
exactly as before, and the bulk path covers distance with the same guarantee as text.

**Why `exp`.** Compared on GeoER, choosing on train and scoring on valid, never on test.
Mean F1 over the eight sets, each with its own weight, scale and cutoff:

| Formula | F1 |
|---|---:|
| `exp(-d / s)` | 90.4 |
| `1 / (1 + d / s)` | 90.5 |
| Gaussian | 90.5 |
| linear | 89.5 |
| name points minus metres | 89.6 |
| name alone | 68.2 |

There is no clear winner, so `exp` stayed as planned. With fixed equal weights, a scale of
50 m gave 90.1, 100 m 89.9 and 500 m 89.6, so the default is 100 m.

**On the test pairs** the shipped comparator and matcher averaged 89.6 F1, against 90.4 for
the earlier rule "name points minus metres" and 92.6 for boosted trees
(`examples/research/results/geoer/report.md`). The gain over the name alone (70.0) is what
this part is for; the rest is for part 3.

## Part 3: learned matchers

- **Boosted trees as a matcher.** scikit-learn's `HistGradientBoostingClassifier`, in the
  existing `[trained]` extra, next to the random forest. No new dependency. On GeoER it
  averaged 92.6 F1, against 90.4 for name similarity with distance
  (`examples/research/results/geoer/report.md`).
- **Then test ranking with LightGBM.** Linking a new record means picking the best of
  several known entities, which is a ranking problem, and scikit-learn's trees have no
  ranking objective. Compare a LightGBM ranker with the boosted trees on our linking
  data, with the test part untouched until the end. Add LightGBM as an optional extra
  only if it clearly wins. Whether ranking helps us is not known yet.

## Part 4: search over the whole free pipeline

- **Split first.** Today `langres.optimize` scores the full dataset, and its `split=` is
  only a label. The new target splits by true entity before anything is compared:
  a training part and a test part. The search sees only the training part, and scores
  each trial on several folds inside it, so one lucky fold does not win.
- **Fixed number of trials,** stated before the run and printed in the report.
- **One winner rule:** best cluster-pairwise F1 (pair F1 hides merged giants), subject to
  limits on seconds and dollars. GeoER has labels for pairs only, and they contradict each
  other once joined into clusters, so there the rule is pair F1 on the published split,
  with folds inside its train and valid parts. The existing `Objective` keeps whichever of two
  incomparable results came first, so several goals at once would depend on trial order.
- **What is tuned:** field weights, comparison algorithm, cutoff, clusterer, and blocker
  settings. Random steps, then local steps. No new dependency.
- **What is reused in memory:** the similarity columns, keyed by the input data, split,
  candidate pairs and algorithm. Weights and cutoff are always read fresh.
- **Afterwards:** the winner is rebuilt as an ordinary model, checked through the public
  API, timed end to end from a cold start, and handed to the existing `Experiment`
  runner. That runner already has stored stages, resume, repeats and reports, and does
  the single test run.
- **Model answers** come later and reuse the existing cache identity in
  `experiments/identity.py` (record content, model revision, prompt, settings), never
  just "pair and question".

## Order

1. Part 1, one PR.
2. Part 2, one PR, after the GeoER loader.
3. Part 3, one PR for the boosted trees, then the ranking test.
4. Part 4, one or two PRs, tested on GeoER with the published test pairs untouched, and on
   a dataset with true entities for the cluster score.

## Possible later: Falcata

[Falcata](https://github.com/MechaFauna-ai/Falcata) (MIT, NVIDIA GPUs) trains
gradient-boosted trees and began as a fork of LightGBM. According to its README, the two
can read each other's ordinary models. Timed on 2026-12-23 with version 1.4.0 on an
RTX 3070 with 16 CPU threads: 200 trees on 12 GeoER features, median of three runs, one
run for the 2 million pairs (GeoER pairs resampled with a little noise).

| Training pairs | scikit-learn, CPU | LightGBM, CPU | Falcata, GPU |
|---:|---:|---:|---:|
| 13,984 | 0.17 s | 0.10 s | 0.10 to 0.15 s |
| 2,000,000 | 5.92 s | 4.70 s | 0.57 to 0.88 s |

Average precision was about the same for all three. It is worth another look if we train
on millions of pairs, for example labelled by a decision model, and training time holds
the search back. Until then it adds a GPU dependency for no gain.

## Not doing

- Replacing the `Pairs` carrier with columns everywhere. It would touch every blocker,
  matcher and op, and save little where model calls dominate.
- Rust, GPU or a new dataframe dependency.
- Changing the default cutoff here. It merges nearly everything on `febrl_dedup`
  (cluster-pairwise F1 0.3), but it was kept on earlier evidence from other datasets and
  needs its own decision.

## Checks

- Speed script `examples/research/pipeline_speed.py`: seconds and memory per stage for
  the free, embedding and (stubbed) model pipelines.
- A CI test that the bulk path is actually taken, by counting `PairRow`s built, not by
  timing.
- Import budget and import tangle unchanged.
