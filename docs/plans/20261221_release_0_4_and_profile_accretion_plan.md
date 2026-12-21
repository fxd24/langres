<!-- /autoplan restore point: "/Users/davidgraf/work/langres/.claude/worktrees/plan-0.4/.gstack/tmp/autoplan/plan-0.4-release-and-accretion-autoplan-restore-20261221-233512.md" -->
## Implementation plan
# Release 0.4 and the profile-accretion reproduction

> **Status:** DRAFT, awaiting `/autoplan` and David's approval.
> **Date:** 2026-12-21
> **Base:** `main@bb4d6da`
> **Direction agreed with David (2026-12-21):** narrow langres to incremental
> identity: link new records to known entities, with a measured false-merge rate
> and undo. This plan covers the first two steps only.

## Goal

1. A person who runs `pip install langres` can follow the README and dedupe
   their own CSV.
2. langres reproduces a published result on incremental linking, giving the
   later `assign` work a benchmark that exists before the feature does.

The two workstreams share no source files except `CHANGELOG.md` and can run in
parallel.

## Evidence (measured 2026-12-21 unless noted)

| Fact | How it was checked |
|---|---|
| The README's first example fails on PyPI's 0.3.0: `No module named 'langres.architectures'` | Clean venv, `pip install langres`, ran the snippet |
| `main` is 325 commits past `v0.3.0` | `git log v0.3.0..main` |
| The docs gate builds its wheel from the checkout, so it cannot see this | `tools/doc_snippets.py` |
| `publish.yml` builds and uploads with no check of the built package | Read the workflow |
| `FuzzyString().dedupe` takes 27.5 s / 3.5 GB peak at 1,000 records and 143.6 s / 8.1 GB at 2,000 | `febrl_dedup` prefix, one process, peak RSS is cumulative |
| It blocks with `AllPairsBlocker`; time is spread over per-pair pydantic objects, with no single hot spot | cProfile at 400 records |
| A shared-token index (skip tokens in >20 records) keeps 56,445 of 12,497,500 pairs with recall 0.9998, in under 0.1 s | Prototype on all 5,000 `febrl_dedup` records. **One easy synthetic dataset** |
| `assign` never adds new records to the searchable set: two identical unseen records become two entities | Ran it; also stated in its docstring |
| The paper's 16-member false-match rate reproduces from its raw outputs for all six open models | Recomputed with P(YES) > 0.5 |

## Workstream A: release 0.4

### A1. A core-only blocker that scales
Add `TokenBlocker` in `src/langres/core/blockers/`: pairs records that share a
normalized token, ignoring tokens found in more than `max_token_records`
records. Core dependencies only, registered and serializable like `KeyBlocker`.

- Measure recall and candidate count on every bundled benchmark, not only FEBRL.
  Product titles are the expected weak case.
- A new architecture, `TokenFuzzyString`, uses it. `FuzzyString` is unchanged.
  **Decision D1.**
- Records dropped because all their tokens are too common must be counted and
  reported, never silently unmatched.

**Exit:** 5,000 `febrl_dedup` records dedupe in under 60 s and under 2 GB on
David's Mac, and the cluster-quality test in C1 passes. Recall per benchmark is
published, including bad results.

### A2. `langres dedupe`
```
langres dedupe customers.csv --out clustered.csv
```
- Writes the input rows plus a `cluster_id`. Unmatched rows get their own id, so
  no row disappears (the Python API drops singletons).
- Options: `--threshold`, `--id-column`, `--columns`, `--log`.
- Always offline and $0. The CLI's "never makes a paid call" rule stays.
- Refuses to overwrite an existing `--out` without `--force`.
- Missing or duplicate ids are an error naming the rows; with no id column, row
  numbers are used and the output says so.
- Prints what ran: architecture, threshold, record, pair and cluster counts, and
  always **"accuracy: not measured"** (the command takes no labels in 0.4).
- Cells are written back unchanged, because this is the user's own data. The
  formula-escaping in `export-csv` is for a review surface. Document the difference.

**Exit:** runs from a clean core-only wheel in CI on a committed sample CSV.

### A3. One way in
Docs only; nothing is removed or renamed in 0.4.
- README opens with `langres dedupe`, then the same thing in Python with
  `TokenFuzzyString`, then the LLM architecture.
- Research recipes, `ERModel` and `langres.core` move under "Advanced".
- Correct `docs/ROADMAP.md`: the flagship loop is **partial**, not "shipped", and
  the vision section states the narrowed direction.
- Align the package status: the classifier says Pre-Alpha, the README says beta.
- Update `docs/USE_CASES.md` and `source-map.md` for the above.

### A4. A gate that sees the published package
- `publish.yml`: run `tools/doc_snippets.py` against the **built artifact**
  before upload. Upload is blocked if it fails.
- After upload, install that version from PyPI and run the tagged README.
- Weekly: run `main`'s README against the latest PyPI release. A failure means
  "a release is due", so it opens an issue and does not block PRs.
- Prove each one can fail, as `tests/test_doc_snippets.py` already does.

### A5. Release
- Turn 1,031 lines of Unreleased changelog into a 0.4.0 entry with a short
  "Upgrading from 0.3" section. `langres.link`/`langres.dedupe` are gone and
  need a before/after example.
- Run the full suite (`test-full`) on the release commit.
- **Stop and ask David** before creating the GitHub release. That publishes to
  PyPI, and a version number can never be reused.

## Workstream B: reproduce profile accretion

Source: Han et al., *Growing Clusters Lower the Bar* (arXiv 2611.22485), repo
`xuemian168/profile-accretion@55c4fcd` (code MIT; outputs CC BY 4.0; record text
from FOPPA and TED under their own terms).

### B1. Replay at $0
Follow the `peeters.py` pattern: a data module plus an offline harness.
- Download the archive at the pinned commit with a checksum. **Do not vendor
  it**: some record strings contain people's names.
- Rebuild the prompts from our own code and require exact equality with prompts
  rendered by theirs.
- Recompute false-match rate and recall at 1, 2, 4, 8 and 16 members for six
  models, plus online-linking precision, recall and F1 for the `anchor`,
  `pairmax` and `profile` views, through `langres.metrics`.
- Replay the online linking: drive a langres linker from their archived scores
  and require the same cluster assignment for every record. This is the part
  that tests our linking logic and not just our arithmetic.

**Exit:** every published value in scope matches at its printed precision, or
the mismatch is explained. The report is generated from the results file.

### B2. The benchmark
Expose the 80 online-linking blocks as a streaming benchmark: records in order,
one decision at a time, scored on false merges, missed links and BCubed. Later
`assign` work must beat a recorded baseline on it.
- $0 baselines: `FuzzyString`-style scoring and "always new".
- The entity view (`anchor`, `pairmax`, `profile`) is a parameter, so a merged
  golden record can be added later without changing the harness.

### B3. Price the next step, do not run it
Estimate the cost of comparing a merged golden record with the paper's three
views, from a pilot of at most 20 prompts. **Ask David before any paid call.**

## Decisions for David

**D1. How the free path should handle larger inputs**

| Option | Benefit | Risk | Undo cost |
|---|---|---|---|
| (a) `FuzzyString` switches to `TokenBlocker` above a record count, and says so in the result | Works out of the box; small inputs are unchanged | Behaviour changes at a boundary; contradicts the class's documented rule | Low |
| (b) `TokenBlocker` always | One behaviour | Existing results shift; pairs sharing no token are lost ("Jon" / "John") | Medium |
| (c) Only when asked for | No surprises | The default still fails on real CSVs | None |
| (d) New `TokenFuzzyString`, used by the command and the README **(recommended)** | Own measured defaults; follows the rule that a new topology is a new class | Two free classes to explain; `FuzzyString` keeps its weak default | Low |

**D2. Where the online linker for B1 lives:** in the reproduction harness until
`assign` is reworked (recommended), or straight into `langres.curation`. The
first avoids fixing an API before the benchmark has shown what it needs.

**D3. Publish a release candidate first?** With `0.4.0rc1`, the PyPI check in A4
runs on a real upload before the final version number is spent, and plain
`pip install langres` keeps giving 0.3.0 meanwhile. It adds one publish step to
A5. Without it, A5 is unchanged.

## Not in this plan
Making `assign` accumulate, merge records, undo, target-precision thresholds,
changing the default clusterer, and any paid or GPU run. No API removals.

## Risks
- **Token blocking may do badly on products.** A1 measures that before D1 ships.
- **0.4 carries five months of breaking changes.** Adoption is close to zero (27
  downloads last month), so this is the cheapest time to ship them.
- **The paper's data covers one domain,** French suppliers with short records.
  It is a benchmark for linking logic, not proof of general quality.

## Order and ownership
| PR | Contents | Depends on |
|---|---|---|
| 1 | A1 with C1, C2, C3 and C7: measurements first, then blocker and architecture | none |
| 2 | A4 release gates with C6 | none |
| 3 | B1 and B2 | none |
| 4 | A2 CLI with C4 and C9 | 1 |
| 5 | A3 docs with C5 | 2, 4 |
| 6 | A5 release | 1, 2, 4, 5 |

PRs 1 to 3 run in parallel, each in its own worktree. Review is capped at two
rounds per PR.

<!-- autoplan-accepted:ceo -->
- **C1. Judge the default by the clusters a user receives.** Replaces the old "within 0.01 of all-pairs" test, because all-pairs at today's defaults is itself broken. A1 reports BCubed precision, recall and F1, the largest cluster and the merge-nothing score for every bundled benchmark where the run is feasible, and names any it skipped. Exit, using the held-out setting from C2: on `febrl_dedup` F1 at least 0.95 and BCubed recall at least 0.90; on `fodors_zagat` F1 at least 0.02 above merge-nothing; on `abt_buy` F1 no more than 0.03 below merge-nothing; largest cluster at most 20 on all three. A tool that never merges fails this. The shipped setting, run through the finished `TokenFuzzyString`, must also meet every bar here and A1's time and memory limits; those scores are labelled in-sample. If no setting passes, stop and ask David; do not relax the bar.
- **C2. The new path's threshold, clusterer and token cap (C7) are chosen together by measurement,** at cluster level on the actual blocker. For each benchmark, choose the setting with the best mean F1 gain over merge-nothing on the *other* benchmarks, and report the held-out score. The shipped setting applies the same rule to all benchmarks; its scores are reported separately and labelled as in-sample. The candidates are fixed and committed before the first scored run: thresholds 0.55 to 0.95 in steps of 0.05, closure and correlation clusterers, token caps 20, 50 and 100. This runs on a prototype before the blocker is built properly. `DEFAULT_THRESHOLDS["heuristic"]` in `core/score_type.py` is not changed by this plan.
- **C3. Scalable blocking is a new architecture, `TokenFuzzyString`, not a hidden switch** (provisional: David decides D1). `FuzzyString`'s docstring says sub-quadratic blocking is "a *different* architecture ... not a flag on this one". `langres dedupe` and the README use the new class. `FuzzyString` keeps working unchanged, and its docstring gains the measured over-merging warning and a pointer to the new class.
- **C4. The command shows signs of over-merging.** It prints the largest cluster size and the share of records merged. It warns, and suggests a higher `--threshold`, when the largest cluster has more than 20 records, or holds more than half of a file with at least 10 records. Test: a fixture that collapses triggers the warning; the sample CSV does not.
- **C5. The release gate must run the README's first command.** `tools/doc_snippets.py` executes only Python blocks, so a README opening with a shell command would pass unread. The gate runs the `langres dedupe` example from the installed package on the committed sample CSV and checks the output file. Test: breaking the command turns the gate red. Lands with the README change in PR 5.
- **C6. The gate covers both publish triggers and the exact files uploaded.** `publish.yml` runs on a release and on manual dispatch. Build once; install the wheel, and separately the sdist, into clean environments; run the docs check through the existing `--interpreter` option; upload those same files.
- **C7. The token cap `max_token_records` is set by C2's measurement.** At 20, recall was 0.80 to 0.90 on the four product datasets measured; at 50 it was 0.89 to 0.97. Records with no usable token are counted and reported.
- **C8. Nothing from the paper's record text is committed,** including in reports, fixtures and test failure output. Tests use invented records.
- **C9. CSV columns cannot corrupt the result.** An input that already has `cluster_id` is an error that names the column. Without `--id-column`, a column named `id` is used as the id and the output says so; with neither, row numbers are used. With another id column chosen, an existing `id` column stays in the output and is not compared. The id column is excluded from both blocking and scoring. Tests cover each case.
- **C10. B2 has an exit test.** All 80 blocks load in the archived order; both $0 baselines are written to a committed results file without record text. The scoring baseline is fixed in advance: `WeightedAverageMatcher` at the threshold C2 ships, run once per entity view, linking to the highest-scoring entity at or above it, ties to the earliest entity, otherwise a new entity; the scorer is tested on invented records with known false merges and missed links.
<!-- /autoplan-accepted:ceo -->
## Review record

<!-- autoplan-baseline-edits:ceo {"sourceSha256":"ca87197608527e65dbcafc9dda6c0522160bb98708f9feb8430692c5f322523d","replacements":[{"oldText":"- `FuzzyString` keeps `AllPairsBlocker` as its default below a record count, or\n  takes `blocker=`. **Decision D1.**\n","newText":"- A new architecture, `TokenFuzzyString`, uses it. `FuzzyString` is unchanged.\n  **Decision D1.**\n"},{"oldText":"David's Mac, with BCubed F1 within 0.01 of all-pairs on a subset where all-pairs\nis feasible. Recall per benchmark is published, including bad results.","newText":"David's Mac, and the cluster-quality test in C1 passes. Recall per benchmark is\npublished, including bad results."},{"oldText":"  **\"accuracy: not measured\"** unless labels were supplied.","newText":"  always **\"accuracy: not measured\"** (the command takes no labels in 0.4)."},{"oldText":"  `FuzzyString`, then the LLM architecture.","newText":"  `TokenFuzzyString`, then the LLM architecture."},{"oldText":"**D1. How `FuzzyString` should handle larger inputs**","newText":"**D1. How the free path should handle larger inputs**"},{"oldText":"| (a) Switch to `TokenBlocker` above a record count, and say so in the result **(recommended)** | Works out of the box; small inputs are unchanged | Behaviour changes at a boundary | Low |","newText":"| (a) `FuzzyString` switches to `TokenBlocker` above a record count, and says so in the result | Works out of the box; small inputs are unchanged | Behaviour changes at a boundary; contradicts the class's documented rule | Low |"},{"oldText":"| (c) Only when asked for | No surprises | The default still fails on real CSVs | None |","newText":"| (c) Only when asked for | No surprises | The default still fails on real CSVs | None |\n| (d) New `TokenFuzzyString`, used by the command and the README **(recommended)** | Own measured defaults; follows the rule that a new topology is a new class | Two free classes to explain; `FuzzyString` keeps its weak default | Low |"},{"oldText":"first avoids fixing an API before the benchmark has shown what it needs.\n","newText":"first avoids fixing an API before the benchmark has shown what it needs.\n\n**D3. Publish a release candidate first?** With `0.4.0rc1`, the PyPI check in A4\nruns on a real upload before the final version number is spent, and plain\n`pip install langres` keeps giving 0.3.0 meanwhile. It adds one publish step to\nA5. Without it, A5 is unchanged.\n"},{"oldText":"| 1 | A1 blocker and measurements | none |\n| 2 | A4 release gates | none |","newText":"| 1 | A1 with C1, C2, C3 and C7: measurements first, then blocker and architecture | none |\n| 2 | A4 release gates with C6 | none |"},{"oldText":"| 4 | A2 CLI | 1 |\n| 5 | A3 docs | 4 |","newText":"| 4 | A2 CLI with C4 and C9 | 1 |\n| 5 | A3 docs with C5 | 2, 4 |"}]} -->
<!-- autoplan-accepted:ceo -->
- **C1. Judge the default by the clusters a user receives.** Replaces the old "within 0.01 of all-pairs" test, because all-pairs at today's defaults is itself broken. A1 reports BCubed precision, recall and F1, the largest cluster and the merge-nothing score for every bundled benchmark where the run is feasible, and names any it skipped. Exit, using the held-out setting from C2: on `febrl_dedup` F1 at least 0.95 and BCubed recall at least 0.90; on `fodors_zagat` F1 at least 0.02 above merge-nothing; on `abt_buy` F1 no more than 0.03 below merge-nothing; largest cluster at most 20 on all three. A tool that never merges fails this. The shipped setting, run through the finished `TokenFuzzyString`, must also meet every bar here and A1's time and memory limits; those scores are labelled in-sample. If no setting passes, stop and ask David; do not relax the bar.
- **C2. The new path's threshold, clusterer and token cap (C7) are chosen together by measurement,** at cluster level on the actual blocker. For each benchmark, choose the setting with the best mean F1 gain over merge-nothing on the *other* benchmarks, and report the held-out score. The shipped setting applies the same rule to all benchmarks; its scores are reported separately and labelled as in-sample. The candidates are fixed and committed before the first scored run: thresholds 0.55 to 0.95 in steps of 0.05, closure and correlation clusterers, token caps 20, 50 and 100. This runs on a prototype before the blocker is built properly. `DEFAULT_THRESHOLDS["heuristic"]` in `core/score_type.py` is not changed by this plan.
- **C3. Scalable blocking is a new architecture, `TokenFuzzyString`, not a hidden switch** (provisional: David decides D1). `FuzzyString`'s docstring says sub-quadratic blocking is "a *different* architecture ... not a flag on this one". `langres dedupe` and the README use the new class. `FuzzyString` keeps working unchanged, and its docstring gains the measured over-merging warning and a pointer to the new class.
- **C4. The command shows signs of over-merging.** It prints the largest cluster size and the share of records merged. It warns, and suggests a higher `--threshold`, when the largest cluster has more than 20 records, or holds more than half of a file with at least 10 records. Test: a fixture that collapses triggers the warning; the sample CSV does not.
- **C5. The release gate must run the README's first command.** `tools/doc_snippets.py` executes only Python blocks, so a README opening with a shell command would pass unread. The gate runs the `langres dedupe` example from the installed package on the committed sample CSV and checks the output file. Test: breaking the command turns the gate red. Lands with the README change in PR 5.
- **C6. The gate covers both publish triggers and the exact files uploaded.** `publish.yml` runs on a release and on manual dispatch. Build once; install the wheel, and separately the sdist, into clean environments; run the docs check through the existing `--interpreter` option; upload those same files.
- **C7. The token cap `max_token_records` is set by C2's measurement.** At 20, recall was 0.80 to 0.90 on the four product datasets measured; at 50 it was 0.89 to 0.97. Records with no usable token are counted and reported.
- **C8. Nothing from the paper's record text is committed,** including in reports, fixtures and test failure output. Tests use invented records.
- **C9. CSV columns cannot corrupt the result.** An input that already has `cluster_id` is an error that names the column. Without `--id-column`, a column named `id` is used as the id and the output says so; with neither, row numbers are used. With another id column chosen, an existing `id` column stays in the output and is not compared. The id column is excluded from both blocking and scoring. Tests cover each case.
- **C10. B2 has an exit test.** All 80 blocks load in the archived order; both $0 baselines are written to a committed results file without record text. The scoring baseline is fixed in advance: `WeightedAverageMatcher` at the threshold C2 ships, run once per entity view, linking to the highest-scoring entity at or above it, ties to the earliest entity, otherwise a new entity; the scorer is tested on invented records with known false merges and missed links.
<!-- /autoplan-accepted:ceo -->

### Phase 1: strategy review

**Thesis.** Someone who installs langres today cannot run its README, and if they could, the free default would merge most of their file into one entity. The core of the fix is one usable path: a command that takes a CSV, proposes only pairs that share an uncommon word, scores them, and groups them at a threshold chosen on real clusters. It adds one blocker, one architecture and one command; it lets the README drop three layers of vocabulary from its opening. Reproducing the paper gives the next step, incremental linking, a test before it has code.

**Measured during this review (2026-12-21, `main@bb4d6da`, $0).** BCubed F1 of `FuzzyString` with a prototype token blocker (cap 50) or all pairs, closure clusterer:

| Data | Blocking | 0.5 (shipped) | 0.6 | 0.7 | 0.8 | 0.9 | Merge nothing | Largest cluster at 0.5 |
|---|---|---|---|---|---|---|---|---|
| febrl_dedup, 5,000 | token | 0.587 | 0.996 | 0.998 | 0.976 | 0.879 | 0.571 | 2,416 |
| febrl_dedup, first 350 | all pairs | 0.766 | 0.999 | 0.997 | 0.997 | 0.988 | 0.969 | 64 |
| fodors_zagat, 864 | token | 0.057 | 0.303 | 0.792 | 0.974 | 0.946 | 0.931 | 837 |
| fodors_zagat, 350 sampled | all pairs | 0.009 | 0.184 | 0.784 | 0.942 | 0.857 | 0.810 | 350 |
| abt_buy, 1,200 sampled | token | 0.293 | 0.513 | 0.607 | 0.639 | 0.658 | 0.676 | 975 |
| abt_buy, 350 sampled | all pairs | 0.399 | 0.603 | 0.665 | 0.670 | 0.668 | 0.672 | 248 |

`febrl_dedup` first 1,000, all pairs, 0.5: F1 0.437, largest cluster 682, 27.0 s, 3.51 GB. Token blocking (cap 20) on all 5,000: 2.9 s, 0.48 GB, F1 0.843. The samples put gold clusters first, so they hold more duplicates than the full data. The best threshold per row is read off the same data, so these numbers locate the problem and do not choose the default. No threshold beats merging nothing on `abt_buy`.

Token recall at cap 20 / 50 / 100: abt_buy .853/.971/.995; amazon_google .817/.949/.990; walmart_amazon .903/.955/.979; wdc_computers .798/.895/.952; dblp_acm .982/1.0/1.0; febrl_person, fodors_zagat, tiny_fixture 1.0 at all. `dblp_scholar` was not run.

**Why this does not contradict PR #253.** That study kept `heuristic` at 0.5 using pair F1 of the `rapidfuzz` matcher on vector-blocked candidates. It did not score clusters from `FuzzyString` (`weighted_average`, all pairs, closure). C2 leaves its constant alone.

**0A premises**

| Premise | Receipt | Verdict |
|---|---|---|
| README fails on PyPI 0.3.0 | clean venv run, 2026-12-21 | holds |
| Speed is what stops `FuzzyString` on real CSVs | table above | **incomplete**: quality fails first |
| All-pairs is a fair quality reference | table above | **wrong**, replaced by C1 |
| Existing docs gate can check the new README | `tools/doc_snippets.py:68` | **wrong** for shell blocks, C5 |
| D1(a) fits the design | `src/langres/architectures/fuzzy_string.py:49-53` | **conflicts**, C3 |
| `publish.yml` has no package check | `.github/workflows/publish.yml` | holds; also has manual trigger |
| `assign` never accumulates | `src/langres/curation/anchor_store.py` | holds |
| Outside users want this | 27 downloads last month | **unverified** |

**0B reuse.** `KeyBlocker` (blocker shape, config), `FuzzyString` (architecture shape), `CorrelationClusterer`, `doc_snippets.py --interpreter`, `peeters.py`. No rebuild.

**0C direction.** Now: a broad toolkit that no outsider can start. This plan: one working command, honest numbers, an external benchmark. Twelve months: link new records with a measured false-merge rate and undo. The plan leaves the third part untouched by design.

**0D alternatives.** (A) this plan as amended, chosen. (B) release `main` today: fixes the import error in a day, ships the giant-cluster default to anyone who tries it. (C) drop the free path and lead with the paid model: no first run without a key. A is the smallest option that gives a usable first run.

**0E/0G mode.** Selective expansion. Proposals: X1 record text label "accuracy" estimate from a small hand-labelled sample inside `langres dedupe` (skipped, outside step 1); X2 publish 0.4 release candidate first (surfaced as d2). No TODO written.

**0I order.** Hour 1: blocker and benchmark table. Hours 2 to 3: threshold choice may not find one value good for people and products; then ship the safer (higher) one and say so. Hours 4 to 5: CSV types, blank ids. Hour 6: the gate proving it can fail.
