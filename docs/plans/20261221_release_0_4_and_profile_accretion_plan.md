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

**D4. One release or two?**

| Option | Benefit | Risk | Undo cost |
|---|---|---|---|
| (a) Two releases **(recommended)**: 0.4.0 makes today's README work on PyPI, with the A4 gate, upgrade notes and honest limits; 0.5.0 adds `TokenFuzzyString` and `langres dedupe` | The confirmed failure is fixed without waiting for a tuning study that may fail | `FuzzyString`'s weak default ships once more, with a warning; two releases to run | Low |
| (b) One release, as first agreed | One announcement, and the front page is right the first time | The broken README stays up until the study passes; if it fails, C11's fallback applies | Low |

**D5. Who is the first real user?** Neither workstream shows that anyone wants
this. Recommended: name one recurring file (for example, a monthly supplier
list) and, before the `assign` rework, compare incorrect links, missed links and
manual fixes against a plain normalized-key match. It needs a file from David.
Without one, the work is steered by benchmarks alone.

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
| 5 | A3 docs with C5; merges directly before the release (C13) | 2, 4 |
| 6 | A5 release | 1, 2, 4, 5 |

PRs 1 to 3 run in parallel, each in its own worktree. Review is capped at two
rounds per PR.

<!-- autoplan-accepted:ceo -->
- **C1. Judge the default by the clusters a user receives.** Replaces the old "within 0.01 of all-pairs" test, because all-pairs at today's defaults is itself broken. A1 reports BCubed precision, recall and F1, the largest cluster and the merge-nothing score for every bundled benchmark where the run is feasible, and names any it skipped. Exit, using the held-out setting from C2: on `febrl_dedup` BCubed F1 at least 0.95, BCubed recall at least 0.90 and pairwise precision at least 0.95; on `fodors_zagat` F1 at least 0.02 above merge-nothing and pairwise precision at least 0.90; largest cluster at most 20 on both. A tool that never merges fails this, and so does one where many merges are wrong. `abt_buy` and the other product sets are reported, not gated: the supported scope is people, places and organisations with several fields, and the README and the command's help say product titles are not supported, with the measured score beside it. The shipped setting, run through the finished `TokenFuzzyString`, must also meet every bar here and A1's time and memory limits; those scores are labelled in-sample. If no setting passes, stop and ask David; do not relax the bar.
- **C2. The new path's threshold, clusterer and token cap (C7) are chosen together by measurement,** at cluster level on the actual blocker. The selection set is fixed: `febrl_dedup`, `febrl_person`, `fodors_zagat`, `dblp_acm`. `tiny_fixture` is never used, and product sets are only reported. For each benchmark, take the settings whose pairwise precision is at least 0.90 on every *other* selection benchmark, pick the one with the best mean F1 gain over merge-nothing there, and report the held-out score. When a FEBRL set is held out, hold out both, because they come from the same generator. The shipped setting applies the same rule to all benchmarks; its scores are reported separately and labelled as in-sample. The candidates are fixed and committed before the first scored run: thresholds 0.55 to 0.95 in steps of 0.05, closure and correlation clusterers, token caps 20, 50 and 100. This runs on a prototype before the blocker is built properly. `DEFAULT_THRESHOLDS["heuristic"]` in `core/score_type.py` is not changed by this plan.
- **C3. Scalable blocking is a new architecture, `TokenFuzzyString`, not a hidden switch** (provisional: David decides D1). `FuzzyString`'s docstring says sub-quadratic blocking is "a *different* architecture ... not a flag on this one". `langres dedupe` and the README use the new class. `FuzzyString` keeps working unchanged, and its docstring gains the measured over-merging warning and a pointer to the new class.
- **C4. The command shows signs of over-merging.** It prints the largest cluster size and the share of records merged. It warns, and suggests a higher `--threshold`, when the largest cluster has more than 20 records, or holds more than half of a file with at least 10 records. Test: a fixture that collapses triggers the warning; the sample CSV does not.
- **C5. The release gate must run the README's first command.** `tools/doc_snippets.py` executes only Python blocks, so a README opening with a shell command would pass unread. The gate runs the `langres dedupe` example from the installed package on the committed sample CSV and checks the output file. Test: breaking the command turns the gate red. Lands with the README change in PR 5.
- **C6. The gate covers both publish triggers and the exact files uploaded.** `publish.yml` runs on a release and on manual dispatch. Build once; install the wheel, and separately the sdist, into clean environments; run the docs check through the `--interpreter` option; upload those same files. That option calls `Path.resolve()` (`tools/doc_snippets.py:832`), which follows a virtual environment's symlink to the base Python, so it must be changed to an absolute path that keeps the symlink. Test: a symlinked environment is the one that runs.
- **C7. The token cap `max_token_records` is set by C2's measurement.** At 20, recall was 0.80 to 0.90 on the four product datasets measured; at 50 it was 0.89 to 0.97. Records with no usable token are counted and reported.
- **C8. Nothing from the paper's record text is committed,** including in reports, fixtures and test failure output. Tests use invented records.
- **C9. CSV columns cannot corrupt the result.** An input that already has `cluster_id` is an error that names the column. Without `--id-column`, a column named `id` is used as the id and the output says so; with neither, row numbers are used. With another id column chosen, an existing `id` column stays in the output and is not compared. The id column is excluded from both blocking and scoring. Tests cover each case.
- **C10. B2 has an exit test.** All 80 blocks load in the archived order; both $0 baselines are written to a committed results file without record text. The scoring baseline is fixed in advance: `WeightedAverageMatcher` at a threshold of 0.7, chosen without looking at this data and independent of workstream A, run once per entity view, linking to the highest-scoring entity at or above it, ties to the earliest entity, otherwise a new entity. Today's `assign` is recorded as a further baseline on the same streams, so a later gain from accumulating records is not mixed up with a change in how entities are picked. Success for later work is defined now: fewer missed links at no more false merges, on held-out blocks. Arrivals that match a known entity and repeats of a newly found one are scored separately; the scorer is tested on invented records with known false merges and missed links.
- **C11. A failed quality study cannot block the README fix.** If C1 fails, 0.4.0 ships without A1, A2 and C5, keeps the current README opening, and carries C12. This holds whichever way David decides D4.
- **C12. The limits are stated where people read them.** Every "shipped" row for incremental linking in `docs/ROADMAP.md` (UC2, UC10, the flagship row and the M5 heading) becomes partial. `ERModel.assign`'s docstring says that new records are not searched by later calls. `README.md` ("Why langres?"), `docs/index.md`, `docs/GETTING_STARTED.md` and `docs/TUTORIAL_YOUR_OWN_CSV.md` tell the same story, including which free class to use. The command and its docs say `cluster_id` values are not stable between runs. The roadmap's vision section names the closest existing tools, checked against their current docs.
- **C13. `main`'s README never describes a command PyPI does not have.** The new opening merges directly before the release, not weeks earlier.
- **C14. Order inside workstream B:** benchmark loader and scorer, then assignment replay, then prompt equality, then the remaining tables. The last two may stop at "mismatch explained".
<!-- /autoplan-accepted:ceo -->
## Review record

<!-- autoplan-baseline-edits:ceo {"sourceSha256":"ca87197608527e65dbcafc9dda6c0522160bb98708f9feb8430692c5f322523d","replacements":[{"oldText":"- `FuzzyString` keeps `AllPairsBlocker` as its default below a record count, or\n  takes `blocker=`. **Decision D1.**\n","newText":"- A new architecture, `TokenFuzzyString`, uses it. `FuzzyString` is unchanged.\n  **Decision D1.**\n"},{"oldText":"David's Mac, with BCubed F1 within 0.01 of all-pairs on a subset where all-pairs\nis feasible. Recall per benchmark is published, including bad results.","newText":"David's Mac, and the cluster-quality test in C1 passes. Recall per benchmark is\npublished, including bad results."},{"oldText":"  **\"accuracy: not measured\"** unless labels were supplied.","newText":"  always **\"accuracy: not measured\"** (the command takes no labels in 0.4)."},{"oldText":"  `FuzzyString`, then the LLM architecture.","newText":"  `TokenFuzzyString`, then the LLM architecture."},{"oldText":"**D1. How `FuzzyString` should handle larger inputs**","newText":"**D1. How the free path should handle larger inputs**"},{"oldText":"| (a) Switch to `TokenBlocker` above a record count, and say so in the result **(recommended)** | Works out of the box; small inputs are unchanged | Behaviour changes at a boundary | Low |","newText":"| (a) `FuzzyString` switches to `TokenBlocker` above a record count, and says so in the result | Works out of the box; small inputs are unchanged | Behaviour changes at a boundary; contradicts the class's documented rule | Low |"},{"oldText":"| (c) Only when asked for | No surprises | The default still fails on real CSVs | None |","newText":"| (c) Only when asked for | No surprises | The default still fails on real CSVs | None |\n| (d) New `TokenFuzzyString`, used by the command and the README **(recommended)** | Own measured defaults; follows the rule that a new topology is a new class | Two free classes to explain; `FuzzyString` keeps its weak default | Low |"},{"oldText":"first avoids fixing an API before the benchmark has shown what it needs.\n","newText":"first avoids fixing an API before the benchmark has shown what it needs.\n\n**D3. Publish a release candidate first?** With `0.4.0rc1`, the PyPI check in A4\nruns on a real upload before the final version number is spent, and plain\n`pip install langres` keeps giving 0.3.0 meanwhile. It adds one publish step to\nA5. Without it, A5 is unchanged.\n\n**D4. One release or two?**\n\n| Option | Benefit | Risk | Undo cost |\n|---|---|---|---|\n| (a) Two releases **(recommended)**: 0.4.0 makes today's README work on PyPI, with the A4 gate, upgrade notes and honest limits; 0.5.0 adds `TokenFuzzyString` and `langres dedupe` | The confirmed failure is fixed without waiting for a tuning study that may fail | `FuzzyString`'s weak default ships once more, with a warning; two releases to run | Low |\n| (b) One release, as first agreed | One announcement, and the front page is right the first time | The broken README stays up until the study passes; if it fails, C11's fallback applies | Low |\n\n**D5. Who is the first real user?** Neither workstream shows that anyone wants\nthis. Recommended: name one recurring file (for example, a monthly supplier\nlist) and, before the `assign` rework, compare incorrect links, missed links and\nmanual fixes against a plain normalized-key match. It needs a file from David.\nWithout one, the work is steered by benchmarks alone.\n"},{"oldText":"| 1 | A1 blocker and measurements | none |\n| 2 | A4 release gates | none |","newText":"| 1 | A1 with C1, C2, C3 and C7: measurements first, then blocker and architecture | none |\n| 2 | A4 release gates with C6 | none |"},{"oldText":"| 4 | A2 CLI | 1 |\n| 5 | A3 docs | 4 |","newText":"| 4 | A2 CLI with C4 and C9 | 1 |\n| 5 | A3 docs with C5; merges directly before the release (C13) | 2, 4 |"}]} -->
<!-- autoplan-accepted:ceo -->
- **C1. Judge the default by the clusters a user receives.** Replaces the old "within 0.01 of all-pairs" test, because all-pairs at today's defaults is itself broken. A1 reports BCubed precision, recall and F1, the largest cluster and the merge-nothing score for every bundled benchmark where the run is feasible, and names any it skipped. Exit, using the held-out setting from C2: on `febrl_dedup` BCubed F1 at least 0.95, BCubed recall at least 0.90 and pairwise precision at least 0.95; on `fodors_zagat` F1 at least 0.02 above merge-nothing and pairwise precision at least 0.90; largest cluster at most 20 on both. A tool that never merges fails this, and so does one where many merges are wrong. `abt_buy` and the other product sets are reported, not gated: the supported scope is people, places and organisations with several fields, and the README and the command's help say product titles are not supported, with the measured score beside it. The shipped setting, run through the finished `TokenFuzzyString`, must also meet every bar here and A1's time and memory limits; those scores are labelled in-sample. If no setting passes, stop and ask David; do not relax the bar.
- **C2. The new path's threshold, clusterer and token cap (C7) are chosen together by measurement,** at cluster level on the actual blocker. The selection set is fixed: `febrl_dedup`, `febrl_person`, `fodors_zagat`, `dblp_acm`. `tiny_fixture` is never used, and product sets are only reported. For each benchmark, take the settings whose pairwise precision is at least 0.90 on every *other* selection benchmark, pick the one with the best mean F1 gain over merge-nothing there, and report the held-out score. When a FEBRL set is held out, hold out both, because they come from the same generator. The shipped setting applies the same rule to all benchmarks; its scores are reported separately and labelled as in-sample. The candidates are fixed and committed before the first scored run: thresholds 0.55 to 0.95 in steps of 0.05, closure and correlation clusterers, token caps 20, 50 and 100. This runs on a prototype before the blocker is built properly. `DEFAULT_THRESHOLDS["heuristic"]` in `core/score_type.py` is not changed by this plan.
- **C3. Scalable blocking is a new architecture, `TokenFuzzyString`, not a hidden switch** (provisional: David decides D1). `FuzzyString`'s docstring says sub-quadratic blocking is "a *different* architecture ... not a flag on this one". `langres dedupe` and the README use the new class. `FuzzyString` keeps working unchanged, and its docstring gains the measured over-merging warning and a pointer to the new class.
- **C4. The command shows signs of over-merging.** It prints the largest cluster size and the share of records merged. It warns, and suggests a higher `--threshold`, when the largest cluster has more than 20 records, or holds more than half of a file with at least 10 records. Test: a fixture that collapses triggers the warning; the sample CSV does not.
- **C5. The release gate must run the README's first command.** `tools/doc_snippets.py` executes only Python blocks, so a README opening with a shell command would pass unread. The gate runs the `langres dedupe` example from the installed package on the committed sample CSV and checks the output file. Test: breaking the command turns the gate red. Lands with the README change in PR 5.
- **C6. The gate covers both publish triggers and the exact files uploaded.** `publish.yml` runs on a release and on manual dispatch. Build once; install the wheel, and separately the sdist, into clean environments; run the docs check through the `--interpreter` option; upload those same files. That option calls `Path.resolve()` (`tools/doc_snippets.py:832`), which follows a virtual environment's symlink to the base Python, so it must be changed to an absolute path that keeps the symlink. Test: a symlinked environment is the one that runs.
- **C7. The token cap `max_token_records` is set by C2's measurement.** At 20, recall was 0.80 to 0.90 on the four product datasets measured; at 50 it was 0.89 to 0.97. Records with no usable token are counted and reported.
- **C8. Nothing from the paper's record text is committed,** including in reports, fixtures and test failure output. Tests use invented records.
- **C9. CSV columns cannot corrupt the result.** An input that already has `cluster_id` is an error that names the column. Without `--id-column`, a column named `id` is used as the id and the output says so; with neither, row numbers are used. With another id column chosen, an existing `id` column stays in the output and is not compared. The id column is excluded from both blocking and scoring. Tests cover each case.
- **C10. B2 has an exit test.** All 80 blocks load in the archived order; both $0 baselines are written to a committed results file without record text. The scoring baseline is fixed in advance: `WeightedAverageMatcher` at a threshold of 0.7, chosen without looking at this data and independent of workstream A, run once per entity view, linking to the highest-scoring entity at or above it, ties to the earliest entity, otherwise a new entity. Today's `assign` is recorded as a further baseline on the same streams, so a later gain from accumulating records is not mixed up with a change in how entities are picked. Success for later work is defined now: fewer missed links at no more false merges, on held-out blocks. Arrivals that match a known entity and repeats of a newly found one are scored separately; the scorer is tested on invented records with known false merges and missed links.
- **C11. A failed quality study cannot block the README fix.** If C1 fails, 0.4.0 ships without A1, A2 and C5, keeps the current README opening, and carries C12. This holds whichever way David decides D4.
- **C12. The limits are stated where people read them.** Every "shipped" row for incremental linking in `docs/ROADMAP.md` (UC2, UC10, the flagship row and the M5 heading) becomes partial. `ERModel.assign`'s docstring says that new records are not searched by later calls. `README.md` ("Why langres?"), `docs/index.md`, `docs/GETTING_STARTED.md` and `docs/TUTORIAL_YOUR_OWN_CSV.md` tell the same story, including which free class to use. The command and its docs say `cluster_id` values are not stable between runs. The roadmap's vision section names the closest existing tools, checked against their current docs.
- **C13. `main`'s README never describes a command PyPI does not have.** The new opening merges directly before the release, not weeks earlier.
- **C14. Order inside workstream B:** benchmark loader and scorer, then assignment replay, then prompt equality, then the remaining tables. The last two may stop at "mismatch explained".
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

**Outside and native voices (CEO)**

| Dimension | Claude | Codex | Consensus |
|---|---|---|---|
| Premises valid? | partly; demand assumed | partly; demand assumed | CONFIRMED concern, D5 |
| Right problem? | yes, but batch dedupe is off-direction | yes | mostly agree |
| Scope calibrated? | no; split the release | mixed; too much research fidelity | CONFIRMED concern, D4, C14 |
| Alternatives explored? | no | no | CONFIRMED concern, table below |
| Competitive risk covered? | no | no | CONFIRMED concern, C12 |
| Six-month path sound? | at risk | promising but exposed | CONFIRMED concern, C10, D5 |

Dispositions: Claude 1 to D4 and C11; 2 to C12 (`link --against` left for the later step); 3 to D5; 4 to C1; 5 partly to C10 (a second stream from `febrl_dedup` is optional, not added); 6 to C14; 7, 8, 10 to C12; 9 below. Codex 1 to C1 and C2; 2 to C10; 3 to D5; 4 to C2; 5 to C13 and C6. Checked in code: Fodors-Zagat arithmetic (F1 0.951 with 41.7% wrong merges), `doc_snippets.py:832`, `anchor_store.py` oldest-entity rule and docstring, `resolver.py:1715`, one `dedup` task in the registry.

| Alternative to a token blocker | Why not first |
|---|---|
| Cheaper per-pair objects | Helps every path, but 12.5 million pairs at 5,000 records stays quadratic |
| Row limit with a clear error | Honest, but the command would refuse ordinary files |
| Hand over to Splink | Adds a dependency and a second model to explain |
| Character n-grams | Finds "Jon"/"John"; more candidates. Revisit if C1 shows recall loss |

**Section 1, architecture.** One new leaf and one new class; no import from `core` upwards.
```
langres dedupe (cli) -> TokenFuzzyString (architectures) -> TokenBlocker (core/blockers)
        |                        \-> StringComparator, WeightedAverageMatcher, Clusterer (existing)
        v
  CSV reader/writer (stdlib)            harness (profile accretion) -> langres.metrics
```
At 10 times the load (50,000 records) the per-pair objects become the limit; the prototype used 0.48 GB at 5,000. Rollback: a bad release is yanked on PyPI and followed by a patch.

**Section 2, errors**

| Codepath | Failure | Handling | User sees |
|---|---|---|---|
| CSV read | missing file, not UTF-8, no header, ragged row | named error, exit 2, nothing written | file, line and cause |
| CSV read | empty file or one row | output written, zero merges | a note |
| ids | blank or duplicate | error naming rows | row numbers |
| write | output exists, disk full | refuse; write to a temporary file, then rename | cause; no half file |
| blocking | record has only common tokens | counted | count in summary |
| clustering | giant cluster | C4 warning | size and suggestion |
| archive download | checksum mismatch, offline | hard error, no partial use | expected and actual hash |
| publish gate | example fails | upload blocked | failing snippet |

Encoding, empty files and the temporary-file rename are handed to the engineering phase to confirm.

**Section 3, security.** Input is a local file and nothing leaves the machine. Formula text in a cell is written back unchanged by design and documented. Downloads are pinned and checksummed. No high-severity issue.

**Section 4, data flow.** `CSV -> check ids and columns -> records -> token pairs -> scores -> clusters -> temporary file -> --out`. Empty, malformed and duplicate paths are in the table above. No shared mutable state, so no ordering cases.

**Section 5, code quality.** `TokenBlocker` repeats `KeyBlocker`'s inspection code; reuse it if a third copy would result. No other finding.

**Section 6, tests.** Unit: tokens, cap, no-usable-token count, config round trip, id column rules, warning rule. Integration: command on the sample CSV from an installed wheel. Gate: each check shown failing. Harness: invented records with known errors. The test to trust at 2am is the README command run from the uploaded wheel. Not proved by green: quality on any user's own data.

**Section 7, performance.** Slowest path is scoring; limits are set in A1 and C1. No other finding.

**Section 8, observability.** `--log` plus the printed summary reconstruct a run. The weekly check opens an issue. No gap.

**Section 9, release.** Merge, full suite, release candidate if chosen, David's approval, publish, install from PyPI, run the README. Risk: version numbers cannot be reused.

**Section 10, trajectory.** Reversibility 4 of 5; the class and command names are the lasting commitments. Debt: two free classes, one with a weak default.

**Section 11.** Skipped, no UI.

REALITY: premise-table finding unverified=1 (outside demand) docs/plans/20261221_release_0_4_and_profile_accretion_plan.md:22
REALITY: already-done pass nothing on origin/main since 2026-12-20 adds this src/langres/core/blockers/__init__.py:1
REALITY: surface-check finding `langres dedupe` does not exist yet and is planned; other commands exist src/langres/cli.py:264
REALITY: binding-decisions finding D1 as first recommended conflicted with the class rule src/langres/architectures/fuzzy_string.py:49
REALITY: numbers finding [measured: review sweep 2026-12-21] all-pairs is not a valid reference src/langres/core/score_type.py:112
REALITY: deferred-asks pass no linked issue docs/plans/20261221_release_0_4_and_profile_accretion_plan.md:1
REALITY: pr-count pass six PRs, no ship policy file; README and command stay in step through C13 docs/plans/20261221_release_0_4_and_profile_accretion_plan.md:150

**Not in scope.** Accuracy estimate inside the command (skipped); `langres link --against` (later step); second benchmark stream (optional); per-pair object cost (noted, not planned). No TODO written.

**Failure modes:** 8 mapped, 0 critical gaps once C1 to C14 are built. **Direction:** the plan gives a front door and a test for incremental linking, and leaves measured false merges and undo to the next step. **Diagrams:** architecture, data flow; none stale in touched files.

**Approval readiness: PASS** for C1 to C14 under /autoplan's auto-decisions; D1 to D5 wait for David.

**Summary:** selective expansion; 10 native and 5 outside findings; 2 scope proposals, 0 accepted; 5 decisions open.
