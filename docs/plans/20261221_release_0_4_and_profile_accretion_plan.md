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
- `FuzzyString` keeps `AllPairsBlocker` as its default below a record count, or
  takes `blocker=`. **Decision D1.**
- Records dropped because all their tokens are too common must be counted and
  reported, never silently unmatched.

**Exit:** 5,000 `febrl_dedup` records dedupe in under 60 s and under 2 GB on
David's Mac, with BCubed F1 within 0.01 of all-pairs on a subset where all-pairs
is feasible. Recall per benchmark is published, including bad results.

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
  **"accuracy: not measured"** unless labels were supplied.
- Cells are written back unchanged, because this is the user's own data. The
  formula-escaping in `export-csv` is for a review surface. Document the difference.

**Exit:** runs from a clean core-only wheel in CI on a committed sample CSV.

### A3. One way in
Docs only; nothing is removed or renamed in 0.4.
- README opens with `langres dedupe`, then the same thing in Python with
  `FuzzyString`, then the LLM architecture.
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

**D1. How `FuzzyString` should handle larger inputs**

| Option | Benefit | Risk | Undo cost |
|---|---|---|---|
| (a) Switch to `TokenBlocker` above a record count, and say so in the result **(recommended)** | Works out of the box; small inputs are unchanged | Behaviour changes at a boundary | Low |
| (b) `TokenBlocker` always | One behaviour | Existing results shift; pairs sharing no token are lost ("Jon" / "John") | Medium |
| (c) Only when asked for | No surprises | The default still fails on real CSVs | None |

**D2. Where the online linker for B1 lives:** in the reproduction harness until
`assign` is reworked (recommended), or straight into `langres.curation`. The
first avoids fixing an API before the benchmark has shown what it needs.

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
| 1 | A1 blocker and measurements | none |
| 2 | A4 release gates | none |
| 3 | B1 and B2 | none |
| 4 | A2 CLI | 1 |
| 5 | A3 docs | 4 |
| 6 | A5 release | 1, 2, 4, 5 |

PRs 1 to 3 run in parallel, each in its own worktree. Review is capped at two
rounds per PR.
