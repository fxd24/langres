<!-- /autoplan restore point: "/Users/davidgraf/work/langres/.claude/worktrees/plan-0.4/.gstack/tmp/autoplan/plan-0.4-release-and-accretion-autoplan-restore-20261221-233512.md" -->
## Implementation plan
# Release 0.4 and the profile-accretion reproduction

> **Status:** APPROVED by David on 2026-12-22. D1(d), D2 (harness), D3 (publish
> `0.4.0rc1` first), D4(a) two releases, D6(a). **D5 is open:** no real file is
> named yet, and `langres dedupe` does not ship until it has been tried on one.
> Publishing to PyPI and any paid call still need David's separate approval.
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

<!-- autoplan-accepted:dx -->
- **E1. The README's first run works from an empty folder.** The README gives a small CSV to paste into `customers.csv`, the command, the printed summary and the output rows, including one duplicate and one unmatched row. The gate runs those literal blocks in an empty folder, with the `langres` program of the environment under test, and compares the output file. This replaces the "committed sample CSV" in A2, C4 and C5. The README states that Python 3.12 or newer is needed. Target: under 2 minutes from `pip install` to reading the result; one person other than the author of the page tries it once before the release.
- **E2. What each release contains, by D4.** With (a): 0.4.0 is PR 2, C12, E3, E9, E10 and A5, and keeps the current README opening with E3's limits beside it; 0.5.0 is PRs 1, 4 and 5 and its own A5. Goal 1 is then met by 0.5.0. With (b): the table above holds. PR 3 is independent either way. If C1 fails, the A1 prototype stays on its branch and only the measurements are merged.
- **E3. The free path's limits stand beside the first example.** Wherever the README opens with `FuzzyString`, the next lines give the measured record limit and the over-merging result, and show how to look at the largest cluster.
- **E4. The command's options are fixed before coding.** `langres dedupe INPUT.csv --out OUTPUT.csv`, with `--out` required. `--columns name,city` is the comma-separated list of columns to compare; without it, all columns except the id are compared, and the summary lists them. `--threshold` takes 0 to 1 and the help shows the default. `--id-column NAME`. `--max-token-records N` overrides the cap. `--delimiter` and `--encoding` default to comma and UTF-8, with or without a byte-order mark. `--log FILE` writes the same judgement log as Python's `log=`. `--force` replaces an existing output. No prompts. Row numbers mean the row a spreadsheet shows, with the header as row 1, in ids, errors and docs.
- **E5. No option can damage the input.** The command refuses when input, `--out` and `--log` are the same file, also through a link and also with `--force`. Output goes to a temporary file in the same folder and is renamed at the end, so an error or Ctrl-C leaves no partial output.
- **E6. Errors follow one contract.** Errors and warnings go to stderr as `error[code]: what happened. Fix: what to do.` Usage and input errors exit 2, runtime failures exit 1, and a C4 warning alone exits 0. Codes are stable and listed in the CSV tutorial. Messages name rows and columns, never cell values or ids, and list at most ten rows. Specified cases: missing, unreadable, empty or header-only file; wrong encoding (names `--encoding`); one column that contains semicolons or tabs (names `--delimiter`); uneven rows; missing or duplicate ids (names `--id-column`); `cluster_id` already present (says to rename or remove it); unknown column; threshold out of range; output exists (names `--force`); failed write (says that no output was written). An unexpected failure prints the exception, the langres and Python versions, and that no output was written; `--verbose` prints the full trace. Tests cover each case.
- **E7. Large files do not fail silently.** The number of candidate pairs is printed before scoring. Above the largest size tested, the command warns, gives the measured time and memory, and names `--max-token-records`. Records with no usable token are counted and their rows listed, up to ten.
- **E8. Command and Python agree, or the docs say where they differ.** `TokenFuzzyString` takes the same arguments as `FuzzyString` plus `max_token_records`. The Python example says that `.dedupe()` leaves out unmatched records and shows how to get them. README and both docstrings say which free class to use, in one table. `langres --help` starts with `dedupe` instead of describing review tooling only. After "accuracy: not measured" the summary says what to do next: look at the largest clusters, then calibrate with labels.
- **E9. Upgrade notes cover every removed public name.** Comparing `__all__` in 0.3.0 and `main` gives 44 names gone from `langres` and `langres.core`, not only `link` and `dedupe`. The notes map each to its replacement, plus renamed result fields and moved modules. They open with `LANGRES_OFFLINE`: 0.3.0 reads it, 0.4 ignores it without a message, and only the choice of architecture now decides whether money can be spent. `langres.link`, `langres.dedupe` and the 42 others raise an error that names the replacement; this adds a message, not a working alias. The before/after example is run by the gate. The notes say how to stay on 0.3.0.
- **E10. The release gate checks identity, and a failure after upload has a plan.** Tag, package metadata and `langres --version` must agree; PyPI's 0.3.0 reports itself as 0.2.0. If the check after upload fails: retry for up to 15 minutes for the index to update, then yank the version, fix, and publish the next patch number. The weekly check updates one open issue instead of adding a new one. `make publish`, which uploads without any check, is changed to point to the workflow.
- **E11. README and PyPI switch together.** The new opening is prepared on the release branch. With D3, the candidate is published and checked from that branch, and the branch merges to `main` only with the final release. This completes C13.
- **E12. One tested walkthrough in the docs.** `docs/GETTING_STARTED.md` and `docs/TUTORIAL_YOUR_OWN_CSV.md` start with the README's first run; the research path follows. The tutorial joins the gate's document list, stops sending people who outgrow `FuzzyString` straight to the paid model, and labels pandas as an extra install. Under D4(a) this lands with 0.5.0, and 0.4.0 changes only the wrong statements.
- **E13. The reproduction cannot claim a match it did not check.** B1 reports each value as `verified`, `mismatch` or `skipped`, and exits non-zero on any unexplained mismatch. Prompt equality is part of that status, unlike in the Peeters script, which prints it but passes on F1 alone. A mismatch shows the row number and hashes, not a text difference (C8). A failed download is retried up to three times; a checksum mismatch shows both hashes, keeps nothing and is not retried. A short section in `docs/BENCHMARKS.md` gives the install, download, run and expected result.
<!-- /autoplan-accepted:dx -->

<!-- autoplan-accepted:eng -->
- **F1. C2's selection rule has no valid answer, so David decides the quality gate (D6).** The full grid was run on a prototype on 2026-12-22: `dblp_acm` never exceeds 0.778 pairwise precision in any of 54 settings, and C2 asks for 0.90. **D6 options:** (a) **recommended:** relax the gate in two ways: report `dblp_acm` without gating on it, and check C1's bars on the data the setting was chosen from instead of on held-out data. The bars themselves stay. The rule then picks correlation clustering, threshold 0.80, cap 20, which meets every C1 bar on the data it was chosen from. State openly that it passes when FEBRL is held out and fails when `fodors_zagat` is held out, that `fodors_zagat` precision is 0.905 (95% interval 0.83 to 0.96), and that the grid was seen before the setting was fixed. Try it on one real file (D5) before the command ships. `dblp_scholar`, not yet run, is evaluated once and reported. (b) Keep C2 as written; C11's fallback then applies and `langres dedupe` does not ship. (c) Improve the scorer first, then repeat the study. If no setting is eligible in any fold, the study reports that and stops.
- **F2. Quality is measured on the final clusters.** Pairwise precision and BCubed come from the finished partition, with unmatched records counted as their own clusters, not from pair scores before clustering. They are computed from counts, so a giant cluster cannot exhaust memory. Tests: a false bridge between two correct clusters lowers precision; `fodors_zagat` merge-nothing F1 is 0.9307.
- **F3. The blocker reports what it did, once, for Python and the command.** `TokenBlocker` has a side-effect-free count step that returns the number of distinct pairs, the capped tokens and the records with no usable token, before any pair object is built. It has a saved `fields` setting, so the id and excluded columns affect neither blocking nor scoring; changing ids must not change pairs or scores. `DedupeResult` carries these counts, and the command prints them instead of rebuilding the pipeline. Each unordered pair is emitted once.
- **F4. A hard limit prevents running out of memory.** Above a measured number of pairs, the run stops before scoring with an error that names `--max-token-records`. This replaces the warning-only rule in E7. The limit is chosen so that a run stays under 2 GB. Recall, pairs and memory are also measured on an invented file of 25,000 to 50,000 rows, because a fixed cap drops more useful tokens as files grow. CI checks the pair count, not the time.
- **F5. Messy files are handled.** Rows are read in order, with blank lines and line breaks inside cells keeping spreadsheet row numbers right. Columns get safe internal names, because a column called `model_config` breaks schema creation today. Duplicate or empty headers, no column left to compare, and cells beyond the reader's size limit are errors under E6. Cells holding only spaces count as missing. `--row-ids` ignores an `id` column and uses row numbers, and the duplicate-id error names it. A messy fixture with "N/A", "-", "unknown", one row, and shared placeholders must not merge unrelated rows at the shipped threshold; at today's 0.5, `FuzzyString` does merge them. If the fixture fails, listed placeholders count as missing too.
- **F6. The log is as safe as the output.** `--log` is written to a temporary file and renamed, and an existing log needs `--force`. The output keeps normal file permissions. Without `--force`, a file that appears during the run is not replaced. The help says that the log contains record ids, and that cells are written back unchanged, including spreadsheet formulas.
- **F7. Results repeat.** Pairs are sorted and `cluster_id` is numbered by the first row of each cluster. A test compares two runs with different hash seeds. This repeatability is for the same input only (C12). Usage errors from the argument parser follow E6 too.
- **F8. Publishing is split into three jobs.** `build` makes the files and their hashes; `verify` installs and runs them without publishing rights; `publish` alone has the PyPI permission, checks the hashes, uploads, and never installs or runs the package. Publishing needs a tag and a successful `test-full` on that commit, for both triggers. Test: a changed file stops the upload. Setting the version in `pyproject.toml` is part of A5.
- **F9. The check after upload can see the new version.** `[tool.uv] exclude-newer = "2026-07-21"` hides later packages for any `uv` command run in the checkout (confirmed). The post-upload and weekly checks install outside that setting, name the exact version, and compare it. A failed network or index is reported as "could not check", never as a bad release. Yanking is a manual step by David after a confirmed defect; this replaces the automatic wording in E10.
- **F10. Removed names raise `ImportError`.** Python drops the text of an `AttributeError` for `from langres import link` (confirmed). 43 of the 44 names fail today; `langres.core.metrics` still works, and `langres.core.benchmark` still works as an import, so the notes list those two as working paths. This corrects E9. Both ways of reaching a name are tested, and the old and new examples run in separate installations. If `LANGRES_OFFLINE` is set to a true value, building a paid architecture warns once that it no longer blocks spending.
- **F11. B1 states what the archive can prove.** Its candidate scores are rounded to four decimals. Of 46,296 online decisions, 352 joins have tied rounded scores, and taking the first listed gets 133 of them wrong, so "the same cluster for every record" is not reachable. The replay uses the unrounded best score for the join decision, strictly above 0.5. For rounded ties it follows the archived choice and counts them as `ambiguous`, separately from `verified`. The expected number in each status is fixed; an unexpected skip, a missing score or a changed count fails. Trials keep their identity when pairs repeat. Files are checked by their own hashes, extraction stays inside its folder, and no pickled file is loaded.
- **F12. B2 starts empty and measures one thing at a time.** The paper's 80 blocks (2,572 records) start with no known entities, so today's `assign`, which only searches known records, answers "new" every time (confirmed from an empty start). It is therefore reported as equal to that baseline and not run. The comparison that isolates accumulation uses one scorer and one choice rule, once with only founding records searchable and once with all of them. In the string baseline `anchor` compares with the first member, `pairmax` takes the best member, and `profile` takes the best value per field over all members. State resets for each block. An arrival is a false merge if its true entity differs from the founding record's. The split into development and held-out blocks is by hash and committed before any baseline runs. This replaces the `assign` baseline in C10.
- **F13. Order.** PR 1 starts only after D6. PR 2 and PR 3 do not depend on it. Tests from this review belong to the PR that adds the behaviour.
<!-- /autoplan-accepted:eng -->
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

### Phase 2: Design review

Phase 2 skipped — no UI scope detected.

### Phase 2.5: Developer experience review

<!-- autoplan-accepted:dx -->
- **E1. The README's first run works from an empty folder.** The README gives a small CSV to paste into `customers.csv`, the command, the printed summary and the output rows, including one duplicate and one unmatched row. The gate runs those literal blocks in an empty folder, with the `langres` program of the environment under test, and compares the output file. This replaces the "committed sample CSV" in A2, C4 and C5. The README states that Python 3.12 or newer is needed. Target: under 2 minutes from `pip install` to reading the result; one person other than the author of the page tries it once before the release.
- **E2. What each release contains, by D4.** With (a): 0.4.0 is PR 2, C12, E3, E9, E10 and A5, and keeps the current README opening with E3's limits beside it; 0.5.0 is PRs 1, 4 and 5 and its own A5. Goal 1 is then met by 0.5.0. With (b): the table above holds. PR 3 is independent either way. If C1 fails, the A1 prototype stays on its branch and only the measurements are merged.
- **E3. The free path's limits stand beside the first example.** Wherever the README opens with `FuzzyString`, the next lines give the measured record limit and the over-merging result, and show how to look at the largest cluster.
- **E4. The command's options are fixed before coding.** `langres dedupe INPUT.csv --out OUTPUT.csv`, with `--out` required. `--columns name,city` is the comma-separated list of columns to compare; without it, all columns except the id are compared, and the summary lists them. `--threshold` takes 0 to 1 and the help shows the default. `--id-column NAME`. `--max-token-records N` overrides the cap. `--delimiter` and `--encoding` default to comma and UTF-8, with or without a byte-order mark. `--log FILE` writes the same judgement log as Python's `log=`. `--force` replaces an existing output. No prompts. Row numbers mean the row a spreadsheet shows, with the header as row 1, in ids, errors and docs.
- **E5. No option can damage the input.** The command refuses when input, `--out` and `--log` are the same file, also through a link and also with `--force`. Output goes to a temporary file in the same folder and is renamed at the end, so an error or Ctrl-C leaves no partial output.
- **E6. Errors follow one contract.** Errors and warnings go to stderr as `error[code]: what happened. Fix: what to do.` Usage and input errors exit 2, runtime failures exit 1, and a C4 warning alone exits 0. Codes are stable and listed in the CSV tutorial. Messages name rows and columns, never cell values or ids, and list at most ten rows. Specified cases: missing, unreadable, empty or header-only file; wrong encoding (names `--encoding`); one column that contains semicolons or tabs (names `--delimiter`); uneven rows; missing or duplicate ids (names `--id-column`); `cluster_id` already present (says to rename or remove it); unknown column; threshold out of range; output exists (names `--force`); failed write (says that no output was written). An unexpected failure prints the exception, the langres and Python versions, and that no output was written; `--verbose` prints the full trace. Tests cover each case.
- **E7. Large files do not fail silently.** The number of candidate pairs is printed before scoring. Above the largest size tested, the command warns, gives the measured time and memory, and names `--max-token-records`. Records with no usable token are counted and their rows listed, up to ten.
- **E8. Command and Python agree, or the docs say where they differ.** `TokenFuzzyString` takes the same arguments as `FuzzyString` plus `max_token_records`. The Python example says that `.dedupe()` leaves out unmatched records and shows how to get them. README and both docstrings say which free class to use, in one table. `langres --help` starts with `dedupe` instead of describing review tooling only. After "accuracy: not measured" the summary says what to do next: look at the largest clusters, then calibrate with labels.
- **E9. Upgrade notes cover every removed public name.** Comparing `__all__` in 0.3.0 and `main` gives 44 names gone from `langres` and `langres.core`, not only `link` and `dedupe`. The notes map each to its replacement, plus renamed result fields and moved modules. They open with `LANGRES_OFFLINE`: 0.3.0 reads it, 0.4 ignores it without a message, and only the choice of architecture now decides whether money can be spent. `langres.link`, `langres.dedupe` and the 42 others raise an error that names the replacement; this adds a message, not a working alias. The before/after example is run by the gate. The notes say how to stay on 0.3.0.
- **E10. The release gate checks identity, and a failure after upload has a plan.** Tag, package metadata and `langres --version` must agree; PyPI's 0.3.0 reports itself as 0.2.0. If the check after upload fails: retry for up to 15 minutes for the index to update, then yank the version, fix, and publish the next patch number. The weekly check updates one open issue instead of adding a new one. `make publish`, which uploads without any check, is changed to point to the workflow.
- **E11. README and PyPI switch together.** The new opening is prepared on the release branch. With D3, the candidate is published and checked from that branch, and the branch merges to `main` only with the final release. This completes C13.
- **E12. One tested walkthrough in the docs.** `docs/GETTING_STARTED.md` and `docs/TUTORIAL_YOUR_OWN_CSV.md` start with the README's first run; the research path follows. The tutorial joins the gate's document list, stops sending people who outgrow `FuzzyString` straight to the paid model, and labels pandas as an extra install. Under D4(a) this lands with 0.5.0, and 0.4.0 changes only the wrong statements.
- **E13. The reproduction cannot claim a match it did not check.** B1 reports each value as `verified`, `mismatch` or `skipped`, and exits non-zero on any unexplained mismatch. Prompt equality is part of that status, unlike in the Peeters script, which prints it but passes on F1 alone. A mismatch shows the row number and hashes, not a text difference (C8). A failed download is retried up to three times; a checksum mismatch shows both hashes, keeps nothing and is not retried. A short section in `docs/BENCHMARKS.md` gives the install, download, run and expected result.
<!-- /autoplan-accepted:dx -->

**Product type:** command-line tool plus Python library. **Mode:** DX polish.

**Persona (inferred, not confirmed by David).** A Python-literate data or backend engineer with a CSV of customers or suppliers holding duplicates. They compare two or three tools in one sitting, copy from the README, give up after about five minutes, and expect no key or cost. Second reader: a coding agent running the command unattended.

**Empathy narrative.** "PyPI says langres finds records for the same entity. I run `pip install langres`; it takes seconds. The README opens with resources, operations and recipes, which I skip. I paste the first example and get `No module named 'langres.architectures'`. I check the version: `0.2.0`, though pip installed 0.3.0. Is the README wrong, or my install? I try `langres dedupe customers.csv`: invalid choice. The help says 'Human review tooling for the langres flywheel'. I had duplicates to find, not a flywheel. I open Getting Started; its first command needs a git checkout. Four minutes in I have no result and three other tabs open." Install, import error, version and help text were observed on 2026-12-21; the feelings are predicted.

**Benchmark** (clock: from install to reading a result on one's own CSV)

| Tool | First run | Time | Choice | Source |
|---|---|---|---|---|
| langres 0.3.0 | example fails | never | Python only | observed; cold `uv` install 1.2 s, 45 MB |
| langres, this plan | install, one command | about 2 min, estimated | accuracy shown as not measured | plan |
| GoldenMatch | install, `goldenmatch dedupe customers.csv` | not measured | configures itself; about 50 options | its README and `cli/dedupe.py` |
| csvdedupe | field names, then label pairs | not measured | asks for training; adds a `Cluster ID` column | [docs](https://csvdedupe.readthedocs.io/en/latest/) |
| Splink | settings, blocking, estimation, predict, cluster | not measured | a model you specify; explains its scores | [docs](https://moj-analytical-services.github.io/splink/getting_started.html) |

**Time to first result:** today none; target under 2 minutes. **Moment that convinces:** the user's own file comes back with `cluster_id`, and the summary admits what it does not know. Delivered by the README command.

**Journey**

| Stage | Does | Friction | Status |
|---|---|---|---|
| Discover | reads README | vocabulary before use | fixed, A3 |
| Install | `pip install langres` | Python 3.12 unstated; wrong version printed | fixed, E1, E10 |
| Hello world | runs first example | import error; no sample file | fixed, A4, E1 |
| Real usage | own CSV | giant clusters, Excel files, slow | fixed, C1 to C4, E4 to E7 |
| Debug | reads an error | errors on stdout, no codes | fixed, E6 |
| Upgrade | 0.3 to 0.4 | 44 names gone, one spend guard ignored | fixed, E9 |

**First-time report.** T+0:00 install works. T+0:30 example fails (A4). T+1:00 version looks wrong (E10). T+2:00 `langres dedupe` unknown (A2). T+3:00 Getting Started wants a checkout (E12). T+4:00 gave up.

**Outside and native voices (DX)**

| Dimension | Claude | Codex | Consensus |
|---|---|---|---|
| Getting started under 5 min? | not as written; no sample file | plausible, unproven; no sample file | CONFIRMED concern, E1 |
| Names guessable? | options undefined | options undefined | CONFIRMED concern, E4 |
| Errors actionable? | no contract, 6/10 cap | no contract | CONFIRMED concern, E6 |
| Docs findable and complete? | tutorial goes stale | starts with research | CONFIRMED concern, E12 |
| Upgrade safe? | bare error | matrix too thin | CONFIRMED concern, E9 |
| Environment friction-free? | not judged directly | two publishing paths | one voice only, E10 |

Severity disagreement: Codex rated three findings critical, the native reviewer none. (1) Ids in messages and logs: accepted for messages (E6). Hiding ids in the judgement log is rejected, because the review step joins on them; the log is a local file the user asked for. (2) Output or log overwriting the input: accepted as critical, E5. (3) Reproduction reporting success on a mismatch: accepted for the new harness, E13; the existing script is unchanged.

Not accepted: `--json`, `--fail-on-warning`, `--cluster-column`, a `--no-id-column` switch, choosing the architecture or clusterer on the command line, configurable warning limits, a generated CLI page, a product-title notice on every run (help and README say it), a competitor table by the quickstart (C12 covers it). Each is an extra that no failure above depends on.

**Error paths (agent-ready-v1), after E6 and E10**

| Path | Class | what | fix | recovery | code | context | trace | redaction | channel | Cap |
|---|---|---|---|---|---|---|---|---|---|---|
| duplicate ids | usage | pass | pass | N/A | pass | N/A | N/A | pass | pass | none |
| semicolon file | usage | pass | pass | N/A | pass | N/A | N/A | pass | pass | none |
| failed write | environment | pass | pass | pass | pass | pass | N/A | pass | pass | none |
| crash | unexpected | pass | partial | pass | pass | pass | pass | exception text may hold a cell value | pass | none |

**Passes**

1. Getting started 3 → 8. No sample file, import error. E1, E3.
2. CLI and API 5 → 8. Options undefined. E4, E5, E8.
3. Errors 4 → 8. Contract missing. E6, E7, E13.
4. Documentation 5 → 7. One walkthrough; the docs remain large. E12.
5. Upgrade 3 → 8. 44 names, one ignored setting. E9.
6. Environment 6 → 7. Typed package, no prompts; one publishing path. E10.
7. Community 3 → 3. Permissive licence, contributing guide, no question channel or outside users. D5, nothing added.
8. Measurement 4 → 6. Weekly check plus one manual try. No telemetry, by choice.

**Already exists and is reused:** `langres info`, `doc_snippets.py`, atomic refusal in `import-csv`, the lazy `__getattr__` in `langres/__init__.py`, `docs/BENCHMARKS.md`. **Not in scope:** the list under "Not accepted". No TODO written.

**Checklist.** First result under 2 minutes; one install command; meaningful first output; errors follow E6; defaults shown in help; examples run by the gate; upgrade table complete; runs unattended; no key; changelog kept. Community channel: not planned.

## DX Review Scorecard

| Dimension | Before | After |
|---|---|---|
| Getting started | 3 | 8 |
| API/CLI | 5 | 8 |
| Errors | 4 | 8 |
| Documentation | 5 | 7 |
| Upgrade | 3 | 8 |
| Environment | 6 | 7 |
| Community | 3 | 3 |
| Measurement | 4 | 6 |
| **Overall** | **4.1** | **6.9** |

"After" scores the plan, not a product. Community below 6 is adoption debt that this plan does not address. Time to first result: none today, under 2 minutes as target. Principles: friction, uncertainty, defaults with overrides, code in context, agents as users: covered. Learning by doing: README only.

**Unresolved:** D1 to D5.

### Phase 3: Engineering review

<!-- autoplan-accepted:eng -->
- **F1. C2's selection rule has no valid answer, so David decides the quality gate (D6).** The full grid was run on a prototype on 2026-12-22: `dblp_acm` never exceeds 0.778 pairwise precision in any of 54 settings, and C2 asks for 0.90. **D6 options:** (a) **recommended:** relax the gate in two ways: report `dblp_acm` without gating on it, and check C1's bars on the data the setting was chosen from instead of on held-out data. The bars themselves stay. The rule then picks correlation clustering, threshold 0.80, cap 20, which meets every C1 bar on the data it was chosen from. State openly that it passes when FEBRL is held out and fails when `fodors_zagat` is held out, that `fodors_zagat` precision is 0.905 (95% interval 0.83 to 0.96), and that the grid was seen before the setting was fixed. Try it on one real file (D5) before the command ships. `dblp_scholar`, not yet run, is evaluated once and reported. (b) Keep C2 as written; C11's fallback then applies and `langres dedupe` does not ship. (c) Improve the scorer first, then repeat the study. If no setting is eligible in any fold, the study reports that and stops.
- **F2. Quality is measured on the final clusters.** Pairwise precision and BCubed come from the finished partition, with unmatched records counted as their own clusters, not from pair scores before clustering. They are computed from counts, so a giant cluster cannot exhaust memory. Tests: a false bridge between two correct clusters lowers precision; `fodors_zagat` merge-nothing F1 is 0.9307.
- **F3. The blocker reports what it did, once, for Python and the command.** `TokenBlocker` has a side-effect-free count step that returns the number of distinct pairs, the capped tokens and the records with no usable token, before any pair object is built. It has a saved `fields` setting, so the id and excluded columns affect neither blocking nor scoring; changing ids must not change pairs or scores. `DedupeResult` carries these counts, and the command prints them instead of rebuilding the pipeline. Each unordered pair is emitted once.
- **F4. A hard limit prevents running out of memory.** Above a measured number of pairs, the run stops before scoring with an error that names `--max-token-records`. This replaces the warning-only rule in E7. The limit is chosen so that a run stays under 2 GB. Recall, pairs and memory are also measured on an invented file of 25,000 to 50,000 rows, because a fixed cap drops more useful tokens as files grow. CI checks the pair count, not the time.
- **F5. Messy files are handled.** Rows are read in order, with blank lines and line breaks inside cells keeping spreadsheet row numbers right. Columns get safe internal names, because a column called `model_config` breaks schema creation today. Duplicate or empty headers, no column left to compare, and cells beyond the reader's size limit are errors under E6. Cells holding only spaces count as missing. `--row-ids` ignores an `id` column and uses row numbers, and the duplicate-id error names it. A messy fixture with "N/A", "-", "unknown", one row, and shared placeholders must not merge unrelated rows at the shipped threshold; at today's 0.5, `FuzzyString` does merge them. If the fixture fails, listed placeholders count as missing too.
- **F6. The log is as safe as the output.** `--log` is written to a temporary file and renamed, and an existing log needs `--force`. The output keeps normal file permissions. Without `--force`, a file that appears during the run is not replaced. The help says that the log contains record ids, and that cells are written back unchanged, including spreadsheet formulas.
- **F7. Results repeat.** Pairs are sorted and `cluster_id` is numbered by the first row of each cluster. A test compares two runs with different hash seeds. This repeatability is for the same input only (C12). Usage errors from the argument parser follow E6 too.
- **F8. Publishing is split into three jobs.** `build` makes the files and their hashes; `verify` installs and runs them without publishing rights; `publish` alone has the PyPI permission, checks the hashes, uploads, and never installs or runs the package. Publishing needs a tag and a successful `test-full` on that commit, for both triggers. Test: a changed file stops the upload. Setting the version in `pyproject.toml` is part of A5.
- **F9. The check after upload can see the new version.** `[tool.uv] exclude-newer = "2026-07-21"` hides later packages for any `uv` command run in the checkout (confirmed). The post-upload and weekly checks install outside that setting, name the exact version, and compare it. A failed network or index is reported as "could not check", never as a bad release. Yanking is a manual step by David after a confirmed defect; this replaces the automatic wording in E10.
- **F10. Removed names raise `ImportError`.** Python drops the text of an `AttributeError` for `from langres import link` (confirmed). 43 of the 44 names fail today; `langres.core.metrics` still works, and `langres.core.benchmark` still works as an import, so the notes list those two as working paths. This corrects E9. Both ways of reaching a name are tested, and the old and new examples run in separate installations. If `LANGRES_OFFLINE` is set to a true value, building a paid architecture warns once that it no longer blocks spending.
- **F11. B1 states what the archive can prove.** Its candidate scores are rounded to four decimals. Of 46,296 online decisions, 352 joins have tied rounded scores, and taking the first listed gets 133 of them wrong, so "the same cluster for every record" is not reachable. The replay uses the unrounded best score for the join decision, strictly above 0.5. For rounded ties it follows the archived choice and counts them as `ambiguous`, separately from `verified`. The expected number in each status is fixed; an unexpected skip, a missing score or a changed count fails. Trials keep their identity when pairs repeat. Files are checked by their own hashes, extraction stays inside its folder, and no pickled file is loaded.
- **F12. B2 starts empty and measures one thing at a time.** The paper's 80 blocks (2,572 records) start with no known entities, so today's `assign`, which only searches known records, answers "new" every time (confirmed from an empty start). It is therefore reported as equal to that baseline and not run. The comparison that isolates accumulation uses one scorer and one choice rule, once with only founding records searchable and once with all of them. In the string baseline `anchor` compares with the first member, `pairmax` takes the best member, and `profile` takes the best value per field over all members. State resets for each block. An arrival is a false merge if its true entity differs from the founding record's. The split into development and held-out blocks is by hash and committed before any baseline runs. This replaces the `assign` baseline in C10.
- **F13. Order.** PR 1 starts only after D6. PR 2 and PR 3 do not depend on it. Tests from this review belong to the PR that adds the behaviour.
<!-- /autoplan-accepted:eng -->

**Selection study, rerun by me (own tokenizer, `source` excluded; 54 settings per dataset)**

| Setting | Dataset | BCubed F1 | Merge nothing | Pairwise precision | Largest |
|---|---|---|---|---|---|
| correlation, 0.80, cap 20 | febrl_dedup | 0.965 | 0.571 | 1.000 | 6 |
| same | febrl_person | 0.987 | 0.667 | 1.000 | 2 |
| same | fodors_zagat | 0.975 | 0.931 | 0.905 (8 of 84 merged pairs wrong) | 3 |
| same | dblp_acm | 0.869 | 0.708 | 0.705 | 14 |
| chosen from FEBRL only: closure, 0.65, cap 20 | fodors_zagat | 0.633 | 0.931 | 0.006 | 185 |

Only correlation at 0.80 with cap 20 or 50 meets C1. The interval resamples clusters 2,000 times. The real blocker may differ slightly.

**Scope.** About 12 source and test files and two new classes. The smaller arrangement was considered: put token blocking into `KeyBlocker` as an option. Rejected: that class puts a record in one bucket, and this needs many. Two shapes were compared: a blocker that only streams pairs (shallow, the command must recount), and one that also reports its plan (chosen, F3).

```
CSV -> reader (F5) -> records -> TokenBlocker.count -> limit (F4) -> pairs -> StringComparator
   -> WeightedAverageMatcher -> clusterer -> DedupeResult + counts (F3) -> temp file -> rename (E5)
release tag -> build -> verify (no rights) -> publish (PyPI right only) -> check after upload (F9)
```

**Tests**

```
PATH                                       EXISTING            NEEDED
TokenBlocker pairs / cap / fields          none                unit, save and load in a new process
record with only capped tokens             none                unit, Python and command
pair limit                                 none                unit, dense overlapping tokens
TokenFuzzyString quality bars              none                benchmark test (C1, F2)
FuzzyString unchanged                      test_w4_proofs      extend
command happy path                         test_cli pattern    end to end from the wheel (E1)
command errors, Ctrl-C, same-file paths    none                table-driven (E5, E6, F5, F6)
two hash seeds                             none                end to end
from langres import link                   none                unit, 43 names
gate detects a broken README or version    test_doc_snippets   extend
publish refuses a changed file             none                workflow test
B1 ties, missing score, all skipped        test_peeters        new, invented records
B2 false merge into a ten-member entity    none                new, invented records
```
0 of 13 paths fully covered today; 13 planned. No language-model evaluation is needed. No test becomes obsolete.

**Outside and native voices (engineering)**

| Dimension | Claude | Codex | Overlap |
|---|---|---|---|
| Architecture sound? | no channel for counts | same, unbounded memory | both, F3, F4 |
| Tests sufficient? | gaps | gaps | both |
| Performance bounded? | hard limit needed | hard limit needed | both, F4 |
| Security covered? | publish right too wide | same | both, F8 |
| Error paths handled? | log, CSV cases | same | both, F5, F6 |
| Deployment manageable? | date limit missed; yank step | may yank a healthy release | both, F8, F9 |

Codex ran to the end and its text was read in full. gstack's checker could not read its severity labels and marks it "unverified", so it earns no formal credit and the formal consensus is N/A. Findings: native 21 (1 critical, 6 high, 8 medium, 6 low); Codex 14 (7 high, 6 medium, 1 low). All were mapped to F1 to F13. Not adopted: running `assign` as a separate baseline (F12 shows why it adds nothing here).

**Performance.** Prototype at cap 20: under 1 s of scoring for 56,574 pairs on `febrl_dedup`; 6.0 s for 444,741 pairs on `dblp_acm`. Pairs drive memory, F4.

**Failure modes:** wrong merges (C4, F1), memory (F4), overwritten input (E5), half-written log (F6), healthy release judged bad (F9), silent spending (F10), replay that checks nothing (F11). 0 critical gaps once built.

**Parallel work.** Lane A: PR 1 then 4 (`core/blockers`, `architectures`, `cli.py`). Lane B: PR 2 (`.github`, `tools`). Lane C: PR 3 (`data`, `examples`). Then PR 5 and 6. Shared file: `CHANGELOG.md`.

**Already exists and is reused:** `KeyBlocker` pattern, `CorrelationClusterer`, `StringComparator`, `doc_snippets.py`, `peeters.py`. **Not in scope:** faster pair objects, character n-grams, a better scorer (unless D6 c), changing `FuzzyString`. No TODO written.

REALITY: premise-table finding unverified=1 (outside demand); C2 premise false docs/plans/20261221_release_0_4_and_profile_accretion_plan.md:22
REALITY: already-done pass version string already fixed on main src/langres/_version.py:1
REALITY: surface-check finding uv date limit affects post-upload check pyproject.toml:241
REALITY: binding-decisions pass two-step direction kept; D1 to D6 open docs/plans/20261221_release_0_4_and_profile_accretion_plan.md:7
REALITY: numbers finding [measured: grid rerun 2026-12-22] one setting family passes src/langres/core/clusterers/correlation.py:1
REALITY: deferred-asks pass no linked issue docs/plans/20261221_release_0_4_and_profile_accretion_plan.md:1
REALITY: pr-count pass six PRs, three lanes docs/plans/20261221_release_0_4_and_profile_accretion_plan.md:176

**Approval readiness: PASS** for F2 to F13 under /autoplan's auto-decisions; F1 waits for David as D6.

**Summary:** scope accepted as-is; architecture 4, code quality 3, tests 13 gaps, performance 2; 0 critical gaps; 6 decisions open.

## Decision Audit Trail
<!-- AUTONOMOUS DECISION LOG -->

| # | Phase | Decision | Classification | Principle | Rationale | Rejected |
|---|---|---|---|---|---|---|
| 1 | CEO | C1 to C9, C11 to C14 added | Mechanical | 1, 2 | The free default merges most records; docs and gate gaps confirmed in code | Keeping "within 0.01 of all-pairs" |
| 2 | CEO | C10 exit test for the benchmark | Mechanical | 1 | Goal 2 had no pass condition | A second benchmark stream |
| 3 | CEO | Accuracy estimate inside the command left out | Taste | 2 | Belongs to a later step | X1 |
| 4 | Design | Skipped | Mechanical | 6 | No user interface | none |
| 5 | DX | E1 to E13 added | Mechanical | 1, 5 | First run, options, errors and upgrade were undefined | Nine optional command features |
| 6 | DX | Record ids stay in the log file | Taste | 5 | The review step joins on them | Codex: hide them |
| 7 | Eng | F2 to F13 added | Mechanical | 1, 5 | Memory, publishing, replay and file-reading faults, several reproduced | Running `assign` as its own baseline |
| 8 | Eng | F1 quality gate not decided | Owner decision | none | Relaxing a quality bar is David's call | Deciding it automatically |

David decided D1 to D4 and D6 as recommended on 2026-12-22. D5 stays open.

The chosen options were already written into the reviewed text (E2, F1, D3), so no review phase was run again.
