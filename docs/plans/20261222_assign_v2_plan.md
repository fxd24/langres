# Better one-at-a-time linking: `assign` v2

> **Status:** option B built 2026-12-23, opt-in through `AssignPolicy`; see
> `docs/TECHNICAL_OVERVIEW.md` for what it does. Sections 1 to 10 are the proposal as
> written, and differ from the result in four places: there is no `grow` setting (having
> a policy is the switch); a missing verdict sends a record to review only if nothing
> matched; the vector index gained an `add` method instead of a side list; and langres
> versions without policies refuse the new file with a validation error, not a version
> message. After a budget error, a retry needs a store with a fresh budget (section 5 says
> it can simply be retried). `ERModel.save` still does not save the store. Numbers are from **development
> blocks only** (45 blocks, 1,437 records) in
> `examples/research/results/assign_linking/dev.md`, unless marked held-out.

**Goal.** When records arrive one at a time, put each in the right entity, and say "unsure"
instead of guessing.

**Recommendation.** Option B: every linked record becomes searchable, the best-scoring entity
wins, and an optional score band returns `review`. Do not add special rules for large clusters
as a default yet. Tune field weights and the threshold per dataset; that helped most.

## 1. What `assign` does today

Line numbers are in `src/langres/curation/anchor_store.py`. "Ran" means reproduced with a script.

`ERModel.assign` (`src/langres/core/resolver.py:1715`) calls `AnchorStore.assign` (`:317`), which:

1. returns the stored entity if the record id is known (`:364`);
2. compares the record with every **build-time** record, or with the nearest ones if there is a
   vector index (`:442`);
3. keeps every record that clears the clusterer's threshold (`:378-390`);
4. links to the **oldest** entity among them (`:403`), or creates a new one (`:407`);
5. saves only the entity id, not the record (`:417`).

The comparison set is all records given to `build_anchor_store`, not one founder per entity. The
benchmark's `founder only` row is therefore not today's behaviour. From an empty start, today's
`assign` equals `always new`.

| Failure | Effect | Checked |
|---|---|---|
| Assigned records are never searchable | Three identical arrivals give three entities | Ran |
| The oldest entity wins, not the best | A record identical to one in `e1` went to `e0`; the reported score, 1.0, was the one from `e1` | Ran |
| A judge that abstains counts as "no match" | A new entity is created with the reason "no anchor cleared the match threshold" | Ran |
| No "unsure" outcome | Every borderline score becomes a link or a new entity | Read |
| A match with two entities is not reported as such | The caller must work it out from the matched ids | Read |
| `ERModel.save` drops the store | `assign` raises after `load`; only `AnchorStore.save` keeps it | Ran |
| Repeating an id returns `link`, even if it was `new` | Retries look like links | Ran |

## 2. Where the errors come from

Each record was judged against the *true* clusters of the records before it, so one mistake could
not cause another. The baseline is equal field weights with threshold 0.7.

| The 1,197 records whose entity had been seen | Baseline | Name only, 0.88 |
|---|---:|---:|
| Correct with the founder alone | 92 | 269 |
| **Record view:** correct only because a later member is compared | 369 | 291 |
| **Threshold:** right entity ranked first, score too low | 477 | 324 |
| **Score:** wrong entity ranked first, link missed | 159 | 138 |
| **Score:** wrong entity ranked first, false merge | 100 | 175 |

Of the 240 first records of an entity, 32 were falsely merged by the baseline and 47 by the
name-only scorer.

- **Comparing with later members matters most** among the parts `assign` controls: 461 correct
  instead of about 99.
- **The threshold is the largest remaining cause.** In 78% of cases the right entity already
  ranks first.
- **Some errors cannot be fixed by comparing names.** 71 records share no name word with any
  earlier record of their entity.

## 3. What was tried

Settings were chosen by five-fold cross-validation over blocks.

| Linker, at a similar number of false merges | False merges | Missed links |
|---|---:|---:|
| Best member, equal weights, 0.7 (baseline, fixed) | 136 | 636 |
| Same scorer + agreement of several members | 130 | 622 |
| **Field weights tuned** | 137 | 473 |
| Field weights + margin over the runner-up | 144 | 465 |
| Field weights + threshold that rises with cluster size | 144 | 466 |
| Field weights + agreement | 143 | 466 |

- **Field weights: a clear gain.** Missed links fall by 163 (95% interval 118 to 210). The
  setting chosen on all blocks ignores location. That fits this dataset's own rule, where branches of a company are the same entity. **It must not
  become a langres default**: elsewhere, location is what separates two companies.
- **Margin, size and agreement rules: small or mixed.** At this limit they save 7 or 8 missed links
  for 6 or 7 more false merges. With a stricter limit (5%), agreement did better: 777 missed
  instead of 853, with 72 false merges instead of 70. That makes it the first rule to revisit.
- **The paper's finding is not contradicted.** It concerns language models that see a whole
  cluster. Here the scorer sees one member at a time.
- **"Unsure" works, at a price of 1.25 questions per missed link avoided.** With the name-only
  scorer, asking about 239 of 1,437 records cut missed links from 462 to 271, with false merges
  unchanged at 135. This assumes every answer is right, and the band was picked on the same
  blocks. If nobody answers, 670 links stay open.

### Would a better score help more?

The archived scores of six language models were put through the same rules, on the same cluster
states and candidates. At a similar number of false merges they were **not better** than a string
score with tuned field weights: at the 9.5% limit the string score missed fewer links in 13 of the
16 comparisons where both met the limit, though with a median of 9 more false merges.

So these archived scores are not the upper bound we hoped for. This does not show that language
models are no use here:
- it tests one decision at a time, on clusters the models built themselves;
- scores are rounded to four decimals, which limits strict thresholds;
- about 10% of the time the right entity was not among the paper's three candidates.

### Two warnings about the benchmark

- **Do not use BCubed F1 as the main score.** Putting each block into one cluster gives 71.8, more
  than any linker that decides without asking, with 632 false merges. Count false merges and
  missed links separately.
- **Missed links are undercounted.** Joining any fragment of the right entity counts as correct,
  so splitting an entity into pieces is only visible in BCubed recall.

The many comparisons above are exploratory and the intervals are not corrected for that.

## 4. Options

### A. Grow and pick the best

Store each assigned record, compare with all of them, and link to the best score.

- **Benefit:** fixes the largest `assign` failure with little new API.
- **Risk:** a wrong link now attracts more wrong links, and there is no way to say "unsure" or to
  undo. Files grow with every record.
- **Cost to reverse:** medium. The file format changes; behaviour can go back with a flag.

### B. A, plus review and the shared event log (recommended)

Adds the `review` outcome, and records each decision with its evidence in the log designed with
the golden-records plan.

- **Benefit:** borderline cases reach a person, and wrong links can be undone.
- **Risk:** more to build. Someone has to work through the review queue. Callers must handle a
  result without an entity id.
- **Cost to reverse:** medium to high once users have saved logs.

### C. B, plus a cluster-aware rule on by default

Adds agreement between members, or a threshold that rises with size.

- **Benefit:** may cut false merges in large clusters, and fits the paper's warning.
- **Risk:** the evidence is weak and comes from one dataset. It makes a decision harder to explain,
  and `threshold` no longer means one number.
- **Cost to reverse:** low in code, but changing a default moves users' results twice.

**Why B.** Growing without undo makes early mistakes permanent. The rules in C can be added later as
one setting, without changing saved files.

## 5. API sketch

Names are proposals. `assign(record)` keeps its signature.

```python
model.build_anchor_store(records, policy=AssignPolicy(grow=True, review_from=0.68))

change = model.assign(record)
change.type          # "link", "new" or "review"
change.entity_id     # None for "review"
change.evidence      # matched records, score, threshold, runner-up, other candidates

store.place(record_id, entity_id="e12")   # a person answers; None means a new entity
```

Behaviour:

- **Best score wins**; ties go to the oldest entity.
- **Several entities clear the threshold:** link to the best and list the others. `assign` never
  merges two entities by itself.
- **Between `review_from` and the threshold:** `review`. The record is stored but not searchable
  until placed.
- **The judge abstains on every candidate that could have matched:** `review`, not `new`.
- **The budget runs out:** the error is raised and nothing is stored, so the call can be retried.
- **Repeating an id** returns the original decision, marked as a repeat.

**Search.** Without a vector index, cost grows with every stored record. That matters for paid
judges: today it is bounded by the build-time set. Growth should therefore need a candidate limit
when the judge is paid. The vector indexes have `create_index` and `search` but **no way to add a
record**, so new records need a small side list, searched directly and folded in by a rebuild.

## 6. Saving, compatibility, undo and golden records

**Shared shape.** One event log, as in section 8 of `docs/plans/20261222_golden_records_plan.md` on
the `golden-records` branch. I accepted its four amendments, so it is not repeated here. In short:
- the source records and the log are the truth, and entities are computed from them;
- a golden record is a computed view, never a member;
- undo adds an event and puts the records back;
- `assign` must not link across a "keep apart" mark. If the evidence is on both sides, the result is
  `review`.

`assign` gets its members from the ledger, so an undo or merge changes the next comparison
automatically. Comparing with a merged record is a separate setting, off until measured.

**Saved files.** `anchor_store.json` moves from version 1 to 2.
- Version 1 files load and keep every entity id. Records assigned under version 1 have no content, so
  they stay linked but cannot be searched, merged or undone. Loading should say how many.
- langres 0.3 cannot read version 2; its version check already gives a clear error.
- `ERModel.save` should either save the store or warn that it does not.

**Existing callers.** With the default policy, `review` never appears and `entity_id` is always a
string. Its type still becomes `str | None`, which type checkers will report. Whether growing is the
default is decision 2.

## 7. Tests

- Each failure in section 1 as a test that fails today.
- Identical arrivals join; an unrelated one does not; the best entity wins over the oldest.
- Edges: empty store, a score exactly on each threshold, ties, abstentions, repeated ids.
- A budget error leaves the store unchanged, and paid calls still go through the budget cap.
- Replaying the log gives the same entities as the live store, before and after save and load.
- A saved version 1 file, kept as a fixture, loads with the same ids.
- Undo followed by the same record does not repeat the link. Records under review are never matched.
- The new `assign`, run on the development blocks, gives exactly the study's numbers for the same
  settings: 135 false merges and 462 missed links for the name-only scorer.

## 8. The one held-out run: frozen, not run

> **Not run, held for the built feature; a new pre-registration is needed.** Decided by the team
> lead on 2026-12-22. The variant below tests weights specific to this dataset, which we would not
> ship. The one run is better spent on the built behaviour (growing, best score, review), if David
> approves it. Do not use `--confirm-heldout` as it stands. The rest of this section is kept as a
> record.

Fixed in `examples/research/assign_linking_study.py` (commit `b4dbd59`):

| | Setting |
|---|---|
| Baseline | Best member, equal weights, threshold 0.7 |
| Candidate | Best member, name only, threshold 0.88 |
| Also reported, not part of success | Candidate with `review` from 0.68 |

**Success needs all three:**
1. at most 1 extra false merge per 100 records: 136 or fewer, against 125 for the baseline;
2. at least 15% fewer missed links: 478 or fewer, against 563;
3. the whole 95% interval for the change in missed links is below zero, resampling blocks.

The baseline's held-out numbers were already known when this was written. The run tests the field
weights and threshold. It does **not** test growing or picking the best entity on its own; both
sides already do that.

```
python examples/research/assign_linking_study.py --confirm-heldout
```

## 9. Build order, if approved

1. Event log and stored records, shared with golden records; load version 1 files.
2. Growing search and best-entity choice.
3. `review`, `place`, and the abstention and repeat fixes.
4. Agreement between members as an optional setting, only if a second dataset supports it.

## 10. Decisions for David

1. **Option A, B or C?** Recommended: B.
2. **Is growing the default?** Recommended: opt-in for one release, then the default. Turning it on at
   once fixes the surprise sooner, but changes results and file sizes for existing users.
3. **Keep the content of every assigned record?** Needed for A, B and C, and for undo. It stores
   personal data for longer, so a delete function is needed too.
4. **Held-out run:** no decision needed now. It is held for the built feature (section 8).
5. **A second dataset?** Recommended before any default rule or threshold is chosen from this work. One
   recurring file of yours would be the best test.
