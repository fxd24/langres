# Golden records: merge, provenance and undo

> **Status:** option B is built, 2026-12-23, in `src/langres/curation/golden_records.py` on the
> shared log `src/langres/curation/entity_log.py`. The text below is the proposal as approved;
> the names and details that count are in `docs/TECHNICAL_OVERVIEW.md` ("GoldenRecords").
> The prototype it mentions is removed, so the measurements in sections 6 and 7 have no script
> in the repo any more. Differences from the proposal:
>
> - The class is `GoldenRecords`, not `EntityLedger`. The merge rules are not in the log.
> - `enrich` is fixed by passing the source records (`members=`). The bug also affects
>   `most_complete`, the default, which section 1 does not say.
> - An undo is also refused if a later merge brought more records into the same entity.
> - A link that names no match goes to review only if both sides were in the entity then.
> - Not built: trusted-source and custom rules, the changes for gaps 6 and 7, the FEBRL3
>   original marker, and use of the log by `AnchorStore`.

**Goal.** Take a group of matched records, produce one best ("golden") record, show which
record each value came from, and undo a merge exactly.

**Recommendation.** Option B below: extend `Canonicalizer` to report provenance, and add one
small ledger that stores who belongs to which entity and every change to that. The golden
record is always computed from the source records and never stored as the only copy.

## 1. What exists today

"Ran" means executed for this plan on commit `bb4d6da`.

| Piece | What it does | Checked |
|---|---|---|
| `Canonicalizer.canonicalize` (`src/langres/curation/canonicalizer.py:277`) | Merges a list of records field by field, using six named rules | Ran: 33 existing tests pass |
| `Canonicalizer.enrich` (`:345`) | Merges one new record into an existing golden record | Ran: `examples/canonicalizer_enrichment.py` works |
| `Canonicalizer.save` / `load` (`:394`, `:412`) | Saves the rules, not the records | Ran, same example |
| `CanonicalizeFinalize` (`src/langres/core/op_adapters.py:463`) | Wraps the above for exactly one cluster | Read only |
| `AnchorStore` (`src/langres/curation/anchor_store.py`) | Stable entity ids, `record_id -> entity_id`, single-record `assign` | Example ran; its tests need `faiss`, which was not installed, so they were not run |
| `ClusterDelta` types `merge`, `split`, `reject` (`src/langres/curation/anchor_store.py:105`) | Reserved names; no code produces them | Read only |

`src/langres/core/canonicalizer.py` only re-exports the curation module.

### Gaps

Line numbers without a file name refer to `src/langres/curation/canonicalizer.py`.

1. **No provenance.** The result is a plain dict. The rules find the winning record and then
   discard which one it was (`:334`).
2. **No undo.** `enrich` overwrites; the losing values are gone (`:368`).
3. **`enrich` can give a wrong answer (bug, reproduced).** Folding records in one at a time
   differs from merging them together. For the names X, Y, Y, Y, X, `most_frequent` gives Y in
   one merge and X one at a time, because each step only sees two values. `most_recent` also
   goes wrong: the golden record keeps a timestamp chosen by another rule, so an older value
   can later win. Two `xfail(strict=True)` tests record this.
4. **`source_priority` is the same function as `first`** (`:191`). It works only if the caller has
   sorted the records by source. There is no way to say "trust the CRM for phone numbers".
5. **No custom rules.** Unknown names raise an error in the constructor
   (`:267`).
6. **`most_recent` drops values.** If no record has a timestamp, the field becomes `None` even
   when a value exists (`:171`). Mixed timestamp types raise a bare `TypeError`.
7. **Missing values are narrow** (`:55`). `None` and blank strings count as missing. An empty list
   counts as a value and can beat a real one.
8. **Ties depend on input order.** Order is the caller's; it is not recorded anywhere.
9. **`assign` drops the new record's content.** Only its entity id is kept
   (`src/langres/curation/anchor_store.py:411-417`), so a golden record
   that includes it cannot be rebuilt.

## 2. What other tools do

GoldenMatch was read at commit `f975665`, Splink at `79ff1f1`, dedupe on `main`, all on
2026-12-22. None of these tools was run.

| Tool | Merged record | Provenance per value | Undo |
|---|---|---|---|
| **dedupe** | Yes. Picks the value closest on average to the others by string distance; ties take the first ([canonical.py][dd]) | None returned | None seen in that file |
| **Splink** | Not found: no matching file in the source tree or issue. It outputs a `cluster_id` per record ([clustering.py][sp]) | Not found | Not found |
| **Zingg** | Docs say to build one yourself by grouping on `Zingg_ID` ([docs][z1]) | Not found | Docs claim incremental runs handle "merges, unmerges, and assignments" automatically, Enterprise only ([docs][z2]). Manual moves by a reviewer are marked "Coming soon" ([docs][z3]) |
| **GoldenMatch** | Yes: eight built-in rules plus custom plugins ([golden.py][gg]) | Yes: `FieldProvenance` holds the source row, rule, confidence and candidates ([golden.py][gg]). Off by default ([schemas.py][gs]) | Partly, see below |

**GoldenMatch's undo, from its code:**

- `unmerge_record` takes one record out, re-clusters the rest from saved pair scores, and gives
  the results new cluster ids ([cluster.py][gc]). It can store "reject" corrections, but only
  if the caller passes a memory store, and a failed write is only logged.
- `rollback_run` deletes the run's output files ([rollback.py][gr]). It does not restore an
  earlier merged state.
- In the newer identity store, `manual_merge` logs which entity was absorbed but not which
  records moved. `manual_split` creates the new entity with no golden record
  ([query.py][gq]). I found no function there that reverses a given merge.

So per-value provenance is not new. **Exact undo of a chosen merge, with the old ids back, is
something I did not find in any of the four.** That is a statement about the files read, not
proof that it is absent. In GoldenMatch I did not read `identity/survivorship.py`,
`core/survivorship/` or how corrections are applied on later runs.

`docs/THEORY.md` §9 already cites the academic basis: Swoosh for merging, and Whang and
Garcia-Molina for un-merging.

[dd]: https://github.com/dedupeio/dedupe/blob/main/dedupe/canonical.py
[sp]: https://github.com/moj-analytical-services/splink/blob/79ff1f12f69c6c35985d566f9f07bcba0fcfd54d/splink/internals/linker_components/clustering.py
[z1]: https://docs.zingg.ai/zingg/zingg-concepts/z-cluster-and-zingg-id
[z2]: https://docs.zingg.ai/zingg/running-zingg/run-incremental-matching
[z3]: https://docs.zingg.ai/zingg/running-zingg/cluster-approval
[gg]: https://github.com/benzsevern/goldenmatch/blob/f975665a2c061668f4ebbebd9b036637d74f8654/packages/python/goldenmatch/goldenmatch/core/golden.py
[gs]: https://github.com/benzsevern/goldenmatch/blob/f975665a2c061668f4ebbebd9b036637d74f8654/packages/python/goldenmatch/goldenmatch/config/schemas.py
[gc]: https://github.com/benzsevern/goldenmatch/blob/f975665a2c061668f4ebbebd9b036637d74f8654/packages/python/goldenmatch/goldenmatch/core/cluster.py
[gr]: https://github.com/benzsevern/goldenmatch/blob/f975665a2c061668f4ebbebd9b036637d74f8654/packages/python/goldenmatch/goldenmatch/core/rollback.py
[gq]: https://github.com/benzsevern/goldenmatch/blob/f975665a2c061668f4ebbebd9b036637d74f8654/packages/python/goldenmatch/goldenmatch/identity/query.py

## 3. Options

### A. Provenance only

`Canonicalizer` returns the golden record plus where each value came from. No history.

- **Benefit:** smallest change, one module. Fixes gaps 1 and 4 to 8.
- **Risk:** undo is left to each user, who must keep the source records and old ids.
- **Cost to reverse:** low. It adds one method and one return type.

### B. Provenance plus a change ledger (recommended)

Everything in A, plus a ledger holding the source records, the membership map and an
append-only log of events. Each event lists every record it moved, with the entity before
and after. Undo puts them back and recomputes.

- **Benefit:** exact undo, an audit trail, and it removes the `enrich` bug because values are
  always recomputed from all members.
- **Risk:** the source records must be kept, so files grow. On all 5,000 FEBRL3 records the
  saved ledger is 2.53 MB, against 1.33 MB for the records alone. `AnchorStore` needs a new
  file version.
- **Cost to reverse:** medium. Once users have saved ledgers, the format must be supported or
  migrated.

### C. Stored golden records with snapshots

Keep the golden record as the main copy and save the full earlier state before each merge.

- **Benefit:** fast reads, and simple undo of the latest change.
- **Risk:** undoing an older merge also discards everything after it. The stored copy can
  drift from its sources, which is the `enrich` bug made permanent. Changing a rule does not
  update old records.
- **Cost to reverse:** high. Values lost before the first snapshot cannot be recovered.

**Why B.** Source records are the only thing that cannot be rebuilt, so they are what we
should store. Merging the full member list also avoids needing the merge to give the same
result in any grouping, a condition from Swoosh that `most_frequent` does not meet.

## 4. API sketch

Names are proposals.

```python
result = FuzzyString(threshold=0.7).dedupe(records)
entities = EntityLedger.from_clusters(records, result, rules={"phone": "most_recent"})
entities.golden("e3").provenance["phone"].record_id      # which record it came from
```

Undo:

```python
change = entities.merge("e3", "e7")
entities.undo(change.seq)            # both entities back, same ids, same values
entities.split("r0042")              # take one wrong member out and keep it out
```

`Canonicalizer` keeps its current methods and return types. The new method that returns
provenance sits beside `canonicalize`, which becomes a call to it.

## 5. Behaviour

### Rules per field

| Rule | Status | Behaviour |
|---|---|---|
| Most complete | Exists | Value from the record with the most filled fields |
| Most frequent | Exists | Most common value |
| Newest | Fix | Falls back to the default rule if no record is dated; clear error on mixed types |
| Trusted source | New | An ordered source list and the name of the source field, set per field |
| Custom | New | A function that receives the existing `FieldContext` and returns the winning **record index** |
| Longest, first | Exist | Unchanged |
| Closest to the others | Later | dedupe's rule. Could suit typos; measure before adding |

A custom rule returns an index, not a value, so provenance is always known and a rule cannot
invent a value. (In GoldenMatch, a custom rule that returns no index is credited to record 0,
and one that raises falls back to `most_complete` with a warning unless a strict setting is on.
Ours should raise.) Custom functions are saved by registered name, as langres does elsewhere,
never as code. A policy with an unregistered function refuses to save.

### Ties and missing values

- A present value always beats a missing one. Empty lists and dicts should count as missing.
- Ties go to the record that comes first in the ledger's order, which is saved. The result is
  then repeatable.
- If no record has a value, the field is `None` and its provenance says no record supplied it.
- An entity with one record stays an exact copy, as today.

### Provenance

Each field stores the winning `record_id`, the rule, and every non-missing candidate with its
record id. It is computed on request, so it costs no storage.

### Undo

- **Undo a merge:** every moved record returns to its earlier entity, with the old ids.
- **Remove one wrong member:** it moves to a new entity. The golden record then equals one that
  never included it.
- History grows and is never deleted. "Exact prior state" means ids, membership, golden records
  and provenance. It does not mean the history or the keep-apart list is unchanged.

### Later decisions after an undo

- **Later merge or split of the same records:** the undo is refused with a message naming the
  records. The later change must be undone first.
- **Unrelated later changes:** not affected.
- **Records linked in the meantime:** each follows the records it was matched to. If they are on
  both sides, or there is no evidence, it goes to review and belongs to no entity until placed.
- **Matching again:** undo stores the two sides as "keep apart", so the same merge is refused.
  This can be turned off for an accidental merge.

The prototype stores keep-apart as record pairs, which grows with the product of the two sides.
The real version should store the two sides once.

### Saving

One JSON file, no pickle: source records, event log and rules. Loading replays the events.
Membership and golden records are not stored, so they cannot disagree with the history. For
large sets a saved checkpoint may be needed; this has not been measured.

## 6. Measuring quality without gold merged records

1. **Known originals.** FEBRL copies are made by corrupting an original record, so the original
   is the true merged record. This gives real accuracy.
2. **Stability.** Remove one member at a time and count changed values. This needs no labels,
   but a stable rule can still be wrong.
3. **Planted errors.** Add a wrong member, then check that undo removes every trace of it.
4. **Human check.** Sample fields where candidates disagree. In FEBRL3 that is 39% of fields in
   groups of two or more (4,512 of 11,650), so review should focus there.

Prototype numbers:

| Rule | Picks the original value (FEBRL4 pairs) | Values that change if one member is removed (FEBRL3 groups of 3+) |
|---|---|---|
| Most complete | 1,353 of 2,192 (61.7%) | 6.5% |
| Most frequent | 1,204 of 2,192 (54.9%) | 4.9% |
| Longest | 1,199 of 2,192 (54.7%) | 6.8% |
| First | 1,204 of 2,192 (54.9%) | 6.7% |

The first column counts only fields where the two records differ, in both record orders. **It
does not rank the rules in general.** With two records, most frequent can only tie, so it
equals first. The data is synthetic, and the original is likely to be the more complete record,
which favours most complete. A fair ranking needs groups of three or more with a known
original. FEBRL3 has those, but our copy dropped the marker for which record is the original;
restoring it as a separate file is part of step 3 below.

## 7. Prototype result

Run on public data already in the repo, with no model calls. 16 tests pass and 2 are expected
failures for the `enrich` bug.

- The new code gives the same values as today's `Canonicalizer` for five rules on all 2,000
  FEBRL3 entities, and each named source record does hold the value.
- 25 random merges, undone newest first, restore each of the 25 earlier states exactly.
- An older merge can be undone while an unrelated newer one stays.
- Saving and reloading gives the same state.

A practical warning: `FuzzyString()` with its default threshold of 0.5 put 71 of the first 400
FEBRL3 records into one group. At 0.7 the largest group had 3 and no group mixed two people.
A golden record built from a wrong group is wrong however good the rules are.

## 8. Shared data shape with incremental linking

Agreed with agent `assign-v2` on 2026-12-22. There is **one** log for assign, merge, split
and undo. The prototype runs on this shape.

```
EntityEvent   seq, type (new | link | merge | split | reject | review),
              moves [{record_id, before, after}], evidence, keep_apart, undoes
Evidence      matched_record_ids, candidate_entity_ids, score, threshold,
              runner_up_entity_id, runner_up_score
MergedRecord  entity_id, member_ids, record, provenance {field: record_id, rule, candidates}
```

**From its proposal:**

- Source records plus the log are the truth. Current state is computed from the log.
- Members are kept in arrival order. Entity ids are never reused, and a merged-away id still
  resolves to the surviving entity.
- A golden record is a computed view. It is never a member or an input to another golden record.
- Scoring a new record against the golden record is a separate setting, off until measured.
- `review` means the record is known but in no entity until a person places it.

**Four amendments, which `assign-v2` accepted:**

| Change | Reason |
|---|---|
| `moves` replaces `record_ids`, `entity_id` and `from_entity_id` | One source id cannot describe a merge of three entities, or an undo that returns records to several. A test covers the three-entity case |
| Add `keep_apart` | Assign has to refuse a link that an undo ruled out |
| Add `candidate_entity_ids` to the evidence | A reviewer needs to see every candidate, not only the runner-up |
| No `undo` type | Undoing a merge is a `split`, and undoing a split is a `merge`, with `undoes` naming the event |

What this requires of assign: keep the content of every record (gap 9), and store the matched
**source** record ids on every link, because undo uses them to place later arrivals.

**How assign will use it** (stated by `assign-v2`; not built yet):

- One `new`, `link` or `review` event per record. Assign never merges entities by itself.
- If a record matches two or more entities, it links to the best score and lists the others in
  `candidate_entity_ids`. Undo ignores matches in entities it does not touch.
- If the matches are on both sides of a keep-apart, the record goes to review.
- A record in review cannot be matched against until it is placed by a later `link` or `new`.
- If the judge abstains, the record goes to review. If the budget runs out, no event is written.
  Neither may be logged as `new`.

Not in the prototype: placing a reviewed record as `new`, looking up a merged-away id, and the runner-up fields.

The log should be one module in `langres.curation`, extending the names `ClusterDelta` already
reserves. Whichever of the two features is approved first adds it; the other imports it.

## 9. Build order, if approved

1. `Canonicalizer`: provenance, trusted source, custom rules, and the fixes for gaps 6 and 7.
2. The ledger in `langres.curation`, used by `AnchorStore` for its records and ids. `enrich`
   stays for compatibility, with its limit documented.
3. Restore the FEBRL3 original marker and publish the rule comparison.

Steps 1 and 3 do not depend on incremental linking. Step 2 does.

## 10. Decisions for David

1. **Option A, B or C?** Recommended: B.
2. **Keep every assigned record's content?** Recommended: yes. Without it a linked record can
   be neither merged nor undone. The cost is storage, and personal data is kept for longer, so
   a delete function would be needed.
3. **Should undo block the same merge from happening again?** Recommended: yes by default, with
   an option to turn it off.
4. **What to do about the `enrich` bug now?** Recommended: document the limit straight away and
   fix it through the ledger. Raising an error for the two affected rules is safer but breaks
   existing callers.
