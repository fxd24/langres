# Your own CSV in 15 minutes

You have a messy CSV of records — customers, companies, products — and some rows
are the same real-world thing spelled differently. This tutorial takes you from
that file to **entity clusters** at **$0** (no API key, no LLM, no spend), then
shows how to calibrate the match threshold from a handful of labels and persist
the pipeline for reuse.

> **`FuzzyString` always uses an all-pairs blocker, at any row count.** It needs
> only the **core** install (`pip install langres`, Python 3.12 or newer) —
> fully offline, no network, no model download, no API key, ever (it has no
> paid model slot to spend from). There is no automatic row-count switch to a
> different blocker; O(N²) all-pairs is the tradeoff for staying $0 and simple.
> **That limits it to a few thousand rows:** 1,000 records took 0.6 s and 0.1 GB of
> memory, 5,000 took 16 s and 0.35 GB. With `log=`, 1,000 records take 66 s and
> 3.4 GB, because every pair is recorded. For more rows, build a `Resolver` with a
> blocker that proposes fewer pairs, such as `KeyBlocker`, which is still free.
> `VectorLLMCascade` also handles more rows, but it is a paid architecture. The
> examples below use a 5-row file. (Step 1 uses pandas, which langres does not
> install: `pip install pandas`. Threshold calibration in step 4 needs the
> `[trained]` extra, for scikit-learn.)

This is the middle rung of the docs ladder:

- **Below:** [`examples/quickstart_models.py`](https://github.com/fxd24/langres/blob/main/examples/quickstart_models.py) —
  dedupe a list of dicts in ~10 lines.
- **Here:** a real CSV, a typed schema, a calibrated threshold, save/load.
- **Above:** [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) — racing judges, paid LLM
  judges, the budget seam.
- **The big picture:** [`docs/GETTING_STARTED.md`](GETTING_STARTED.md) — the whole
  flywheel lifecycle (LLM bootstrap → log → review at the margin → train a cheap
  student → cascade → save/load) that this CSV walkthrough is one slice of.

---

## 1. From CSV to records

A named architecture's `.dedupe()`/`.compare()` take **plain dicts**. pandas
turns a CSV into exactly that with `df.to_dict("records")`:

```python
import pandas as pd

# dtype=str keeps ids and zip codes as strings (no "1" -> 1 surprises).
df = pd.read_csv("contacts.csv", dtype=str)
records = df.to_dict("records")
# records[0] -> {"id": "1", "name": "Acme Corporation", "city": "New York", ...}
```

Two conventions input normalization relies on:

- **A unique `id` per record.** If every row has an `"id"` key, langres uses it;
  if none do, it assigns positional ids. A *mix* raises (it can't tell which
  source is authoritative). A duplicate `id` in a `dedupe` batch also raises.
- **Flat, scalar fields.** Inferred schemas coerce each value to `str | None`
  (and turn `NaN`/`None` into `None`, never the string `"nan"`). A nested
  `list`/`dict` value raises with guidance — pass an explicit schema for those.
  The first call fixes the fields for the life of the model: later records are converted
  the same way, but a field that the first ones did not have is ignored.

---

## 2. Author a Pydantic schema

You *can* skip this — `FuzzyString().dedupe(records)` will infer an ephemeral
all-`str | None` schema from the record keys. But an inferred schema is **not
durable**: a saved artifact that references it cannot be reloaded in a fresh
process (the class was minted at runtime and isn't importable by name). For
anything you intend to `save`/`load`, declare a real schema and pass it as
`schema=` at construction.

A langres schema is any Pydantic model with a **string `id`** field. Declare the
fields you want to match on — the string judge compares them field-by-field:

```python
from pydantic import BaseModel
from langres.core.registry import register_schema

@register_schema("Contact")          # register by name -> durable save/load
class Contact(BaseModel):
    id: str
    name: str
    city: str | None = None
    email: str | None = None
```

`@register_schema("Contact")` records the class in langres' component registry
under a stable name, so a saved pipeline referencing it reloads in any process
that has imported the module — the config-registry contract, no pickle. (Omit it
and in-process use still works; only cross-process `load` of an artifact needs
the name.)

> **What gets matched, and where `embed_text` fits.** `FuzzyString`'s string
> comparator scores on the schema's declared `str | None` fields (`name`, `city`,
> `email` here) via rapidfuzz — one similarity per field, weighted and combined;
> `id` is excluded. `VectorLLMCascade` derives its *blocking* text from those
> same declared string fields automatically (concatenated). A schema-level
> `@computed_field embed_text` is a separate, **advanced** convention: it only
> takes effect when you hand-build a `VectorBlocker(schema=..., text_field="embed_text")`
> yourself (the declarative path the benchmark loaders use) — the named
> architectures do **not** read it. You don't need it for this tutorial; just
> declare the fields that identify the entity.

---

## 3. Dedupe — no key, no spend

Construct `FuzzyString` with your schema and call `.dedupe()`. It stays **$0**
with no LLM and no API key, by construction — it has no paid model slot, so
there's nothing to opt out of:

```python
from langres.architectures import FuzzyString

model = FuzzyString(schema=Contact, threshold=0.6)
result = model.dedupe(records)

print([sorted(c) for c in result])
# [['1', '2'], ['3', '4']]      # "Acme Corporation"/"Acme Corp", etc.

print(result.architecture, result.score_type)
# FuzzyString heuristic
```

The result is a plain `list[set[str]]` of id-clusters, and it is
**self-describing**: `result.architecture` and `result.score_type` tell you
exactly what ran (`result.backbone` is `None` here — nothing with weights ran).
**Singletons are dropped** — a record that matches nothing does not appear in
the output.

> **Entity linking instead of dedupe?** Use `model.compare(left, right)` to
> score one pair; it returns a `LinkVerdict` that is truthy iff it's a match
> (`if model.compare(a, b): ...`) and carries `.score`, `.reasoning`, and the
> full `.judgement`.

### On the threshold

`threshold=0.6` is a **magic constant** — a guess. Different judges score on
different scales (`"heuristic"` for string, `"sim_cos"` for embeddings,
`"prob_llm"` for an LLM), so a number that's right for one is meaningless for
another. `threshold=None` (the default) means 0.5 for `FuzzyString`, and that is
often too low: on the first 1,000 records of `febrl_dedup` it put 682 records in
one cluster. Derive the threshold from data (step 4), and look at the largest
cluster before you trust a result:

```python
largest = max(result, key=len, default=set())
print(len(largest), [r for r in records if r["id"] in largest])
```

---

## 4. Calibrate the threshold from a few labels

Once you can label even a handful of pairs as match / non-match, stop guessing.
Score those pairs with `.compare()`, then hand the scores and labels to
`derive_threshold`, which picks the cut that best separates them (Youden's J on
the ROC curve by default):

```python
from langres.training.calibration import derive_threshold

labeled = [
    (records[0], records[1], True),    # Acme Corporation / Acme Corp  -> match
    (records[2], records[3], True),    # Totally Different Co / Company -> match
    (records[0], records[4], False),   # Acme / Unrelated Bakery        -> no
    (records[1], records[4], False),
]

scores, labels = [], []
for left, right, is_match in labeled:
    verdict = model.compare(left, right)
    scores.append(verdict.score)
    labels.append(is_match)

threshold = derive_threshold(scores, labels)   # -> ~0.907, from the data
clusters = FuzzyString(schema=Contact, threshold=threshold).dedupe(records)
```

`derive_threshold` needs the `[trained]` extra (scikit-learn):
`uv sync --extra trained`. It needs **both** a positive and a negative label
under the default `"youden"` method (it raises on a single class); pass
`method="percentile", percentile=...` for a label-agnostic cut.

> **Where do labels come from at scale?** langres has a whole *flywheel* for
> this: opt into `model.dedupe(records, log="judgements.jsonl")` to record every
> judge call, `select_for_review` the uncertain margin, collect human corrections
> (`langres review` or the CSV round-trip), and harvest them into labeled pairs
> with `langres.core.harvest` — which feeds this exact `derive_threshold`, and
> then a cheap trained student behind a cascade. The end-to-end story is in
> [`docs/GETTING_STARTED.md`](GETTING_STARTED.md), runnable at $0 in
> [`examples/flywheel_min.py`](https://github.com/fxd24/langres/blob/main/examples/flywheel_min.py); the
> harvest-only slice is [`examples/flywheel_threshold_harvest.py`](https://github.com/fxd24/langres/blob/main/examples/flywheel_threshold_harvest.py)
> and [`docs/EXPERIMENTS.md`](EXPERIMENTS.md).

---

## 5. Save and load the pipeline

The `model` from step 4 already holds its bound pipeline in memory — reuse it
directly for more calls in the same process. To freeze it into a portable
artifact (reload it in a fresh process, ship it to another machine), call
`.save`/`.load`. Every `ERModel` has this pair, and a named architecture
round-trips **as itself** — loading a saved `FuzzyString` hands back a
`FuzzyString`, not a generic `Resolver`:

```python
model = FuzzyString(schema=Contact, threshold=threshold)
clusters = model.dedupe(records)

model.save("artifacts/contacts_v1")        # writes resolver.json (+ sidecars)
reloaded = FuzzyString.load("artifacts/contacts_v1")   # -> a FuzzyString instance
assert reloaded.dedupe(records) == clusters
```

`save` writes a **human-readable `resolver.json` manifest** plus per-component
sidecar state; `load` rebuilds every slot from the component registry by its
`type_name` — **no pickle, no code execution**. This is why step 2's
`@register_schema("Contact")` matters: `load` looks the schema up by that name.
Load the artifact in a fresh process and it reconstructs identically (import the
module that defines `Contact` first so the registration runs).

---

## Where to go next

- **Spend a little on an LLM judge.** Set `OPENROUTER_API_KEY`, install the
  `[llm]` and `[semantic]` extras (`uv sync --extra llm --extra semantic`), and
  construct `VectorLLMCascade(llm="openrouter/openai/gpt-4o-mini", schema=Contact)`
  instead of `FuzzyString` — same `.dedupe()`/`.compare()` calls, under a default
  **$1 spend cap** (`budget_usd=`). See [`docs/EXPERIMENTS.md`](EXPERIMENTS.md).
- **Test your pipeline in CI without spending.** See
  [`docs/TESTING_AT_ZERO_COST.md`](TESTING_AT_ZERO_COST.md) — inject a DummyLM-backed
  judge for deterministic, offline, $0 assertions.
- **Contribute a new matching method.** See
  [`docs/ADDING_A_METHOD.md`](ADDING_A_METHOD.md).
