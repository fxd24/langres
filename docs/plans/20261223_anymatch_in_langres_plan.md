# AnyMatch in langres: train your own matcher on your own data

**Status: built and compared (finished 2026-12-26, results in
[Published results](../PUBLISHED_RESULTS.md#anymatch)). The text below is the design as reviewed on 2026-12-23. David approved option A and PR 1. The changes from the
review are listed in section 10.** Names marked *new* do not exist yet. Claims marked ✔ were run; the outputs are
`design_probe.json`, `speed_probe.json`,
`speed_gpu.json` and `tolerance_check.json` in `examples/research/anymatch/results/`. Times
marked *estimate* were not measured.

## 1. What a user writes

### One dataset: train, save, load, use

```python
class Product(BaseModel):
    id: str
    name: str | None = None
    description: str | None = None
    price: str | None = None

records = [{"id": "a1", "name": "Bose QC 35 II black", "price": "299"}, ...]
labels = [Correction(left_id="a1", right_id="b7", label=True), ...]    # or "corrections.jsonl"

# Finds candidates by embedding: the 10 nearest records of each record.
model = Resolver.from_schema(Product, blocker="embedding", threshold=0.5)   # new: blocker=
model.fit(records, pairs=labels, split=0.2, method=AnyMatch())         # new: AnyMatch
print(model.fit_report_.metrics)                                       # on the held-out 20%

model.save("my-anymatch")                                              # save before any search
print(align_pairs(model.candidates(records), labels).coverage)         # matches the search finds

model = Resolver.load("my-anymatch")
result = model.dedupe(new_records)
```

`fit` keeps the candidate search and replaces the scorer with the trained model.

**`blocker="embedding"` is new** (PR 2). Today `from_schema` compares all pairs for every matcher
except `matcher="embedding"`, and that one cannot be saved ✔, because its text function has no
name. Both will use the named function that langres already has (`concat_comparable_fields`). With
it the pipeline finds the same pairs, can be saved ✔, and a reloaded one works on new records ✔.
The default stays all pairs.

**A saved folder can contain your records.** Any search, also through `candidates` or `dedupe`,
builds the vector index, and saving after that writes the text of the indexed records in plain
form (`corpus.json`). So the example saves first, and the guide says why.

**What it costs**, on the 2,173 Abt-Buy records:

| Step | Pairs | Time |
|---|---|---|
| Candidate search by embedding, laptop (M1 Max), model load included | 14,532 | 33 s ✔ |
| GPT-2 on those pairs, laptop, 83 pairs per second ✔ | 14,532 | about 3 min, *estimate* |
| GPT-2 on **all** pairs, laptop | 2,359,878 | about 8 hours, *estimate* |
| GPT-2 on the 14,532 pairs, RTX 3070, 632 pairs per second on somewhat shorter pairs ✔ | 14,532 | about half a minute, *estimate* |
| GPT-2 on **all** pairs, RTX 3070 | 2,359,878 | 1 to 1.5 hours, *estimate* |
| Training on one dataset the size of Abt-Buy, RTX 3070: 3,880 examples | | about 20 s per epoch, *estimate* from the research runs; 7 to 50 epochs |

This is why the example does not use the default all-pairs search.

### Several datasets with different columns

```python
matcher = AnyMatch().fit_matcher({                                     # new
    "products": (products, product_labels),
    "customers": (customers, customer_labels),
})
places = Resolver.from_schema(Place, blocker="embedding", matcher=matcher, threshold=0.5)
result = places.dedupe(place_records)                                  # columns never seen
```

- **Names.** The name decides which pairs are drawn, is put in front of the ids, and appears in
  error messages. Renaming a class changes nothing. `Resolver.fit` uses the fixed name `"data"`.
- **Schema.** Records can be dictionaries or instances of a schema. For dictionaries the schema
  is inferred, as langres does today: **every** key except `id` is a column, in alphabetical
  order. To leave a column out or keep an order, pass instances of a class.
- **In `Resolver.fit`** the records go through the pipeline's own schema, so a column that is not
  in it is not trained on, and the text is the same in training and in use. A test checks this.
- **Comparisons.** Only the search for hard matches needs them. They are computed inside, with
  `StringComparator.from_schema` on that schema. There is nothing to set.
- **Labels.** Before any training, an error with the dataset's name for: a label that names an
  unknown id; only matches or only non-matches. The second one says what to do, because many
  people record only matches: add pairs that were looked at and are different.
- **Different columns work** because the model reads values, never column names.

**If you already have candidates**, pass an `AlignedSplit` in place of a `(records, labels)`
pair. The two forms can be mixed:

```python
shop = align_pairs(my_candidates, product_labels).train                # exists
matcher = AnyMatch().fit_matcher({"products": shop, "customers": (customers, customer_labels)})
```

### The parts (PR 1)

`fit_matcher` does exactly this:

```python
train, valid = anymatch_pairs(sources, seed=0)                         # new: the recipe
matcher = SequenceClassifierMatcher("openai-community/gpt2")           # new: the model
matcher.fit(*zip(*train), valid=valid, seed=0)
```

All parts take and return lists of `(candidate, label)`, the pair type that langres already has, so
they can be combined freely. `valid` decides when training stops. `anymatch_pairs` sets it aside **first**, from the original
labelled pairs, and builds the training set from the rest: a tenth of the matches and a tenth of
the non-matches of each dataset. So these pairs influence neither the search for hard matches nor
the balance, and the model is judged on real record pairs. With `valid=` the caller supplies them.

**Pairs, not whole records, are set aside.** The same record may appear on both sides, the same
pair may not. Real labels connect most records: in six of eight research datasets one connected
group holds 48% to 92% of the pairs ✔ (`holdout_check.json`), so whole records often cannot be set
aside. This cannot flatter the reported quality, which comes from `split=`, by whole records.

**Limit:** the early-stopping score itself looks better than it is, because the model has seen some
of the records, and it can favour training for too long. It is never reported as quality; the
docstrings and the log line say so. Whether setting aside whole records would choose a similar epoch
is **not tested**: the research runs store one validation F1 per epoch and no score per pair, so
the comparison needs new GPU runs. The research runs have the same limit.

If a
dataset has one match or one non-match, that pair is trained on and none of its kind is set aside. If
this leaves no match or no non-match in total, the call fails and asks for more labels or `valid=`.

## 2. Where candidates come from in `fit`

| | `AnyMatch` | `QLoRA` |
|---|---|---|
| Training pairs | built from the labelled ids; no search runs | pairs that the search proposes and that have a label, as today |
| A labelled match that the search would miss | is trained on | is lost, as today |
| `fit_report_.coverage` | `None`: not measured, because no search ran | the share of labelled matches that the search proposed, as today |
| `fit_report_.metrics` | quality of the matcher on **all** held-out labelled pairs | quality on the held-out pairs that the search proposed |

So the AnyMatch report says nothing about the search. The user gets that number from the coverage
line in the first example, which works today.

The docstring of `FitReport.coverage` gets one sentence for this case.

**How `_fit_finetune` tells the two apart.** By what the method can do, not by its class.
langres already does this for matchers: `Resolver.fit` asks whether a matcher has the
function `fit`, through a protocol in `core/fit.py`. The same file gets one more:

```python
@runtime_checkable
class MatcherTrainer(Protocol):                                        # new
    """A training method that turns labelled records into a finished matcher."""
    def fit_matcher(self, sources, *, valid=None, seed=0) -> Matcher: ...
```

`_fit_finetune` checks it first. A method with `fit_matcher` gets candidates from the labels,
and its matcher goes into the pipeline. Any other method continues in today's code, unchanged,
including its error for unknown methods. `AnyMatch` therefore also works without litellm,
which today's code imports before it checks anything ✔.

`labels=` (one label per proposed candidate) has no ids to build from. With `AnyMatch` it is
an error that points to `pairs=`.

## 3. The new parts

| Part | Where | Used by |
|---|---|---|
| `SequenceClassifierMatcher(base)`: trains and runs a yes/no classifier on the text of a pair | `core/matchers/sequence_classifier.py` | any Hugging Face classifier |
| `pairs_from_labels(records, labels, schema=None)`: one labelled candidate per label, in label order | `data/mining.py` | every method with `fit_matcher` |
| `value_pairs(pairs, cap, seed)`: pairs of single values per column name, balanced | `data/mining.py` | any training on text |
| `anymatch_pairs(sources, valid=None, seed=0)`: the recipe with its numbers (400 + 800, 600) | `training/anymatch.py` | AnyMatch, and the same recipe with another model |
| `AnyMatch(base="openai-community/gpt2")`: calls the two in order | `training/anymatch.py` | users |

`base` is the only setting. Learning rate, epochs and patience are constants in the matcher's
file, with the values of the research script.

**Used as they are:** `Resolver.fit`, `align_pairs` and its split, `mine_misclassified_pairs`,
`sample_negative_pairs`, `flip_pairs`, saving through `SerializableState` ✔.
**Left alone:** `finetune()` and `QLoRATrainer`, which train a chat model to answer in words.

## 4. langres must reproduce the research run

The research script and the library are two implementations of one recipe. The proof that the
library works is that it gives the same result: the same nine targets, data, seeds and
settings, through `AnyMatch().fit_matcher(sources, valid=..., seed=...)`.

**The limits below are fixed now.** At the time of writing I have looked at no test score of a
trained model, and the library code does not exist.

**What had been produced by then:** the research runs for ABT (20:59) and AMGO (22:01), seed 1,
had finished. Their test scores were not read.

### Step 1: the same input, exactly. No GPU.

It starts where a user starts: the original tables and label files, with the original record ids,
so that a record that appears in many pairs is one record. The records are shuffled. For all nine
targets and seeds 1 to 3 the library must give:

- the same training texts and labels, in the same order. The reference is one sha256 per run in
  `results/text_hashes.json`. It was made by the research script, which joins the tables with its
  own code and gives every pair its own ids, and was committed before the library existed; the
  files on the GPU box have the same hashes ✔. We may not commit the texts themselves, because
  three datasets have no licence.
- the same texts for the validation and test pairs (same file);
- the same token ids, the same batches in the first epoch and the same starting weights.

One difference is a failure. Both sides call the same `mine_misclassified_pairs`,
`sample_negative_pairs` and `flip_pairs`, so step 1 cannot find an error in those three. The
research script needs 12 s to build one target ✔.

**Result, 2026-12-23: passed.** All 27 training sets, all validation and test texts, and for seed 1
the token ids, batches, starting weights and training constants are equal ✔
(`reproduction_step1.json`, `reproduce.py`). As a control, one renamed dataset, another seed or one
changed label each make the check fail.

### Step 2: the same result. GPU.

Both sides use seed 1. The GPU does not promise identical sums, so results may differ slightly.
Library runs that differ in pair ids or labels are not compared at all; that is a failure.

- **Rule A, the mean.** For each target take the variance of the research F1 over seeds 1, 2 and 3.
  `s` = square root of the sum of the nine variances, divided by 9. The two means over nine targets
  may differ by at most **2.83 × `s`** (2 × √2). If that is more than 2.0 points, one seed proves too
  little (the paper's own ablations differ by 0.72 to 3.19 points): the library also runs seeds 2
  and 3, and the means over three seeds may differ by at most 1.63 × `s` (2 × √(2/3)).
- **Rule B, every target.** Count the test pairs where the library decides differently from the
  research run with the same seed. Allowed: **twice the largest number between two research seeds,
  plus 3 pairs**. Errors that cancel out in the mean are caught here.
- **Accepted** means A and B. The F1 difference per target is reported, not judged.

**How good is this rule?** Simulated exactly as written ✔ (`tolerance_check.json`). We do not know
the real spread, so three sizes were tried. If the library behaved like just another seed, the worst
case for a correct one, the rule accepts it 90% to 93% of the time. A library with a constant shift
in eight targets, up in four and down in four, is never accepted with small or medium spread, but
28% of the time with large spread. In that case the proof is weak and we say so.

**Cheap first check: ABT and AMGO with rule B**, about 45 minutes of GPU together (*estimate* from
the research runs). Every target trains for about as long, so the choice is about noise: these two
have 206 and 234 test matches; BEER, FOZA and ITAM have 14, 22 and 27. A correct library passes this
check at least 98% of the time in the simulation. If it fails, we look for the cause before the other
seven run (about 2.5 hours, *estimate*).

**Environment.** The GPU box has torch 2.10.0 and transformers 5.20.2 ✔; `[semantic]` asks for
torch 2.12.1 or later. Both sides must use the same versions, so the library goes to the versions of
the research runs, not the other way round:

- a **new** virtual environment in our folder, with the versions listed by the queue's environment,
  then langres with `--no-deps` and its small dependencies (pydantic, rapidfuzz, scikit-learn). The
  queue's environment is not changed. **Built on 2026-12-23** ✔ (`step2-versions.txt`); numpy is
  newer there than in the queue's environment, because langres requires it;
- the training pairs are built **on the laptop**, where the research texts were built, copied to the
  box and checked there against the hashes before training starts. Tried for ABT, seed 1: equal ✔.
  Pairs built on the box are not equal: a few answers of the random forest that picks the hard
  matches differ between the two machines, even with the same package versions, and more differ
  with another rapidfuzz version (`platform_check.json`). So the same seed gives the same training
  set on one machine with fixed versions, not everywhere;
- the versions that langres supports are tested separately: by the test suite with a tiny model,
  and by one ABT run whose result is reported but is not part of the acceptance.

The three research seeds have to be finished; seed 3 is last in the queue.

## 5. Options that were considered

- **A. A trainable matcher, a recipe function and a thin `AnyMatch` method. Chosen.** Cost to
  undo: low until release; after that the saved format of the matcher must be kept.
- **B. A classifier trainer behind `finetune()`.** Its interface passes chat conversations and
  returns a model for `LLMMatcher`. A classifier has neither, and several datasets would lose
  their boundaries, which the recipe needs.
- **C. An `AnyMatch` architecture class.** An architecture fixes the steps of a pipeline.
  AnyMatch trains one step and works with any candidate search.

## 6. Three things a researcher will want to change

**Another base model.** Replaces the model; nothing else changes.

```python
matcher = AnyMatch(base="answerdotai/ModernBERT-base").fit_matcher(sources)
```

Any model that `AutoModelForSequenceClassification` loads should work. Only GPT-2 has been
tried; the constants may not suit others, and larger models may not fit in 8 GB.

**Another way to choose training pairs.** Replaces `anymatch_pairs`. It is a plain function,
so nothing has to be registered:

```python
def only_hard(pairs, seed):
    hard = mine_misclassified_pairs(pairs, cap=200, seed=seed)
    return hard + sample_negative_pairs(hard + [p for p in pairs if not p[1]], ratio=5, seed=seed)

rest, valid = set_aside(pairs_from_labels(products, product_labels), seed=0)
chosen = only_hard(rest, seed=0)
matcher = SequenceClassifierMatcher("openai-community/gpt2")
matcher.fit(*zip(*chosen), valid=valid, seed=0)
```

`set_aside` is the function that `anymatch_pairs` uses. Without `valid=`, `fit` calls it on what it
is given. That is right for plain labelled pairs, which is how `Resolver.fit(records, pairs=...)`
uses the matcher, but not after choosing or copying pairs; the docstring says so.

**A rule added to the question.** Replaces one method of the matcher, `question`. The rule
belongs to the dataset, so it sits on the schema:

```python
class ProductByColour(Product):
    rule: ClassVar[str] = "Two colours of one product are different."

class ProductAnyColour(Product):
    rule: ClassVar[str] = "Two colours of one product are the same."

@register("rule_matcher")
class RuleMatcher(SequenceClassifierMatcher):
    type_name = "rule_matcher"

    def question(self, candidate):
        return f"{getattr(candidate.left, 'rule', '')} {super().question(candidate)}".strip()

train, valid = anymatch_pairs(
    {"strict": (strict_records, strict_labels), "loose": (loose_records, loose_labels)}, seed=0
)
matcher = RuleMatcher("openai-community/gpt2")
matcher.fit(*zip(*train), valid=valid, seed=0)
```

- One matcher learns from several rules, because each pair brings its own. That is the point:
  a rule that never changes during training teaches nothing.
- The records are instances of the two classes. Pairs of single values carry no rule.
- `@register` **and** `type_name` are both needed: without its own `type_name` the matcher is saved
  under the name of the base class and comes back without the rule. To load it in a new process,
  the file with the class has to be imported first. A test does this in a fresh process.

What these three need: the setting `base`, the method `question` and the function `set_aside`.
An earlier draft had `exclude=` for columns that must not be read. It is gone: `id` is never
read, and any other column is left out of the schema.

**Later steps.** A small decision model such as Saif 2B can use `anymatch_pairs` unchanged, but
reads its probability from answer words, so its likely route is `QLoRA`. Not tested. Training on
disagreements between teachers would be another method with `fit_matcher`.

## 7. Traps

1. **`split=` can hold out almost everything.** langres moves whole connected groups of records, and
   one group is often giant. With `split=0.2`, 82% to 100% of the pairs were held out on AMGO, DBAC
   and DBGO for every one of 20 seeds, and at least 78% on ABT for 18 of them ✔. This is a fault in
   `align_pairs` and affects every trainable matcher. It is being fixed on `fix/split-overshoot`.
   **PR 2 starts after that**, because the first example uses `split=0.2`.
2. **A column can contain the answer.** In Fodors-Zagats the column `class` is the label. Such a
   column must be left out of the schema; the guide says so.
3. **Saved size.** 503 MB with GPT-2 ✔. The weights are copied into the saved folder.
   `save_pretrained` for the Hugging Face Hub refuses such a model ✔, because langres publishes no
   trained state there. Sharing a trained matcher means sharing the folder. Changing that is a
   separate decision.
4. **Installation.** `[semantic]` for the model and the candidate search, `[trained]` for finding
   hard matches. No new dependency.
5. **Licences.** Written from the paper; the authors' code has no licence and was not opened. We
   ship no trained weights.

**Handled elsewhere:** a saved QLoRA pipeline that points to a temporary folder, and a held-out
part that is silently empty, are being fixed on `fix/finetune-save-and-empty-split`. PR 2 changes
the same function and starts after that branch is merged.

## 8. Pull requests

**PR 1: the parts.** Usable alone as in "The parts". Changes no existing behaviour.

| File | Change |
|---|---|
| `src/langres/core/matchers/sequence_classifier.py` | new: matcher, text format, training loop, `set_aside` |
| `src/langres/core/registry.py`, `src/langres/_pretrained_artifact.py` | entries so that `load` finds the class and the Hub export names the base model and the extra |
| `src/langres/data/mining.py`, `src/langres/data/__init__.py` | `pairs_from_labels`, `value_pairs`; correct the docstring of `augment_by_attribute`, which wrongly calls itself the AnyMatch step |
| `src/langres/training/anymatch.py` | new: `anymatch_pairs` |
| `tests/core/matchers/test_sequence_classifier.py`, `tests/training/test_anymatch.py`, `tests/data/test_mining.py` | new and extended; a tiny random GPT-2, no download; `test_anymatch.py` holds the small version of step 1 |
| `tests/test_import_budget.py` | `import langres` must not load torch through the new names |
| `src/langres/training/__init__.py`, `.claude/rules/source-map.md`, `CHANGELOG.md` | describe the new files |

**PR 2: `fit(method=AnyMatch())`.** After PR 1, #284 (merged) and `fix/split-overshoot`
(section 7, trap 1).

| File | Change |
|---|---|
| `src/langres/core/fit.py` | `MatcherTrainer` |
| `src/langres/training/anymatch.py` | `AnyMatch` with `fit_matcher` |
| `src/langres/core/resolver.py` | the new first branch in `_fit_finetune`; `blocker="embedding"` in `from_schema`; the named text function |
| `src/langres/training/fit_report.py` | one sentence on `coverage` |
| `src/langres/_exports/_training.py` | export `AnyMatch` |
| `tests/core/test_resolver_fit_finetune.py`, `tests/training/test_anymatch.py` | extended; the existing QLoRA tests stay as they are and must pass |
| `docs/GETTING_STARTED.md`, `docs/TECHNICAL_OVERVIEW.md`, `CHANGELOG.md` | the first example, the coverage line, what a saved folder contains, a column with the answer |

**PR 3: the proof.** After PR 2 and the research seeds.

| File | Change |
|---|---|
| `examples/research/anymatch/reproduce.py` | step 1 exists; step 2 through the langres classes |
| `examples/research/anymatch/results/` | results and the generated comparison table |
| `examples/research/anymatch/PROTOCOL.md` | dated note |

Step 1 has been run for PR 1. ABT and AMGO are run while PR 2 is open, so a difference is
found before that is merged. No release announces AnyMatch before PR 3 has passed.

## 9. Not included

No command-line tool, no name in `matcher="..."`, no choice of optimiser, no weights between
datasets, no leave-one-dataset-out harness in `src/`.

## 10. Review

Changed after the review of 2026-12-23:

1. Datasets have names; sampling no longer depends on a class name.
2. `blocker="embedding"` in `from_schema` replaces the assignment to `.module` and covers the
   repair of `matcher="embedding"`.
3. Labels of one kind only are an error before training.
4. Early stopping with nothing to set aside: described, and rare now that pairs are set aside.
5. Pairs for early stopping are set aside before mining, sampling, flipping and value pairs.
6. `Resolver.fit` uses the pipeline's schema. Inference from dictionaries is described as it is.
7. The rule example has its own `type_name` and is tested in a fresh process.
8. The coverage line comes after saving, with the reason.
9. The environment of the comparison is described.
10. Step 1 starts from the original tables with shared ids and shuffled records.
11. The simulation follows the written rule. The earlier 29% was wrong: one target of a correct
    library is outside the lowest and highest of three seeds about half the time.
12. Rule B limits differing decisions per target; ids and labels must be equal.

Found while checking: `split=` can hold out almost all pairs (section 7, trap 1), and
`pairs_from_labels` moved out of `harvest.py`, which another branch is changing.
