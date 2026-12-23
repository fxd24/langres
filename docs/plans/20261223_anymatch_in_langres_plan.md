# AnyMatch in langres: train your own matcher on your own data

**Status: design, revised 2026-12-23. David chose option A (section 5). Nothing under `src/`
is built.** Names marked *new* do not exist yet. Claims marked ✔ were run; the outputs are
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
model = Resolver.from_schema(Product, matcher="embedding", threshold=0.5)
model.fit(records, pairs=labels, split=0.2, method=AnyMatch())         # new: AnyMatch
print(model.fit_report_.metrics)                                       # on the held-out 20%

model.save("my-anymatch")
model = Resolver.load("my-anymatch")
result = model.dedupe(new_records)
```

`fit` keeps the candidate search and replaces the scorer with the trained model. The code
above needs one small repair: a pipeline made with `matcher="embedding"` cannot be saved
today ✔, because its text function has no name. langres already has a named function for the
same purpose (`concat_comparable_fields`); with it the pipeline finds the same pairs, can be
saved ✔, and a reloaded one works on new records ✔.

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
matcher = AnyMatch().fit_matcher([                                     # new
    (products, product_labels),
    (customers, customer_labels),
])
places = Resolver.from_schema(Place, matcher="embedding", threshold=0.5)
places.module = matcher                                                # columns never seen
result = places.dedupe(place_records)
```

- **Schema.** Records can be dictionaries or instances of a schema. For dictionaries the
  schema is inferred from the keys, as `ERModel` does today (`normalize_records`). Instances
  bring their own class, and with it the order of the columns.
- **Comparisons.** Only the search for hard matches needs them. They are always computed
  inside, with `StringComparator.from_schema` on that schema. There is nothing to set.
- **Labels.** Each label must name two records of its own dataset. An unknown id is an error
  that gives the number and the first few ids. It is not dropped silently.
- **Different columns work** because the model reads values, never column names.

**If you already have candidates**, pass an `AlignedSplit` in place of a
`(records, labels)` pair. The two forms can be mixed:

```python
shop = align_pairs(my_candidates, product_labels).train                # exists
matcher = AnyMatch().fit_matcher([shop, (customers, customer_labels)])
```

### The parts

`fit_matcher` does exactly this:

```python
pairs = anymatch_pairs(sources, seed=0)                                # new: the recipe
matcher = SequenceClassifierMatcher("openai-community/gpt2")           # new: the model
matcher.fit(pairs.candidates, pairs.labels, seed=0)
```

## 2. Where candidates come from in `fit`

| | `AnyMatch` | `QLoRA` |
|---|---|---|
| Training pairs | built from the labelled ids; no search runs | pairs that the search proposes and that have a label, as today |
| A labelled match that the search would miss | is trained on | is lost, as today |
| `fit_report_.coverage` | `None`: not measured, because no search ran | the share of labelled matches that the search proposed, as today |
| `fit_report_.metrics` | quality of the matcher on **all** held-out labelled pairs | quality on the held-out pairs that the search proposed |

So the AnyMatch report says nothing about the search. The user gets that number with one line
that exists today, and the guide shows it next to the first example:

```python
align_pairs(model.candidates(records), labels).coverage
```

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
| `candidates_from_labels(records, labels)`: one candidate per label, in label order | `curation/harvest.py`, next to `align_pairs` | every method with `fit_matcher` |
| `value_pairs(...)`: pairs of single values per column name, balanced | `data/mining.py` | any training on text |
| `anymatch_pairs(sources, seed)`: the recipe with its numbers (400 + 800, 600) | `training/anymatch.py` | AnyMatch, and the same recipe with another model |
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

### Step 1: the same input, exactly. No GPU.

For all nine targets and seeds 1 to 3, the library must give:

- the same training texts and labels, in the same order. The reference is one sha256 per run in
  `results/text_hashes.json`, committed with this design; the files on the GPU box have the
  same hashes ✔. We may not commit the texts themselves, because three datasets have no licence.
- the same texts for the validation and test pairs (same file);
- the same token ids, the same batches in the first epoch and the same starting weights.

One difference is a failure. The research script needs 12 s to build one target ✔, so this is a
matter of minutes.

This is possible because labels passed in with their records give the research script's pairs
in the same order for all nine datasets ✔. One rule makes the sampling match: the research
script draws each dataset's sample from a generator seeded with the dataset's name, and the
library uses **the name of the schema class**. The test calls its schemas `ABT`, `AMGO` and so
on. For users this means that renaming a schema changes the sample, not its quality.

### Step 2: the same F1, within the spread between seeds. GPU.

Both sides use seed 1. The GPU does not promise identical sums, so F1 may differ slightly.

- **Spread.** For each target take the variance of the research F1 over seeds 1, 2 and 3. Then
  `s` = square root of the sum of the nine variances, divided by 9. This is how much the mean
  over nine targets moves by seed alone.
- **Pass:** the two means over nine targets differ by at most **2.83 × `s`** (2 × √2).
- **If that limit is above 2.0 points**, one seed proves too little: the paper's own ablations
  differ by 0.72 to 3.19 points. Then the library also runs seeds 2 and 3, the means over three
  seeds are compared, and the limit is 1.63 × `s` (2 × √(2/3)).
- **Per target:** the difference is reported. A target outside its own range of three seeds is
  examined and explained, but does not fail the test by itself.

*Why not a limit per target?* In a simulation ✔, a correct library that behaved like just another
seed would fail "all nine within the range of three seeds" 96% of the time. The rule above
wrongly fails 5% to 9% of the time. With the same seed the library should be closer than that.

**Cheap first check: ABT and AMGO**, about 45 minutes of GPU together (*estimate* from the
research runs). Every target trains for about as long, so the choice is about noise: these two
have 206 and 234 test matches, whereas BEER, FOZA and ITAM have 14, 22 and 27, where one
decision moves F1 by points. If either is outside its range of three seeds, we look for the
cause before the other seven run. In the worst case that happens to a correct library 29% of the
time per target ✔, so it is a reason to look, not a verdict. The other seven take longer (about 2.5 hours, *estimate*).

It runs on the same machine with the same versions of torch and transformers. langres has to be
installed in our folder there first. The three research seeds have to be finished; seed 3 is
last in the queue.

A small version stays in the normal test suite: step 1 on the datasets that ship with
langres, against the research script's functions, without a GPU and without a download.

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
def only_hard(sources, seed) -> AlignedSplit:
    chosen = []
    for s in sources:
        labelled = list(zip(s.candidates, s.labels, strict=True))
        hard = mine_misclassified_pairs(labelled, cap=200, seed=seed)
        chosen += hard + sample_negative_pairs(hard + [p for p in labelled if not p[1]], ratio=5)
    return AlignedSplit([c for c, _ in chosen], [y for _, y in chosen])

pairs = only_hard([shop, crm], seed=0)
matcher = SequenceClassifierMatcher("openai-community/gpt2")
matcher.fit(pairs.candidates, pairs.labels, seed=0)
```

**A rule added to the question.** Replaces one method of the matcher, `question`. The rule
belongs to the dataset, so it sits on the schema:

```python
class ProductByColour(Product):
    rule: ClassVar[str] = "Two colours of one product are different."

class ProductAnyColour(Product):
    rule: ClassVar[str] = "Two colours of one product are the same."

@register("rule_matcher")
class RuleMatcher(SequenceClassifierMatcher):
    def question(self, candidate):
        return f"{getattr(candidate.left, 'rule', '')} {super().question(candidate)}".strip()

pairs = anymatch_pairs([(strict_records, strict_labels), (loose_records, loose_labels)], seed=0)
matcher = RuleMatcher("openai-community/gpt2")
matcher.fit(pairs.candidates, pairs.labels, seed=0)
```

- One matcher learns from several rules, because each pair brings its own. That is the point:
  a rule that never changes during training teaches nothing.
- The records are instances of the two classes. Pairs of single values carry no rule.
- `@register` makes the matcher savable. To load it in a new process, the file with the class
  has to be imported first.

What these three need: the setting `base` and the method `question`. Nothing else was added.
An earlier draft had `exclude=` for columns that must not be read. It is gone: `id` is never
read, and any other column is left out of the schema.

**Later steps.** A small decision model such as Saif 2B can use `anymatch_pairs` unchanged, but
reads its probability from answer words, so its likely route is `QLoRA`. Not tested. Training on
disagreements between teachers would be another method with `fit_matcher`.

## 7. Traps

1. **Early stopping needs its own pairs.** Without `valid=`, the matcher sets aside a tenth of
   its training pairs, split by record. Flipped pairs and value pairs keep the ids of their
   records, so no copy of a set-aside pair is trained on. `anymatch_pairs` puts the number of the
   dataset in front of each id, so that equal ids in two datasets are not taken for one record.
   The pairs held out by `split=` are used for the report only.
2. **A column can contain the answer.** In Fodors-Zagats the column `class` is the label. Such a
   column must be left out of the schema; the guide says so.
3. **Saved size.** About 500 MB (*estimate*: 124 million weights of 4 bytes). The weights are
   copied into the saved folder.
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
| `src/langres/core/matchers/sequence_classifier.py` | new: matcher, text format, training loop |
| `src/langres/core/registry.py`, `src/langres/_pretrained_artifact.py` | one entry each, so that `load` finds the class and names the missing extra |
| `src/langres/curation/harvest.py` | `candidates_from_labels` |
| `src/langres/data/mining.py`, `src/langres/data/__init__.py` | `value_pairs`; correct the docstring of `augment_by_attribute`, which wrongly calls itself the AnyMatch step |
| `src/langres/training/anymatch.py` | new: `anymatch_pairs` |
| `tools/refactor_target_packages.json` | an entry for the new core module, if its check asks for one |
| `tests/core/matchers/test_sequence_classifier.py`, `tests/training/test_anymatch.py`, tests for `harvest` and `mining` | new and extended; a tiny random GPT-2, no download |
| `tests/examples/test_anymatch_reproduction.py` | new: small version of step 1 |
| `tests/test_import_budget.py` | `import langres` must not load torch through the new names |
| `.claude/rules/source-map.md`, `CHANGELOG.md` | describe the new files |

**PR 2: `fit(method=AnyMatch())`.** After PR 1 and `fix/finetune-save-and-empty-split`.

| File | Change |
|---|---|
| `src/langres/core/fit.py` | `MatcherTrainer` |
| `src/langres/training/anymatch.py` | `AnyMatch` with `fit_matcher` |
| `src/langres/core/resolver.py` | the new first branch in `_fit_finetune`; the named text function for `matcher="embedding"` |
| `src/langres/training/fit_report.py` | one sentence on `coverage` |
| `src/langres/_exports/_training.py` | export `AnyMatch` |
| `tests/core/test_resolver_fit_finetune.py`, `tests/training/test_anymatch.py` | extended; the existing QLoRA tests stay as they are and must pass |
| `docs/GETTING_STARTED.md`, `docs/TECHNICAL_OVERVIEW.md`, `CHANGELOG.md` | the first example, the coverage line, the two traps for users |

**PR 3: the proof.** After PR 2 and the research seeds.

| File | Change |
|---|---|
| `examples/research/anymatch/reproduce.py` | new: steps 1 and 2 through the langres classes |
| `examples/research/anymatch/results/` | results and the generated comparison table |
| `examples/research/anymatch/PROTOCOL.md` | dated note |

Step 1 is run in full while PR 1 is open, and ABT and AMGO while PR 2 is open, so a difference is
found before anything is merged. No release announces AnyMatch before PR 3 has passed.

## 9. Not included

No command-line tool, no name in `matcher="..."`, no choice of optimiser, no weights between
datasets, no leave-one-dataset-out harness in `src/`.
