# AnyMatch in langres: train your own matcher on your own data

**Status: proposal, 2026-12-23. Nothing under `src/` is built.** Names marked *new* do not
exist yet. The research runs in `examples/research/anymatch/` test whether the recipe works;
this proposal does not depend on their scores.

## 1. What a user writes

**Train on your own records and labelled pairs, save, load, use:**

```python
records = [{"id": "a1", "name": "Bose QC 35 II black", "price": "299"}, ...]
labels = [Correction(left_id="a1", right_id="b7", label=True), ...]   # or "corrections.jsonl"

model = Resolver.from_schema(Product, threshold=0.5)
model.fit(records, pairs=labels, split=0.2, method=AnyMatch())        # new: AnyMatch
print(model.fit_report_)                                              # quality on the held-out 20%
model.save("my-anymatch")

model = Resolver.load("my-anymatch")
result = model.dedupe(new_records)
```

**Train on several datasets with different columns, use it on new data without labels:**

```python
shop = align_pairs(Resolver.from_schema(Product).candidates(products), product_labels).train
crm = align_pairs(Resolver.from_schema(Customer).candidates(customers), customer_labels).train

matcher = AnyMatch().fit_matcher([shop, crm])                         # new
places = Resolver.from_schema(Place, matcher=matcher, threshold=0.5)  # columns never seen
places.save("general-anymatch")
result = places.dedupe(place_records)
```

This works across columns because the model reads values only, never column names. The one
rule is that both sides of a pair use the same schema, which langres already requires.

**Take the parts yourself** (the two calls above do exactly this):

```python
pairs = anymatch_pairs([shop, crm], seed=0)                           # new: the recipe
matcher = SequenceClassifierMatcher("openai-community/gpt2")          # new: the model
matcher.fit(pairs.candidates, pairs.labels)
```

## 2. What is reusable and what is AnyMatch

| Part | Where | Used by |
|---|---|---|
| **Reusable:** a matcher that trains and runs a yes/no classifier on the text of a pair | *new* `core/matchers/sequence_classifier.py` | AnyMatch, a Ditto-style BERT, any Hugging Face classifier |
| **Reusable:** pairs of single values | *new* function in `data/mining.py` | any training on text |
| **Reusable:** hard matches, 2:1 sampling, flip | `data/mining.py`, exists | everyone |
| **AnyMatch only:** which steps, in which order, with which numbers (1,200 / 600) | *new* `training/anymatch.py`: `anymatch_pairs` and the `AnyMatch` method | AnyMatch, later the same recipe with a decision model |

## 3. What exists and how far it carries

I ran the existing parts with a stub instead of a model to check the claims marked ✔
(`examples/research/anymatch/design_probe.py`, output in `results/design_probe.json`).

| Part | Decision | Why |
|---|---|---|
| `Resolver.fit(records, pairs=, split=, method=)` | use as it is | the call in section 1 needs no new argument |
| `Resolver._fit_finetune` | **change** | this is where `fit(method=)` stops, see below |
| `SupervisedFitMixin` | use as it is | `fit(candidates, labels)` fits. The matcher adds an optional `valid=` for early stopping; without it, it holds out a tenth of its own training pairs |
| `align_pairs`, `AlignedSplit` | use as they are ✔ | one `AlignedSplit` is one training dataset. Its candidates carry the comparisons that the miner needs |
| `finetune()` / `QLoRATrainer` | leave alone | it trains a chat model to answer in words: chat template, LoRA, prompt and completion. GPT-2 has no chat template |
| `mine_misclassified_pairs`, `sample_negative_pairs`, `flip_pairs` | use as they are ✔ | the research script already runs on them |
| `augment_by_attribute` | keep, **correct its docstring** | it calls itself the AnyMatch augmentation but blanks one field of a match. The paper trains on pairs of single values, matches and non-matches |
| `colval_serializer` | keep, add a second one | it writes column names and the `id`; the paper writes values only and `N/A` for a missing one |
| Save and load | use as they are ✔ | the matcher stores its weights through `SerializableState`, as the random forest does. The stub's state survived save and load. A matcher object is not tied to a schema, so it can be put into a pipeline with other columns |
| Component registry | `@register`, plus one entry each in `core/registry.py` and `_pretrained_artifact.py` | so that `load` finds the class in a fresh process and names the missing extra |
| Method registry, `langres.architectures` | not used | a matcher object is passed; there is no name to look up and no new topology |

**Where `fit(method=)` stops today.** `_fit_finetune` accepts only `QLoRA`, imports litellm
before it checks anything ✔, and always puts an `LLMMatcher` in the pipeline. It also hands
the trainer one flat list of pairs and no validation pairs.

**The change:** a fine-tuning method gets one function, `fit_matcher(sources) -> matcher`.
`_fit_finetune` aligns the labels, calls it, puts the result in the pipeline and grades it on
the held-out split. `QLoRA`'s own code moves behind the same function and behaves as before.

## 4. Options

### A. A trainable matcher, a recipe function, and a thin `AnyMatch` method (recommended)

As shown above. Two parts that work alone, and a method that calls them in order.

- **For:** covers one dataset, many datasets and use without labels with the same parts. It
  follows the decisions of 2026-07-14: one verb `fit`, settings in the constructor, miners as
  plain functions, no recipe object. The first two parts need no change to existing classes.
- **Against:** `_fit_finetune` is changed, so the QLoRA path needs its tests to stay green.
  `fit_matcher` is a second name next to `fit`.
- **Cost to undo:** low. All additions are new files and names. The handler change is
  internal. Once released, the saved format of the matcher is what has to be kept.

### B. Extend `finetune()` with a classifier trainer

The July record expected this route: a second trainer behind `finetune()`.

- **For:** no new idea for people who know `finetune()`; one place for training.
- **Against:** the trainer interface passes chat conversations and returns a model reference
  that `LLMMatcher` serves. A classifier has neither a chat nor words to answer, so both ends
  need a special case. The user must also pair the reference with the right matcher and text
  format by hand. It takes one list of pairs, so several datasets lose their boundaries, and
  the recipe works per dataset.
- **Cost to undo:** medium. It widens a public function.

### C. An `AnyMatch` architecture class

`AnyMatch().fit(...)`, then `.dedupe(...)`, next to `FuzzyString`.

- **For:** the shortest first example.
- **Against:** in langres an architecture is an order of steps. AnyMatch is a way to train one
  step and works with any blocker and clusterer. A class would fix those, and the general
  matcher and the decision-model version would each need another class.
- **Cost to undo:** high. Public class names end up in saved pipelines.

**Recommendation: A**, in two pull requests. First the matcher, the value-pair function, the
text format and `anymatch_pairs`: that already lets others train on their data in the
"parts" form. Then the `AnyMatch` method with the change to `_fit_finetune`.

## 5. Decisions and traps

1. **Labelled pairs that blocking does not propose are lost, and blocking all pairs is
   slow.** `fit` finds the labelled pairs by blocking all records. With the default all-pairs
   blocker, 800 records gave 319,600 pairs in about 8 seconds ✔, and the number grows with the square
   of the records. *Recommendation:* for fine-tuning, build candidates directly from the
   labelled ids. This also changes `QLoRA`, whose report would then need the blocker's
   coverage from a separate step. **To decide.**
2. **The held-out part can be empty.** The split keeps every record on one side. When the
   labels connect all records, nothing can be held out: with 780 labels over 40 records,
   `split=0.2` held out 0 pairs ✔. The matcher should then stop with a clear error instead of
   training without a validation set.
3. **Early stopping and the reported quality must not use the same pairs.** `split=` is kept
   for the report; the pairs for early stopping come out of the training part.
4. **A column can contain the answer.** In DeepMatcher's Fodors-Zagats the column `class` is
   the label. The matcher therefore takes `exclude=`, with `id` left out by default. The
   existing `colval` and `json` formats do write the `id`; whether to change that is a separate
   question, because it changes existing prompts.
5. **Saved size.** GPT-2 has about 124 million weights of 4 bytes, so about 500 MB. The weights are copied
   into the saved folder, so it can be moved. A QLoRA fit does not do this today: `fit` trains
   into a temporary folder and the saved pipeline only points there. Worth its own fix.
6. **Installation.** Training and use need `[semantic]` (torch, transformers); mining needs
   `[trained]`. No new dependency: the training loop is ours, from the research script.
7. **Licences.** Written from the paper. The authors' code has no licence and was not opened.
   We ship no trained weights with this; that would need a licence check of every dataset.

## 6. Does it serve the next steps?

| Next step | What it reuses | What is missing |
|---|---|---|
| Same recipe with a small decision model (Saif 2B) | `anymatch_pairs` unchanged; `fit_matcher` as the door | Saif reads its probability from answer words, not from a classifier layer. `QLoRA` trains exactly such words, so the likely route is `QLoRA` on `anymatch_pairs`. Whether Saif's own prompt layout fits through it is **not tested** |
| The matching rule as an input | the matcher's question becomes a setting, so one rule per model works | several rules in one training set. A candidate has no place for a rule today. I would add it with the rule dataset, not now |
| MERGED-style training | labels agreed by several teachers are ordinary pairs; a new rule continues from a saved model | learning from disagreements (DPO) is another method behind the same `fit_matcher` |

## 7. Not included

No command-line tool, no name in `matcher="..."`, no choice of optimiser, no mixing weights
between datasets, no leave-one-dataset-out harness in `src/`. The harness stays in
`examples/research/anymatch/` until a second experiment needs it.
