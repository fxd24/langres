# From a failure map to a general matcher

**Status: agreed on 2026-12-23.** Order: understand the failures, tune prompts, build a
dataset that covers what is left, then train and release a model. Nothing here is built unless it
says so.

**Where it stands on 2026-12-29:** step 1 is done. AnyMatch is built into langres and the study is
finished ([results](https://github.com/fxd24/langres/blob/main/docs/PUBLISHED_RESULTS.md#anymatch)). A larger model for it (1.3 billion weights) is not planned.
Steps 2 to 4 have not started, apart from the first tests reported below.

## The main finding: which differences matter

> **The models judge how alike two records look, but miss which differences matter.
> What "the same" means depends on the kind of data and on the user's purpose, and a
> matcher has to be told it or trained on it.**

**Evidence,** from untrained Glide 2B and Saif 2B on development pairs, about 250 wrong
pairs read by hand (first analyst: Claude Opus 5.6):

| Data | What the models miss |
|---|---|
| Software | An edition or a licence type makes another product: 79 of 98 wrong matches read |
| Products | Model, size, quantity, colour or brand does: 83 of 91 on Walmart-Amazon |
| Publications | The conference and the journal version of a paper are two publications |
| People | The opposite: a new first name or address does not make another person. 42 of 47 missed pairs have the same identity number |

So one plain question errs in opposite directions: too many matches for software and
products, too few for people.

**What this does not show yet**

- Part of the gap is only the cutoff. Choosing it per data type raised F1 on unseen pairs
  from 49.9 to 62.0 for software and from 87.0 to 98.4 for people (Glide 2B).
- Some labels are doubtful: in 14 of the 98 software pairs the two records look the same or
  cannot be told apart.
- Telling a model the rule helps only sometimes. On places, a longer question made it
  worse. A short rule per data type, written from one half of the pairs and judged on the
  other, changed the mean F1 over eight datasets by +3.8 for Saif 2B and by -1.2 for Glide
  2B, each with its own cutoff:

  | Rule minus plain question, F1 on unread pairs | Glide 2B | Saif 2B |
  |---|---:|---:|
  | Walmart-Amazon | +2.5 | **+17.8** (65.1 to 82.9) |
  | Abt-Buy | +0.5 | **+4.9** |
  | WDC computers | -3.3 | +4.2 |
  | Amazon-Google | -4.2 | +3.1 |
  | FEBRL people | +1.6 | **+3.7** |
  | Fodors-Zagats | +4.3 | -2.4 |
  | DBLP-ACM | -4.5 | **+4.1** |
  | DBLP-Scholar | **-6.7** | **-5.2** |

  Bold: the 95% interval leaves out 0. With 16 comparisons, one such interval alone is weak
  evidence. The rule for publications says that versions of a paper differ. DBLP-Scholar
  labels some extended versions and reports as the same paper, which may be why it lost: a
  rule has to fit the labels of the dataset, not only the data type.
- **Asking about each detail and applying the rule outside the model works for both models**
  (2026-12-24, `split_questions.py`). The model says for each detail whether the two records state
  a different one. The rule is a plain list of the details that count. Mean F1 over the eight
  datasets, on the check half, each way with its own cutoff:

  | | Glide 2B | Saif 2B |
  |---|---:|---:|
  | One plain question | 85.1 | 84.0 |
  | One question that contains the rule | 83.8 | 87.8 |
  | **Split questions, rule outside the model** | **87.6** | **88.3** |
  | Split questions, weights learned from labels | 89.7 | 89.3 |
  | Split minus plain, 95% interval | +2.6 [0.7, 4.5] | +4.3 [2.6, 5.9] |
  | Split minus rule in the question | +3.8 [1.9, 5.7] | +0.5 [-1.2, 2.3] |

  So for Saif it is as good as a rule in the question, and for Glide it is better. It costs
  one extra question per detail (three to six). It lost on DBLP-Scholar with Saif (-5.9), the
  dataset whose labels do not fit our rule for publications. The check half had been scored once
  before, for the test above. The learned version needs labelled pairs.
- **The 9B hardly needs the split questions** (2026-12-24, planned before any of its split answers
  existed). Saif 9B in 4 bits, same data, same criterion: one plain question 90.4, the rule in the
  question 90.1, split questions 90.8, with learned weights 91.3. Split minus plain is +0.5
  [-0.6, 1.5], so it is **not** an improvement by our criterion. It helped on Abt-Buy (89.0 to 94.4)
  and Amazon-Google (64.6 to 70.2) and cost F1 on DBLP-Scholar (89.1 to 85.3).
- Two small models and one analyst. The reasons have not been checked by a second reader.

**What follows for langres:** the rule for "the same" should be something that a user
states, next to the records, and not something hidden in a prompt, a threshold or the
labels. The dataset in step 3 carries a rule with every pair for this reason.

## What we know so far

Six models on the same 1,056 Abt-Buy pairs. All six were right on 954. At least two were
wrong on 57, which were read and sorted by hand:

| Reason | Pairs |
|---|---:|
| Same product in another colour or finish, wrongly matched | 25 |
| Same product described differently, missed | 13 |
| Listing too vague to decide | 9 |
| Similar but different product, wrongly matched | 8 |
| The label looks wrong or doubtful | 2 |

These pairs have been read, so they are development data now and no longer a blind test.

On Singapore places, untrained Glide 2B and Saif 2B reach a best validation F1 of 55 to 79,
against 87 to 89 on Abt-Buy. A longer question that explained the matching rule lowered it
by 4 to 22 points.

## Step 1: the failure map (done)

- Run the free models on products, software, publications, people and places. Read
  **validation pairs only**, so that the test sets stay unread.
- Give every mistake a reason. `profile_failure_mode(reasons=...)` counts the
  errors per reason, such as "the colour differs", in a table of its own.
- **Show it** (`failure_pairs(...).to_html()`): a page with each wrong pair side by side, the differing words marked, and
  filters by reason and model.
- **A strong model as analyst** (`to_analyst_prompt()` writes the text, langres sends nothing): give it the wrong pairs with an equal number of correct
  ones. It proposes reasons and a change to try. A proposal counts only after it wins on
  pairs that the analyst never saw.

## Step 2: tune the prompt before training

`fit()` already has three prompt methods: `Bootstrap`, `MIPRO` and `GEPA`. The last one
rewrites the instruction after looking at mistakes. They need a matcher that DSPy can
compile, so decision models such as Glide need a small search of their own.

Expect modest gains, and check them on enough pairs:

- MIPROv2 on OpenSanctions Pairs: Llama 3.1 8B from 94.05 to 95.94, almost nothing for the
  strongest models ([2603.11051](https://arxiv.org/abs/2603.11051)).
- On Abt-Buy, a prompt that looked good on a small sample lowered F1 from 0.948 to 0.914 on
  all pairs ([2608.18158](https://arxiv.org/abs/2608.18158)).

## Step 3: the dataset

- Real pairs from several data types, plus hard pairs aimed at the reasons in step 1.
- **Records plus a rule.** The same two records can be a match under "same model" and not
  under "same model and colour", so each example carries its rule.
- A licence check for each source before anything is released. GeoER has none, and
  OpenSanctions is CC BY-NC.
- New test sets, set aside before the training data is built.
- Candidates and what to check first: [Datasets we have and want](../DATASETS.md).

Closest work: MERGED ([2609.01913](https://arxiv.org/abs/2609.01913), Amazon) trains a 7B
image-and-text model with a written relation such as "exact" or "variant". It covers
products only, its data is not released, and it adapts to a second rule by training again
on about 10,000 samples. An open dataset over several data types would be new relative to
that paper; a full literature check is still to do.

## Step 4: training

Compare, with several seeds and rules written down first:

1. one general model on all data types;
2. one specialist per data type;
3. a general model tested on a data type that it never saw;
4. the general model plus a little data of the target type.

### AnyMatch (done)

[AnyMatch](https://arxiv.org/abs/2409.04073) trains GPT-2 (124M) on eight datasets and tests
on the ninth. The paper reports a mean F1 of 81.96, against 86.36 for GPT-4. We did not reach it: 78.13
with langres.

- **Training pairs, in `langres.data.mining`:** `mine_misclassified_pairs`, `sample_negative_pairs`,
  `augment_by_attribute`, `flip_pairs` and `denoise_pairs`.
- **The matcher:** `SequenceClassifierMatcher`, trained with `fit(method=AnyMatch())`. The test that holds one
  dataset out is research code in `examples/research/anymatch`.
- Its code has no licence, so none of it is copied.

The recipe is described in `docs/research/20260707_data_prep_hard_case_mining_survey.md`, §2.

### To try: AnyMatch as a decision model

The same recipe with two changes: start from a small decision model (Saif 2B is
Apache-2.0) instead of GPT-2, and put the matching rule in the input. The model returns a
probability and may answer "cannot tell". Compare it with AnyMatch itself, so that the
effect of the starting model and of the rule can be separated.

### To build: the MERGED recipe

What langres takes from [MERGED](https://arxiv.org/abs/2609.01913), in the order in which it
is useful here:

1. **The rule is an input.** A matcher receives the two records and a definition of "same".
2. **Several teachers.** Two or more models label each pair and give a reason. Where they
   agree, the pair is used for training.
3. **Disagreements are used too.** A judge model picks the better answer, and the pair
   trains the student by preference (DPO). In the paper this step raised PR-AUC from 86.81
   to 90.96 on the exact-match data.
4. **A new rule needs few examples:** continue from the trained model with about 10,000.

Teachers must have a licence that allows training on their answers. The paper's data is
private, so its numbers cannot be reproduced; we can only test the recipe on our data. Its
prompts are printed in its Appendix A.

## Later: images

None of the datasets in langres has images. They could settle colour and vague listings,
which are 34 of the 57 mistakes above, but only if the image shows the right variant.

- Glide 2B accepts images. Saif 2B is text only.
- PURE ([2611.22343](https://arxiv.org/abs/2611.22343)) asks about base product against
  colour or size variant, with images: 1,457 multiple-choice questions, in Chinese, marked
  MIT on Hugging Face. Good as a test, too small for training. On its base-level judgement
  task, removing the images lowered mean accuracy over ten models from 61.2 to 43.7. Finding
  the rule that applies at variant level was among the weakest skills.
- MERGED names a text-only comparison as future work, so it does not show what images add.

First experiment: the same pairs with and without images, before any training.

## Research directions: how a matcher learns what "the same" means

Noted on 2026-12-23 at David's request. **These are ideas. Those that we have already tried say so.**
Matching needs a definition of equivalence. Programming languages already struggle to define
equality for clean, typed values. Here the types are loose, values are wrong or missing, and
the definition depends on the purpose.

### Where the definition can come from

A user should not have to care how the matcher uses it. Three ways to give it:

1. **Say it:** one or two sentences, such as "another licence type is another product".
2. **Show it:** some labelled pairs, from which a strong model proposes the rule in plain
   words. The user reads, corrects and approves it.
3. **Pick it:** a ready definition, such as "same product, any colour".

The rule should be saved with the model, shown with its results, and tested on pairs that
did not produce it.

Inferring rules is known to work, with small gains so far.
[Steiner, Peeters and Bizer](https://arxiv.org/abs/2610.34626) let a strong model write 8 to
13 rules per dataset from labelled pairs. Perplexity's decision model gained about 0.9 points
of mean F1, with 200 pairs as good as 2,000. Our short rules changed it by +3.8 (Saif 2B)
and -1.2 (Glide 2B). First test: infer rules from the pairs with labels and compare them with
the ones written by hand, on new pairs.

### Where the definition can live

| Place | Idea | What is known |
|---|---|---|
| Prompt | State the rule next to the records | Works for some models only, see above |
| Training data | The same pair is "same" under one rule and "different" under another, so that the model has to read the rule | [MERGED](https://arxiv.org/abs/2609.01913) does this for product relations |
| Adapter | A small add-on (LoRA) per task on one shared model | Hugging Face reports large gains from adapters for one [agent harness](https://www.infoq.com/news/2026/12/huggingface-harness-adapters/) each, measured by itself; a merged one did worse than a dedicated one on one benchmark. We found no such study for entity matching |
| Written weights | A strong model edits the weights directly, without training ("weight-space programming") | [WeightCode](https://arxiv.org/abs/2611.25476) installed a grammar rule by changing 257 weights. [WeightBench](https://arxiv.org/abs/2611.18553) finds that frontier agents "cannot yet patch language models" |

### Questions to answer

- **Does the model read the rule?** Swap the rule and keep the pair: the answer has to flip.
  This test comes before all others, because a better F1 alone does not show it.
- **Which weights carry the rule?** Train one adapter per rule on the same base, then compare
  them. Do the colour rule and the licence rule use the same weights? Does an adapter for
  "ignore colour" help on data it never saw? For other language tasks,
  [about 0.01% of the weights](https://arxiv.org/abs/2302.06600) carried more than 95% of the
  gain from fine-tuning, and similar tasks overlapped more.
- **Can rules be added up?** Combine the adapters for two rules and test both. Merging can
  make them disturb each other.
- **One general model, or a base with adapters?** This is the general or specialist question
  of step 4, with adapters as a third option.
- **Can a rule be written into weights?** Try it on a tiny matcher first, such as one over
  the comparison scores of the fields, where every weight can be read.

### Compare good and less good models of the same recipe

David's idea of 2026-12-25. Our AnyMatch runs differ only in the seed, yet they differ by up to 13
points on a dataset they have not seen (iTunes-Amazon 76.9 to 90.0, Abt-Buy 79.5 to 87.0). What is
different in their weights, and can we use it to build one better model?

**Why it may work.** [Juneja et al.](https://arxiv.org/abs/2205.12411) compared text classifiers
that differ only in the seed. They fell into groups that behave differently on new kinds of data:
one looks at shared words only, another also uses the structure of the sentence. Models of one group
can be averaged, models of different groups cannot. That is close to our own finding: some models
see how alike two records look, others may see which differences matter. Whether matchers fall into
such groups is not known; a quick search found no such study for entity matching.

| Step | What we do | What it tells us |
|---|---|---|
| 1. Average | Take the middle of two or three models of one recipe ([model soups](https://arxiv.org/abs/2203.05482)) | Whether they are close enough to be combined. Costs nothing at run time |
| 2. Group | Average every pair of models; note which pairs break | Whether there are kinds of matchers, and whether one kind does better on new data |
| 3. Locate | Swap one block at a time between a good and a less good model | Which blocks carry the difference |
| 4. Improve | Move a model along the direction from less good to good; or train so that it lands in the good group | Whether the knowledge helps |

**Traps.**

- *Good* must be decided on other data than the final test. Choosing models or directions by the test
  score of a dataset and reporting that same score proves nothing. Choose on some unseen datasets,
  report on others.
- Two or three models per dataset show a difference but not a cause. Steps 2 to 4 need about ten
  models of one recipe with one held-out dataset (about half an hour each on our GPU).
- Small test sets are useless for this: on Beer one pair moves the F1 by about 3 points. Use the
  datasets with about 1,200 pairs.
- Compare with the simple alternative: asking all models and taking the mean answer. If the averaged
  model is not close to that, the ensemble or a distilled model is the better way.

Script for step 1: `examples/research/weight_space/average_two.py`. It needs `examples/research/anymatch`; the
scores per seed are there too.

**Step 1, first look (2026-12-25).** Two langres models per dataset, seeds 1 and 2, F1 in percent on
the unseen dataset at cutoff 0.5, computed on the CPU:

| Dataset | Model 1 | Model 2 | Average of the weights | Both asked, mean answer |
|---|---:|---:|---:|---:|
| Abt-Buy (1,206 pairs) | 81.37 | 84.13 | 78.06 | 84.80 |
| Amazon-Google (1,234) | 59.79 | 60.87 | 58.09 | 63.60 |
| Beer (91, too small to judge) | 90.32 | 84.85 | 87.50 | 90.32 |

- **The averaged model still works, but it is no better.** On Abt-Buy it is worse than both models
  (95% intervals from resampled test pairs: -3.3 [-6.7, -0.2] and -6.1 [-10.0, -2.3]); on
  Amazon-Google the difference is not clear.
- **Asking both is better than averaging the weights** on both larger datasets, by 6.7 [3.6, 10.3]
  and 5.5 [3.0, 8.0]. Against the better single model the gain is not clear (0.7 [-1.4, 2.9] and
  2.7 [-0.2, 6.0]). It needs two models at run time.
- **The models agree more in the first half than in the second.** The directions in which training
  moved them away from GPT-2 have a similarity of 0.21 to 0.28 in blocks 0 to 5 and 0.06 to 0.16 in
  blocks 6 to 11, on all three datasets. This says where they differ, not that it matters for F1.
- The two models disagree on 46 of 1,206 and 185 of 1,234 pairs.

Two models per dataset, one pair of seeds: enough to say that simple averaging is no free gain here,
not enough to find groups.

### Teach a model to follow a written rule

David's idea of 2026-12-24, in two parts: collect the rules that real matching tasks use, then
improve a model until it follows a rule that a user writes in plain text.

**Part 1: a catalogue of rules.** Go through many equivalence tasks (products, software, papers,
people, places, companies, medicines, chemistry) and write down what "the same" means in each. The
first draft has these kinds of rules. It is a proposal, to be corrected by what we find:

| Kind | Example |
|---|---|
| Must agree | Another capacity is another product |
| May differ | Another colour is still the same product |
| Only under a condition | Pack size counts for batteries, not for books |
| Tolerance | Up to 50 metres apart, or one year apart |
| Missing value | No version given: do not count it as different |
| Level | Same work, same edition, or same printed copy |
| Part and whole | A shop and the shopping centre it is in; one item and a pack of six |
| Change over time | A person moves, a company is renamed |
| Priority | An equal identity number outweighs a different name |

Useful questions: which kinds appear in many tasks, which belong to one task, and which can be read
from the labels? The catalogue would also give the dataset of step 3 its rules, and users their
ready-made definitions.

**Done on 2026-12-24:** [the catalogue](../research/20261224_equivalence_rules.md), 170 rules from 16
fields, most of them from official definitions. It adds five kinds to the draft above. Two results
change our plan. The **level** ("same work" or "same edition") should be tested first, because the
same pair then gets opposite answers. And DBLP-ACM and DBLP-Scholar follow opposite rules for the
conference and the journal version of a paper, so one rule for "publications" cannot fit both.

**Part 2: play with the rule and measure.** Our test so far covers the first two kinds, with one
detail at a time.

1. **Where models fail today.** Extend the swapped-rule test to every kind in the catalogue, to two
   rules at once, to exceptions, and to the same rule in other words. Add a rule about a detail that
   does not matter, to see whether the model only reacts to strict wording.
2. **What helps without training.** The wording, examples next to the rule, one question per detail,
   more loops or repeated layers.
3. **Training.** Show the same pair under several rules with different right answers, so that
   guessing from similarity no longer works. Labels follow from how the pair was made, not from
   another model's answers.
4. **The real test** is a rule the model has never seen: first a new detail, then a new kind of rule,
   then a new domain. Good results on trained rules only would show memory, not understanding.

**Starting point.** Rules followed on our swapped pairs: Saif 2B 81%, Saif 9B in 4 bits 94%, with
capacity the weakest detail (46% and 75%). A first goal: bring the 2B to the level of the 9B, without
losing F1 on the eight real datasets. **What it has to beat:** asking about each detail and applying
the rule outside the model, which already works but costs three to six extra questions and cannot
express every kind of rule in the table.

### Three neighbouring directions

- **Levels instead of yes or no.** Say how two records relate ("same product, other colour")
  and let the user's rule decide. One model could then serve many purposes, and the levels
  give the swapped-rule labels for free.
- **Chemistry as a test bed.** Compounds can share a skeleton but differ in salt, isotope or
  mirror form. [UniChem](https://doi.org/10.1186/s13321-014-0043-5) already lets users "define
  their own level of molecular equivalence". The levels follow from the structure, so labels
  are cheap and exact. Biology has levels too: UniRef groups proteins at several degrees of
  similarity.
- **Connections between records.** Shared co-authors or neighbouring places. Give the boosted
  trees such features first, and build a graph neural network only if they help. On connected
  data [GraphER](https://arxiv.org/abs/2410.04783) reports a mean F1 of 95.4 against 81.9 for
  the best plain language model, but another graph model reached only 63.9.

### Suggested order

1. Swapped-rule test on the models we have (done for two kinds of rules).
2. The catalogue of rules, then the swapped-rule test for every kind in it.
3. Levels in the dataset design (step 3).
4. Inferred against handwritten rules.
5. Train a small model to follow written rules, tested on rules it has never seen.
6. One adapter per rule, then compare their weights.
7. Weight writing on a tiny matcher.

## Research direction: model size and quantization

Added on 2026-12-23 at David's request, as part of the research. Quantization stores the
weights of a model with fewer bits, so it needs less memory.

**What we know**

- Inside one family, bigger was better. Glide on 1,056 Abt-Buy pairs, cutoff 0.5: 0.4B
  F1 74.7 (0.9 GB of GPU memory), 0.8B 76.7 (2.0 GB), 2B 88.8 (4.6 GB).
- Across families, size alone does not decide. GPT-4o-mini scored 92.9 and GPT-4o 90.9 on the
  same pairs, no difference shown. AnyMatch has 0.124B parameters and reports a mean F1 of 82.0
  against 86.4 for GPT-4, because it was trained for matching.
- We have no usable number for quantization. lg-decision 4B in 8 bits scored 69.5, but
  changing one software library also moved its answers.
- A first search found no study of entity matching that compares the same model with and
  without quantization. That is not proof that none exists.

**First trial (2026-12-24), 400 Abt-Buy pairs with 57 matches.** A hint and not a result: the
sample is small and the pairs were used before. Saif, cutoff 0.5:

| Model | F1 | Decisions changed against full | Peak GPU memory |
|---|---|---|---|
| 2B full | 87.6 | | 4.4 GB |
| 2B 4-bit | 89.4 | 4 | 2.1 GB |
| 9B full | 94.9 | | 18.5 GB |
| 9B 8-bit | 94.8 | 2 | 11.7 GB |
| 9B 4-bit | 94.9 | 0 | 8.6 GB |
| 9B 4-bit, lean | 94.9 | 0 | 4.5 GB (6.0 GB while loading) |
| 27B 4-bit | 88.4 | not measured | 19.6 GB |

- 9B minus 2B, both full: +7.2 F1, 95% interval 2.5 to 13.0.
- "Lean" keeps the input word table in main memory and only the answer rows of the output table.
  With it the 9B runs on an RTX 3070 with 8 GB, at 95 ms per pair (2B full: 24 ms). It saved
  nothing for the 2B, where both tables are one; the reason is not understood.
- 27B found every match but accepted 15 wrong pairs. Its best cutoff on these pairs was 0.84.

**Full test (2026-12-24), eight datasets.** Criteria fixed before the run (`full_test.py`). Mean
weighted F1 on the check half, each model with its own cutoff per dataset:

| Saif | Mean F1 | Minus 2B full, 95% interval | Swapped rules followed |
|---|---:|---:|---:|
| 2B full | 84.0 | | 81.2% |
| 2B 4-bit | 84.2 | +0.2 [-0.9, 1.2] | 84.7% |
| **9B 4-bit, lean** | **90.4** | **+6.3 [4.6, 8.1]** | **93.7%** |

- **Bigger is better here**, also without Abt-Buy (+5.9 [4.1, 7.9]). Largest gain:
  Walmart-Amazon, 65.1 to 89.0. The exception is DBLP-Scholar, 93.0 to 89.1.
- **4 bits cost nothing measurable at 2B.** It passes our limit of one point only just. At 9B we
  have no comparison on the eight datasets, only the 400 pairs above.
- **Rules:** capacity is still the weakest detail (46% at 2B, 75% at 9B).
- Cost: about five times the computing time of the 2B, and up to 6.7 GB of GPU memory.

Code, runs and answers: `examples/research/size_quantization/`.

**Questions**

1. **What do we lose?** The same model in full precision, 8 bits and 4 bits: F1 with its own
   cutoff, how many decisions change at a fixed cutoff, calibration, memory, speed.
2. **What do we gain?** In the same 8 GB: a larger model in 4 bits against a 2B model in full
   precision. This is the question that matters for users.
3. **Do hard details suffer first?** Use the swapped-rule pairs: does a quantized model still
   notice a changed colour or capacity?
4. **Our own matcher.** Train in full precision, quantize afterwards, and measure on a laptop.

Score the original twice with other batches first. Answers that already change between two
such runs are noise and not an effect of quantization.

**In langres.** Fine-tuning already uses 4 bits through transformers and bitsandbytes
(`QLoRA.load_in_4bit`), but no matcher can be loaded that way. Direction: one plain option,
such as `quantization="4bit"`, handled by transformers, saved with the model and recorded in the
measurements. Build it after question 1, so that the default rests on numbers. Not every method
runs on every device, so an unsupported combination has to fail with a clear message instead
of silently using full precision.

## Research direction: looped transformers

Added on 2026-12-24 at David's request, as something to try later. A looped transformer runs the
same layers several times instead of having more layers. It gets more computing steps from the
same number of weights.

**Why it could suit matching**

- The [Ouro paper](https://arxiv.org/abs/2510.25741) (1.4B and 2.6B parameters) reports that loops
  do not add knowledge but help to combine facts in several steps. Our failure map points the same
  way: models see how alike two records look, and miss which difference matters. Applying a rule
  takes several steps: find the detail, compare it, ask the rule.
- Fewer weights need less memory. Every loop still costs time.
- The number of loops could follow the difficulty: one for a clear pair, more for an unclear one.
  That is a cascade inside one model.

**What we could use:** [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) and
[Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B), open weights under Apache-2.0. Both run
their own model code, which has to be read before it is run. Whether they fit on 8 GB has not
been tried.

**Known problems**

- [A follow-up paper](https://arxiv.org/abs/2605.26733) reports that quality often peaks at some
  number of loops and then drops sharply, above all in Ouro.
- A first search found no test on entity matching, classification or reranking. That is not proof
  that none exists.

**Questions, cheapest first**

1. **Do more loops help on the swapped-rule pairs?** Take one open looped model without training
   and change only the number of loops. If more loops do not raise the share of followed rules,
   the main idea is wrong for this model.
2. **Do they help on hard pairs only?** Compare clear and unclear pairs of the failure map.
3. **Trained for matching:** the AnyMatch recipe with a looped model and with an ordinary one of
   the same number of weights, and one of the same computing time. Without the second comparison a
   gain could simply come from more computing.

Question 3 was to follow the AnyMatch study, because it uses the same recipe. It has not been started.

**Result of questions 1 and 2 (2026-12-24, `loops.py`): not a success by our criterion.** It asked
for a rise from one to four loops in both rule scores, and only one rose.

| Ouro-1.4B, untrained for matching | 1 loop | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Reacts to "may differ" against "matters" (AUC) | 0.995 | 0.961 | 0.976 | 0.950 | 0.931 | 0.928 |
| Same, against an equally strict rule about another detail | 0.562 | 0.671 | 0.640 | 0.672 | 0.661 | 0.644 |
| Matching, mean AUC of eight datasets | 0.630 | 0.881 | 0.942 | 0.936 | 0.927 | 0.923 |

- After one loop the model mostly reacts to strict wording. From the second loop on it looks more at
  which detail the rule names: +0.110 [0.091, 0.131] from one to four loops. That is still weak.
- Matching itself gets much better up to the third loop and then slightly worse. The model was
  trained to answer after several loops, so a poor first loop is no proof that looping beats depth.
- Hard pairs did not gain more than easy ones: +0.29 against +0.31 from one to four loops.
- Qwen3.5-2B-Base, an ordinary model with more weights, reaches 0.945 on matching but does not
  follow the rules with this prompt (0.531 and 0.428). One prompt, not tuned, for both.

### Which layers decide, and can an ordinary model loop over them?

David's idea of 2026-12-24. Two steps, both without training
(`examples/research/looped/repeat_layers.py`, first on Saif 2B):

1. **Trace.** Judge the same pair under opposite rules and copy the internal state of one run into
   the other, layer by layer. The layer from which the answer follows the copy is where the
   decision has been made. Do the same in the looped model, for every loop, if it can do the task
   at all, and compare: do later loops repeat the same work or do new work?
2. **Repeat.** Run a block of layers of the ordinary model twice and measure whether it matches
   better.

Others have done this for reasoning tasks, with modest gains:
[re-applying a range of layers](https://arxiv.org/abs/2602.14759),
[a training-free loop around existing models](https://arxiv.org/abs/2605.23872), and
[CircuitProbe](https://arxiv.org/abs/2604.00716), which reports that repeating layers helps models
under 3B and harms those of 7B and more. We found nothing on matching. For Ouro,
[a study of two-step lookups](https://arxiv.org/abs/2610.34639) reports that later loops redirect
the search instead of repeating the first one. We know these papers from search summaries and have
not read them in full.

**Results (2026-12-24), Saif 2B.**

*Trace.* Up to layer 13 of 24, copying the state of the last word moves almost nothing of the answer
(1% or less). Then it moves in jumps: 14% at layer 16, 47% at layer 20, 61% at layer 23 and, by
construction, 100% at layer 24. Layers 4, 8, 12, 16, 20 and 24 are the only ones with full attention
over the text. This shows when the last word receives the decision. It does not show where the model
works it out, and the early layers may well do that in the states of the other words.

*Repeat.* The best of 85 blocks was **layers 1 to 8, run twice**: mean AUC 0.985 against 0.979 on the
pairs used for choosing. On the check half, the mean F1 over the eight datasets rose from 84.0 to
**86.5: +2.4 [0.5, 4.2]**, which meets the criterion fixed before the run. No training, no extra
weights, a third more layers to compute.

- Most of it comes from Abt-Buy (+8.4), FEBRL people (+4.8) and Amazon-Google (+3.6). DBLP-Scholar
  lost 1.2.
- It is one model and one winner, and the interval nearly reaches 0. Repeat it on another model
  before relying on it.
- For comparison: split questions gave +4.3 and the 9B +6.3 on the same data.

*Rules* (`repeat_rules.py`, description only). With the repeated layers, Saif 2B follows the swapped
rules on **92.5%** of the pairs instead of 81.2% (+11.3 [8.7, 13.8]); the 9B in 4 bits reaches 93.7%.
Capacity rose from 46% to 86%. Unchanged copies and other records are still told apart (100% and
98%). Most of the gain comes from "this may differ" pairs, which are now called the same (84% to
97%). The measure without a cutoff was already high and rose only from 98.7 to 99.6, so on these easy
pairs the repeated layers mainly put the scores on the right side of 0.5.

If the gain holds, the next steps are to combine it with split questions, to try the 9B, and to train
an adapter only for the repeated layers.
