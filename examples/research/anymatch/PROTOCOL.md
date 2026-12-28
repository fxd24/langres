# AnyMatch on langres: protocol

Written and committed before any test score was computed. Later changes are listed at the
end with their date and reason; nothing above that list is edited after the first test score.

Paper: Zhang et al., *AnyMatch*, [arXiv 2409.04073](https://arxiv.org/abs/2409.04073) v1. The
authors' repository has no licence. It was not opened for this work: the code here follows
the paper and the notes in `docs/research/20260707_data_prep_hard_case_mining_survey.md`, §2.

## Question

Does GPT-2 (124M), fine-tuned on eight entity matching datasets, reach the paper's F1 on the
ninth, and which part of the recipe carries the result?

## Datasets

Pairs are `matches / all pairs`. "Paper" is the size in its Table 1.

| Key | Source | Train | Valid | Test used | Paper |
|---|---|---|---|---|---:|
| ABT | langres `abt_buy` | 616/5743 | 206/1916 | 206/1206 sample | 8,865 |
| AMGO | langres `amazon_google` | 699/6874 | 234/2293 | 234/1234 sample | 11,460 |
| BEER | DeepMatcher download | 40/268 | 14/91 | 14/91 all | 450 |
| DBAC | langres `dblp_acm` | 1332/7417 | 444/2473 | 250/1250 sample | 12,363 |
| DBGO | langres `dblp_scholar` | 3207/17223 | 1070/5742 | 250/1250 sample | 28,707 |
| FOZA | DeepMatcher download | 66/567 | 22/190 | 22/189 all | 946 |
| ITAM | DeepMatcher download | 78/321 | 27/109 | 27/109 all | 539 |
| WAAM | langres `walmart_amazon` | 576/6144 | 193/2049 | 193/1193 sample | 10,242 |
| WDC | WDC Products download | 500/2500 | 500/2500 | 250/1239 sample | 6,239 |

- Every size agrees with the paper. For ABT and WDC it is train + valid + the sampled test
  (5743 + 1916 + 1206 and 2500 + 2500 + 1239); for the others it is the full dataset.
- **WDC is not langres's `wdc_computers`.** It is WDC Products, 80% corner cases, small
  training set, test set with seen products.
- BEER, ITAM and FOZA come from the DeepMatcher page of the University of Wisconsin. The
  page states no licence, so the files are downloaded to a cache and never committed. langres
  ships Fodors-Zagats with a match list but without these splits. WDC Products is downloaded
  from the University of Mannheim and not committed either.

### Test sets

The paper uses the samples of MatchGPT: at most 250 matches and 1,000 non-matches.

- ABT, AMGO, DBAC, DBGO, WAAM: `langres.data.peeters.regenerate_sample_rows` rebuilds them
  from our own files. For DBAC, DBGO and WAAM, all 1250, 1250 and 1193 rows line up with
  MatchGPT's published prompts; langres had verified ABT and AMGO before.
- WDC: the sample follows no rule that we could reproduce, so its pairs are found by
  comparing the WDC Products test file with MatchGPT's published prompts. All 1,239 prompts
  match exactly one pair, 250 of them matches. The prompts are read from a cache, not committed.
- BEER, FOZA, ITAM: the full test split.

All nine F1 scores are therefore on the pairs that the paper names. For the six sampled sets
the F1 on the **full** test split is reported as well; it is not comparable with the paper,
because the share of matches differs.

### A column that gives the answer away

FOZA has a column `class`. It is equal on both sides for every match and for no
non-match, in train, valid and test. It is the label under another name. **Our main result
leaves it out**, in training and in testing. FOZA is also scored with the column shown at
test time, as a separate row. The paper does not say whether it kept the column.

## Recipe

For each target, the other eight datasets supply everything. The target's train and valid
pairs are not read for its runs, and no cutoff is fitted: a pair is a match when the
probability is at least 0.5.

1. **Record pairs**, per dataset, from its train split (`n_r` = 1,200). A dataset with fewer
   pairs is used whole. Otherwise 400 matches: those that a classifier gets wrong come first,
   filled up with matches that it gets right; then 800 random non-matches.
2. **Flip**: every record pair also in the other order.
3. **Attribute pairs**: for each column name, the values of both sides from all eight train
   splits, with the label of the record pair; as many matches as non-matches, at most 600 per
   column name (`n_a`).
4. **Text**: `Record A is <p>COL v1 , COL v2 </p>. Record B is <p>...</p>. Given the
   attributes of the two records, are they the same?` A missing value is `N/A`.
5. **Model**: `GPT2ForSequenceClassification`, two classes, all weights trained. Learning
   rate 2e-5, weight decay 0.01, at most 50 epochs, stop after 6 epochs without a better
   validation F1, keep the best epoch.
6. **Validation F1**: over the pooled valid pairs of the eight transfer datasets, each
   reduced to at most 250 matches and 1,000 non-matches with a fixed seed.

## Deviations and choices where the paper is silent

| Topic | Paper | Here |
|---|---|---|
| Classifier that finds hard matches | AutoGluon | random forest on string similarities, out of fold (`mine_misclassified_pairs`) |
| Optimiser | "Adam" with weight decay | AdamW |
| Batch size | largest that fits in the GPU | 32 |
| Long records | not stated | each record is cut after 256 tokens |
| `<p>` | not stated whether a special token | plain text |
| Attribute pairs with a missing value | not stated | left out if either side is empty |
| `class` in FOZA | not stated | left out, see above |
| Validation data | "held-out validation data" | see point 6 |
| Precision | not stated | bfloat16 autocast |
| Seeds | not stated | see below |

`langres.data.mining.augment_by_attribute` is not used. It blanks one attribute of a matching
pair, whereas the paper trains on pairs of single attribute values, matches and non-matches.

## Runs

In this order, as far as the shared GPU allows. A seed sets the sampling, the new
classification layer, the batch order and dropout.

1. `full`, all nine targets, seed 1; then seed 2.
2. One part removed, all nine targets, seed 1: `no_mining` (400 random matches), `no_attr`
   (no attribute pairs), `no_flip`.
3. `no_overlap`: drop from training every dataset that shares records with the target. Rule:
   at least 5% of the target's test records have the same title or name, in lower case and
   without punctuation, as a record in the other dataset's train or valid pairs. Only the
   targets for which a dataset is dropped are run again.
4. `full`, seed 3; then the ablations with seed 2.

An ablation is called an effect only if the mean over the nine targets moves by more than the
largest difference between two `full` seeds. With so few seeds this is a rough guard, not a
significance test. The paper's own ablation differences are 0.72 to 3.19 points.

**Data check.** The paper's `StringSim` baseline has nothing to train: values joined with a
comma, `difflib` ratio above 0.5. It is computed on our test sets to see whether they are the
paper's, for FOZA with and without `class`.

Only aggregate test metrics are printed. No test pair is read by a person or a model that
takes part in this work, other than the matcher itself.

## Changes after this file was committed

- 2026-12-23, before any test score: the samples are drawn by `matchgpt_sample` in `data.py`,
  not by `langres.data.peeters`, because importing that module loads litellm, which reads
  `.env` files. The rule is the same; a test compares it with langres's committed ABT and AMGO
  samples.
- 2026-12-23, result of the data check, before any trained model was scored
  (`results/checks.json`): BEER, DBAC and ITAM give the paper's StringSim F1 to two decimals.
  FOZA does so only **with** the column `class`. ABT, AMGO, DBGO, WAAM and WDC do not. A likely
  reason is that the paper used other columns, or wrote the values differently; which is not
  known. The agent that ran this work tried to find out by scoring StringSim with many column
  choices on the test pairs of these five datasets. The permission check of its session
  refused the command, it did not run, and no result of it exists. Our columns stay as
  written above, so for these five our inputs may differ from the paper's.
- 2026-12-23, result of the overlap rule: DBAC and DBGO share records with each other, no
  other pair of datasets reaches 5%. `no_overlap` therefore means those two targets.
- 2026-12-23, before any test score: a batch of 32 long pairs does not fit in 8 GB, so such a
  batch is computed in parts whose gradients are added up. The optimiser step still sees 32
  pairs. The runs are listed in `runs.txt`, in the order in which they are started; the
  `no_overlap` runs come before the ablations because there are only two of them.
- 2026-12-23, after `full__ABT__s1` had finished, its test score not looked at: AMGO and BEER
  (seed 1) ran out of GPU memory three times each, always in the validation pass after the
  first epoch, where 128 long pairs were computed at once. Evaluation batches are now also cut
  by padded tokens. Training steps are computed exactly as before, so ABT is kept; its
  probabilities can differ from the new code by rounding only. The peak on the longest batches
  of all nine datasets (`memory_check.py`) is 5,227 MiB. The queue now stops at the first
  failure and says why; before, it skipped a run after three failures. AMGO, BEER and the
  interrupted DBAC run had saved no checkpoint and start from the beginning.
- 2026-12-23, 22:08, before any test score of a trained model was read: `full`, seed 1, had finished
  for ABT and AMGO; their result files were not opened. The rule by which the langres classes will
  be compared with these runs is fixed in
  `docs/plans/20261223_anymatch_in_langres_plan.md`, section 4, and simulated in
  `results/tolerance_check.json`.
- 2026-12-23, 23:05, no test score read: the environment for the comparison with langres was built
  on the GPU box. The hard matches chosen there differ slightly from those chosen on the laptop
  (`results/platform_check.json`), so the library's training pairs will be built on the laptop, as
  the research texts were. The acceptance rule does not change.
- 2026-12-24, 01:56, no test score of a trained model read, neither of the research runs nor of langres:
  the comparison with langres is ready. `library_build.py` records what
  `AnyMatch().fit_matcher(...)` hands to the classifier, `library_run.py` trains with it on the
  GPU box and scores the test pairs after saving and loading the pipeline, `compare.py` applies
  the rule of the plan, section 4, unchanged. Two details that the plan left open: both rules
  use the test pairs of the paper (`paper_test`), and `s` uses the variance with n - 1, as in
  `tolerance_check.py`. langres has no checkpoints, so one run keeps the GPU until it is done.
- 2026-12-24, 01:57, `full`, seed 1, trained for eight of nine targets, no test score read: `full`, seed 3,
  moves ahead of `no_overlap` and the ablations, because the comparison with langres needs three
  research seeds. Only the order changes: the same 56 runs, settings and code. The old list is
  `runs.txt`, the new one `runs_seed3_first.txt`. The queue is stopped between two runs, after
  WDC, seed 1. `chain.sh` then runs the research seeds, langres on ABT and AMGO, and only if
  that first check passes langres on the other seven targets, and after that the rest.
- 2026-12-24, 10:29: the test scores of `full`, seed 1, were read for the first time, all nine
  together (`results/TABLES.md`). One seed out of three. Seed 2 and a part of seed 3 had finished
  and were not read. No setting, limit or code changes after this.
- 2026-12-24, 17:56: research seeds 2 and 3 were read after the first check, which passed (ABT and
  AMGO, rule B). The spread of the three seeds makes the limit for one seed larger than 2.0
  points, so by the rule langres also runs seeds 2 and 3 (`seeds23.sh`, directly after seed 1).
  `no_overlap` and the ablations are on hold until it is decided which of them are worth
  running. From `full__DBGO__s1` of langres on, every run keeps its weights.
- 2026-12-26, 10:10: all 27 langres runs had finished (05:00) and seeds 2 and 3 were read together. By the
  rule fixed on 2026-12-23, **langres is accepted**: all nine targets are within their limits, and the
  means of three seeds differ by -0.98 points (langres 78.13, research 79.10; allowed 2.01). langres
  is lower in each of the three seeds. The rule allows that; it does not show that the two are equal.
- 2026-12-26, correction: the text above says the authors' repository "was not opened for this work". This is
  true for the code here, but the notes of July that it follows were partly taken from the
  authors' code (their section 2 says so). So this is not a reproduction from the paper alone.
- 2026-12-29: **the study is closed.** `no_overlap` and the ablations were not run, so the second half of the
  question above (which part of the recipe carries the result) stays unanswered. The limits of the
  comparison were chosen by us and are loose; the stronger evidence is `why/PLAN.md`, result 1.
