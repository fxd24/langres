# Published results and what we measured

One page for every paper whose numbers we tried to reproduce: what the paper reports, what we got,
and what we learned. F1 is in percent unless a table says otherwise.

**Read the "What we did" column first.** Recomputing a table from the authors' saved answers tests
our metric code. Only training or running a model ourselves tests the method.

| Paper | What we did | Result | Status |
|---|---|---|---|
| [Peeters et al., *Entity Matching using LLMs*](https://arxiv.org/abs/2310.11244) | Scored their saved GPT-4 answers | 95.15, the same as the paper | Reproduced |
| The same | Asked GPT-4o and GPT-4o-mini again | GPT-4o 90.71 against 90.47, mini 92.09 against 90.95; 99.25% of the single answers agree | Reproduced |
| [Han et al., *Growing Clusters Lower the Bar*](https://arxiv.org/abs/2611.22485) | Replayed their linker from saved scores | 45,944 of 46,296 decisions agree, 0 differ, 352 undecidable from rounded scores | Reproduced, no model run |
| DeepBlocker and UniBlocker (blocking) | Rebuilt the candidate sets with our own embeddings | Same candidate counts; recall depends on gold pairs that we could not compare | Partly reproduced |
| GeoER and Omni (places) | Compared free methods with their printed numbers | Our best free method 92.6; theirs 94.0 and 94.5 (mean of eight sets) | Baseline only, their models were not run |
| [Zhang et al., *AnyMatch*](https://arxiv.org/abs/2409.04073) | Trained our own version (three seeds), the same recipe with langres (three seeds), and ran the authors' code (one seed) | 79.10, 78.13 and 79.30 against 81.96 (mean of nine sets) | Finished: mean not reached |

Details: [LLM matching](BENCHMARKS.md#4-replicate-a-published-llm-benchmark-offline),
[records that arrive one by one](BENCHMARKS.md#5-link-records-as-they-arrive),
[places](BENCHMARKS.md#6-match-places),
[blocking](research/20260728_external_reproduction.md).

## AnyMatch

A GPT-2 with 124M weights is trained on eight datasets and tested on the ninth, which it has never
seen. All F1 scores use the fixed cutoff 0.5. The protocol was fixed before any test score:
[`PROTOCOL.md`](https://github.com/fxd24/langres/blob/main/examples/research/anymatch/PROTOCOL.md).

| | ABT | AMGO | BEER | DBAC | DBGO | FOZA | ITAM | WAAM | WDC | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper | 86.05 | 55.08 | 96.55 | 93.61 | 90.59 | 100.00 | 90.91 | 61.51 | 63.31 | 81.96 |
| Our own version, mean of three seeds | 81.99 | 61.93 | 90.39 | 92.18 | 88.64 | 90.42 | 83.33 | 65.27 | 57.79 | 79.10 |
| Standard deviation over the seeds | 4.34 | 4.57 | 2.92 | 1.73 | 0.89 | 1.08 | 6.54 | 4.77 | 1.86 | 0.28 |
| The same recipe trained with langres, mean of three seeds | 82.02 | 60.96 | 87.22 | 92.56 | 87.77 | 94.32 | 76.70 | 61.90 | 59.68 | 78.13 |
| Standard deviation over the seeds | 2.41 | 1.70 | 0.48 | 0.17 | 1.94 | 2.30 | 1.53 | 3.46 | 0.54 | 0.41 |
| Authors' code, run by us, seed 42 | 79.03 | 53.13 | 90.32 | 93.96 | 87.50 | 95.65 | 81.36 | 67.06 | 65.70 | 79.30 |
| The authors' later study, mean of five seeds | 76.5 | 55.9 | 91.2 | 95.2 | 85.7 | 96.4 | 85.0 | 66.0 | 60.3 | 79.13 |

The mean hardly moves between seeds (79.34, 79.17, 78.80), so our seeds do not explain the gap of 2.9 points.
Whether the paper's number was a lucky run, we cannot tell. Single datasets do move a lot: Abt-Buy went from 79.5 to 87.0. **One run on one
dataset therefore says little.** The paper does not say how many seeds its numbers come from.

**The authors' own code does not reach the paper's mean either, in the one run we made** (79.30 against
81.96, finished 2026-12-25). Its mean is almost the same as ours. So our rewrite is probably not what
causes the gap. The two are still not the same matcher: ours is about 9 points better on AMGO, theirs
about 8 on WDC and 5 on FOZA.

**The authors' own later study gives the same answer.** The AnyMatch paper names no number of seeds or runs;
its code uses seed 42 by default. In [A Deep Dive Into Cross-Dataset Entity Matching](https://pure.uva.nl/ws/files/331179344/A_Deep_Dive_Into_Cross-Dataset_Entity_Matching_with_Large_and_Small_Language_Models.pdf)
(EDBT 2025, Table 3) the same group trained AnyMatch with GPT-2 again, with five
seeds. Over our nine datasets that table gives a mean of **79.13** (computed by us; they print 81.5 ± 1.4
for their eleven datasets). Two things differ from the first paper: they train on ten datasets instead of
eight, and they shuffle the columns with each seed. So four attempts, each a little different from the paper's setup, all
gave 78 to 79. We do not know how the 81.96 came about.

The best variant in the same table has a mean of 85.41 over our nine. It uses LLaMA 3.2 (1.3 billion weights) and
leaves out the selection of hard matches and the single-value pairs. Several things changed at once, so the
table does not show which one helped.

- **Three small test sets cause most of the gap of the authors' code.** Beer, FOZA and ITAM are short by 20 F1
  points together, of 24 net over all nine. In pairs: 3 mistakes against 1, 2 against 0, and 11 against 5 (the
  paper's mistakes are worked out from its F1).
- **Not separated:** the hard matches that we had to select again with their code, the software versions,
  and how the paper chose its run.
- **What we changed to fit 8 GB:** intermediate values are computed twice instead of kept, and an
  unused cache is off. The training method is the same.

**langres trains the same model as our research program** (2026-12-26). With the GPU set to repeatable
arithmetic, both programs were trained to the end on ITAM with seed 3: the saved weights are identical
byte for byte, and so are the answers to all 109 test pairs. ITAM with seed 3 had shown the largest gap.
This was checked in full for one dataset and one seed, and for the first 150 steps on ABT.

**Why the scores above still differ, even with the same seed.** In its normal mode the GPU does not
repeat its arithmetic exactly, and training enlarges the tiny differences. The same program run twice
with one seed has different weights from the second to sixth step on. On ITAM, seed 3 has given 90.0, 78.0 and
75.0. The mean gap over nine datasets is 0.98 points and comes mostly from ITAM (27 matches); without
it, it is 0.27. Relabelling the 27 pairs of runs at random gives a gap this large in 22% of cases.
langres is the lower one in each of the three seeds, so this test does not prove that the two are equal.

The limits we had fixed before the runs (means within 2.01 points) are also met, but we chose them
ourselves and they are loose. The identical weights are the evidence that counts.

### Claim by claim

One mean score is not the whole paper. These are its main claims and our verdicts:

| Claim in the paper | How we tested it | Verdict |
|---|---|---|
| 1. Mean F1 of 81.96 on nine unseen datasets | Our version, the authors' code, and langres | **Not reached**, neither in our runs (79.10 with our version, 78.13 with langres, 79.30 with the authors' code, one seed) nor in the authors' later study (79.13, five seeds) |
| 2. Second-best mean F1 of 14 methods, within 4.4 points of GPT-4 | Put our means into the paper's Table 2, with its scores for the other methods | **Weaker than claimed.** GPT-4 (86.36) is 7.1 to 8.2 points ahead of our runs. Among the methods with a complete mean they are still second, but only just: langres leads Jellyfish (77.83, which had seen some of the datasets) by 0.3 points, less than its spread between seeds. On the seven datasets that TableGPT (chat-davinci-002) reports, it is ahead of all our runs (83.9 against 80.2 to 81.7); the paper's AnyMatch (84.0) was just ahead of it |
| 3. Every design choice helps: changing one costs up to 9.04 points (another base model) or 3.19 (another part of the recipe) | Leave out one part at a time | **Not tested** |
| 4. 3,899 times cheaper than GPT-4 per 1,000 tokens | Repeat the calculation from the paper's speed and prices of mid-2024 | **The calculation is right** ($19.22 an hour, 693,999 tokens a second on four GPUs, doubled because that machine has eight, against $0.015). We did not measure the speed on their hardware |

"Not reached" is not "false": we made one run of the authors' code, the hard matches had to be selected
again, and the authors were not asked. Their own later study is the strongest sign that such results are usually nearer to 79.

### What we tried to get better numbers

- **A moving average of the weights during training does not help:** 78.43 against 80.31 for the normal
  weights of the same nine trainings (langres, seed 1, repeatable arithmetic). It makes the model steadier but
  loses its best epochs. The rule was fixed before the scores
  ([plan and result](https://github.com/fxd24/langres/blob/main/examples/research/anymatch/why/PLAN.md)).
- **The 80.31 is not our result.** It is one seed; the same seed gave 78.52 in normal mode. Our result
  is the mean of three seeds, 78.13.
- **Choosing the epoch on the other eight datasets works:** the chosen epoch is 3.2 points better than the
  average one (nine targets, one seed).
- **A stronger base model was not tried.** It is part of the best variant in the authors' later study (85.41).

### Our test data was not the same as theirs

The paper's simplest baseline, a text comparison without any training, shows whether two test sets
are the same. We ran the authors' own preparation code. We did not download their pickled test
samples and WDC files, because opening a pickle can run code; we rebuilt them from the public data:

| Text comparison | ABT | AMGO | BEER | DBAC | DBGO | FOZA | ITAM | WAAM | WDC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper | 32.19 | 36.43 | 29.55 | 73.94 | 60.10 | 22.00 | 51.28 | 27.98 | 28.46 |
| Authors' preparation, run by us | 32.19 | 36.43 | 29.55 | 73.94 | 60.10 | 22.00 | 51.28 | 27.98 | 32.52 |
| Our version | 3.70 | 39.60 | 29.55 | 73.94 | 59.44 | 21.78 | 51.28 | 29.02 | 13.98 |

Eight of nine now agree to two decimals. WDC differs from the paper, but the later study also
prints 32.5. We do not know why the paper's value is lower.

**So our higher scores on AMGO and WAAM are no proof of a better matcher.** On both, our model reads
more columns than theirs.

### What their code does differently

Read on 2026-12-24 at commit `4d49549`, after our seed 1 was scored. Which of these matter is not
measured yet.

| Topic | Authors' code | Our version |
|---|---|---|
| Columns left out | ABT description; AMGO manufacturer; WAAM category and brand; WDC keeps title and price in training and only the title in the test | none, except `class` in FOZA |
| `class` in FOZA, which gives the answer away | kept | left out |
| Label of a single-value pair | mostly from the values: equal or contained means "same", even if the records do not match | the label of the record pair |
| Size of the single-value set | at most 800 per column name | at most 600 |
| Earliest stop | after 22 epochs | after 6 epochs without improvement, from the start |
| Learning rate | falls linearly to zero over 50 epochs | constant |
| Gradient clipping | at 1.0 | none |
| Batch size | 64 | 32 |
| Validation | 2,000 random pairs, new ones each epoch | one fixed sample |
| Records longer than 350 tokens | the pair is dropped from training | each record is cut after 256 tokens |
| Finding hard matches | AutoGluon | random forest |

Their weights cannot be reproduced exactly: the script creates the new classification layer before it
sets the random seed. Their repository has no licence, so no line of it is in langres. We run it
from a separate copy, with `examples/research/anymatch/authors/`.

## How we finish a reproduction

Taken from the [ICML 2026 Open Reproductions](https://huggingface.co/ICML-2026-agent-repro/challenge),
where 1,221 people checked 2,226 papers with coding agents, and from
[what the organisers learned](https://github.com/huggingface/blog/blob/main/icml-2026-open-reproductions.md).

1. **List the claims first**, each with the test that could prove it wrong.
2. **One verdict per claim:** *verified*, *falsified*, *toy* (only tested at a smaller scale) or
   *inconclusive*. "Reproduced" for a whole paper hides too much.
3. **Suspect ourselves first.** Some of their "falsified" claims were mistakes in the reproduction,
   such as a time per batch compared with a time per item. Before we call a claim falsified, we run
   the authors' code and compare data, columns, units and cutoffs.
4. **Do not stop too early.** Several false "verified" verdicts came from runs that were too short to
   show the problem. For us that means several seeds and all datasets.
5. **Have the verdicts checked by someone who does not trust them:** a reviewer who gets the claims
   and the raw files, not our conclusion.
6. **Ask the authors before publishing** that something does not hold.
7. **Keep everything together:** code, commit, settings, logs, every answer, trained weights, and the
   time and hardware used. Someone else must be able to start from it.
8. **Start the write-up with the result**, then one section per claim, then the files. Failed attempts
   stay in.
