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
| [Zhang et al., *AnyMatch*](https://arxiv.org/abs/2409.04073) | Trained our own version from the paper | 79.10 against 81.96 (mean of nine sets and three seeds) | **In progress** |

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
| Our version from the paper, mean of three seeds | 81.99 | 61.93 | 90.39 | 92.18 | 88.64 | 90.42 | 83.33 | 65.27 | 57.79 | 79.10 |
| Standard deviation over the seeds | 4.34 | 4.57 | 2.92 | 1.73 | 0.89 | 1.08 | 6.54 | 4.77 | 1.86 | 0.28 |
| The same recipe trained with langres, seed 1 | 79.39 | 62.72 | | | | | | | | running |
| Authors' code, run by us | | | | | | | | | | not run yet |

The mean hardly moves between seeds (79.34, 79.17, 78.80), so the gap of 2.9 points to the paper is not
luck with the seed. Single datasets do move a lot: Abt-Buy went from 79.5 to 87.0. **One run on one
dataset therefore says little.** The paper does not say how many seeds its numbers come from.

langres passed its first check against our own research run: 79.39 against 79.49 on ABT and 62.72
against 65.40 on AMGO, both within the limits fixed before the run. Seven datasets are still open.

### Our test data was not the same as theirs

The paper's simplest baseline, a text comparison without any training, shows whether two test sets
are the same. We ran the authors' own preparation code on the public files:

| Text comparison | ABT | AMGO | BEER | DBAC | DBGO | FOZA | ITAM | WAAM | WDC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Paper | 32.19 | 36.43 | 29.55 | 73.94 | 60.10 | 22.00 | 51.28 | 27.98 | 28.46 |
| Authors' preparation, run by us | 32.19 | 36.43 | 29.55 | 73.94 | 60.10 | 22.00 | 51.28 | 27.98 | 32.52 |
| Our version | 3.70 | 39.60 | 29.55 | 73.94 | 59.44 | 21.78 | 51.28 | 29.02 | 13.98 |

Eight of nine now agree to two decimals. WDC does not, and we do not know why.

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
