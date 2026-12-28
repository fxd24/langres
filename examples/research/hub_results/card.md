---
pretty_name: langres entity matching results
tags:
- entity-resolution
- entity-matching
- record-linkage
- benchmark-results
configs:
{configs}
---

# langres: entity matching results

Results of the research behind [langres](https://github.com/fxd24/langres), an open source Python
library for entity resolution. The main finding: **models see how alike two records look, but not
which differences matter.** What counts as "the same" depends on the task and has to be stated.

## F1 on eight benchmarks

{table}

**How to read this.** These numbers cannot be compared with published ones. We drew our own sample
of up to 1,500 pairs per benchmark, half of it to choose cutoffs and half to test. F1 is weighted back
to the share of matches in the full benchmark. Every model has its own cutoff per dataset, so none of
this is a pure zero-shot result, and "learned weights" uses labels as well. The means are
taken from the rounded values, so they can differ by 0.1 from our reports.

Saif is [GyrTech's Saif](https://huggingface.co/GyrTech) and Glide is
[Fastino's Glide](https://huggingface.co/collections/fastino/glide). We trained neither of them.

## Files

| File | Content |
|---|---|
| `f1_by_method.csv` | The table above, one row per model, method and dataset |
| `pair_scores.csv` | Our score for every pair, by record id, with the benchmark's label |
| `rule_following.csv` | Does Saif 2B follow a rule? Unchanged, and with layers 1 to 8 run twice |
| `looped_model.csv` | The same question for the looped model Ouro-1.4B, after 1 to 6 loops |
| `rules.jsonl` | 170 rules from 16 fields for when two records are the same, with sources and a few quoted words of each |

## Limits

- The records themselves are **not** included, because several benchmarks do not allow passing them
  on. The ids refer to the original files.
- The example answers in `rules.jsonl` were written by Claude. **Do not use them as training labels.**
- The best of 85 layer blocks was chosen on one half of the pairs and tested on the other. It is one
  model and has not been repeated on a second one.
- Code, protocols and negative results are in the
  [repository](https://github.com/fxd24/langres/tree/main/examples/research).
