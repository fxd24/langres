# How we get better results

The rules we follow when we try to improve a matcher, and where each one comes from. Many of them
cost us a mistake first. Add to this page when a project or a mistake teaches us something new.

## The rules

### Before an experiment

1. **Say what would prove the idea wrong**, and write the limit down before the first score.
   *Our AnyMatch comparison fixed its limits first, so nobody can move them later.*
2. **Fix the data split, the metric and the baseline, and let the program enforce it.** Autofit
   stores them in a file and refuses any experiment that uses others.
3. **Look for answers hidden in the data.** Ids, repeated records, or a column that gives the answer
   away. *`class` in Fodors-Zagats is one: the AnyMatch authors keep it, we leave it out.*
4. **Know where the results go.** Weights, answers, settings and logs need a lasting place and an
   entry in Trackio before a training starts. *We lost the weights of 31 models on 2026-12-24.*

### During the experiments

5. **Start with the plain model, then a few standard tests.** Autofit always runs the same small set
   first. If two or more of them beat the baseline, it also tries them together.
6. **Change one thing at a time**, and note which experiment it builds on.
7. **Do not search for a lucky seed.** Autofit forbids repeating a run just to get a better score.
   Repeating a run to *measure* the luck is different, and we want that: *Abt-Buy moved from 79.5
   to 87.0 with nothing but another seed.*
8. **Learn from the errors, not only from the score.** *Our most useful finding came from sorting
   mistakes: models see how alike two records look, but not which differences matter.*
9. **A pair's answer must not depend on the other pairs in the batch.** Autofit runs the rows once
   together and once in two halves, and stops if the features differ.
10. **Keep the failures in the record**, with the reason.

### Before we believe a gain

11. **Choose on one part of the data, report on another.** The best of many tries looks better than
    it is. *We chose the best of 85 layer blocks on one half and tested it on the other.*
12. **Give the uncertainty with every gain.** If the interval includes zero, it is not a gain.
    *Split questions on the 9B model: +0.5, from -0.6 to 1.5. We do not call that better.*
13. **A test set wears out.** Every decision made after looking at it uses some of it up. *The check
    half of our eight datasets has been used for many comparisons, so the final claim needs data that
    we have not touched.*
14. **Compare only what is comparable:** same pairs, same columns, same way to choose the cutoff.
15. **Suspect ourselves first**, above all when a published result does not reproduce.
16. **Let someone check it who has not seen our conclusion.**

### After the experiment

17. **Combine good models that make different mistakes.** Autofit averages the predictions of its
    best experiments and adds one only while the score rises.
18. **Give a verdict per claim:** verified, falsified, toy (smaller scale only) or inconclusive.
19. **Ship everything needed to repeat it.**

## What we want to try in langres

| Idea | Why | State |
|---|---|---|
| Blend several matchers | We have saved answers of Saif, Glide and several ways of asking, so a first test needs no GPU | Not tested |
| `langres.optimize` keeps a change only if the gain is larger than chance | Today any higher score wins, however small | Not built |
| Standard first tests for a new dataset | Plain question, rule in the question, split questions, then the winners together | Only run by hand |
| Check that a pair scores the same alone and in a batch | Rule 9 | Not built as a general check |
| A fixed set of tasks to test the search itself | Autofit runs its agent on real Kaggle competitions and compares with the plain model | Idea |
| Our own agent that improves a matcher | Combines these rules with the failure map; planned in the [roadmap](ROADMAP.md) | Future work |
| TabPFN to combine the answers of split questions | It is made for small tables. Licence, price and where the data goes must be checked first | Idea |

## Who we learned from

### Autofit, by Prior Labs

[github.com/PriorLabs/autofit](https://github.com/PriorLabs/autofit), Apache-2.0, read at `5f8f685`
(version 0.1.3) on 2026-12-24. We read the code and did not run it.

An AI agent improves a model for tables. It gets a fixed budget, writes one small experiment after
another, and every experiment is scored on the same rows. Rules 2, 5, 6, 7, 9 and 17 are theirs or
are done especially well there.

**What we would do differently.** The best blend is chosen on the same rows that give its score, so
that score is probably too good. It keeps going for the whole budget, and its texts avoid saying
whether a gain could be chance. We want the opposite: an untouched part of the data and an
uncertainty for every gain.

**Its limits for us.** It is made for one table with a column to predict, not for pairs of records,
and its model, TabPFN-4, normally runs through the company's own service.

### ICML 2026 Open Reproductions, by Hugging Face and alphaXiv

[Report](https://github.com/huggingface/blog/blob/main/icml-2026-open-reproductions.md) and
[guide](https://huggingface.co/ICML-2026-agent-repro/challenge). 1,221 people checked 2,226 papers
with coding agents, claim by claim. Rules 15, 16, 18 and 19 are done well there. Some of their
"falsified" claims were mistakes in the reproduction, and some "verified" ones came from runs that
stopped too early.

### Our own work

[Failure map and research plan](plans/20261223_general_matcher_plan.md),
[experiments](EXPERIMENTS.md), [reproducibility](REPRODUCIBILITY.md).
