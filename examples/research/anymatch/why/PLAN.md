# Why do trainings with the same seed differ, and can langres do better?

Written on 2026-12-26 before any score of these runs was read.

1. **Is langres the same training as the research program?** `whole_run.py` trains ITAM, seed 3 (90.0
   against 78.0, the largest gap of all 27 pairs) with both programs in exact mode. Expected if they
   are the same: equal loss in every epoch and equal test answers. One difference is a failure.
2. **Does averaging the weights during a training help?** One langres training per target, seed 1, exact
   mode. Compared are, from the same training, the weights as they are now and their moving average
   (decay 0.999, fixed here, no other value is tried). Each uses the epoch with its own best F1 on
   the validation pairs of the eight training datasets. The measure is the mean F1 over the nine
   targets at the cutoff 0.5. Test answers of other epochs are for diagnosis only and choose nothing.
3. If averaging wins by more than one point, it is repeated with seeds 2 and 3 before it is believed.

## Result of 1 (2026-12-26)

**Passed: langres and the research program are the same training.** In exact mode, ITAM with seed 3
gave equal loss histories, the same best epoch, byte-identical saved weights (SHA-256 `4ec3ae63…`) and
equal probabilities for all 109 test pairs. The per-epoch probabilities differ by less than 0.0000005,
because the research program rounds them to six places.

Both score 75.0 (24 of 27 matches found, 13 false alarms). In normal mode the same seed gave 90.0
(research) and 78.0 (langres). So the seed does not fix the result on this GPU, and exact mode is not
better, only repeatable. Within this one training the test F1 moves between 68.4 and 88.9 from epoch to
epoch. These values were read for diagnosis and choose nothing.

## Result of 2 (2026-12-26)

**Averaging the weights does not help. It is dropped, and step 3 is not run.** F1 at the cutoff 0.5,
langres, seed 1, exact mode, both from the same training (`results/epochs_*`):

| Target | Weights as they are | Moving average | Difference |
|---|---:|---:|---:|
| ABT | 80.90 | 82.97 | +2.07 |
| AMGO | 61.37 | 60.78 | -0.59 |
| BEER | 90.32 | 90.32 | 0.00 |
| DBAC | 92.91 | 90.55 | -2.36 |
| DBGO | 89.38 | 89.10 | -0.28 |
| FOZA | 97.78 | 91.67 | -6.11 |
| ITAM | 81.25 | 78.26 | -2.99 |
| WAAM | 71.13 | 65.57 | -5.56 |
| WDC | 57.71 | 56.63 | -1.08 |
| **Mean** | **80.31** | **78.43** | **-1.88** |

The averaged model is steadier (from the third epoch on, the
standard deviation of its F1 is 1.5 points instead of 2.8) and a little better on average over those epochs (77.97 against
77.04). But it also loses
the good epochs, and the recipe finds those: the epoch chosen by validation F1 is 3.2 points better than the mean epoch (here from the second epoch on; two-sided sign-flip test over nine targets, p = 0.016). So
choosing the epoch on the other eight datasets does work on average, though not on every target.

The 80.31 is one seed. Seed 1 gave 78.52 in normal mode with the same program, so 80.31 is
no proof that langres is better.
