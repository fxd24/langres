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
