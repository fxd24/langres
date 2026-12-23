# Swapped-rule test: results

Protocol: `examples/research/rule_swap.py`, committed (`68e3308`) before any answer existed.
600 pairs per model in which exactly one detail was changed. Numbers: `scores.csv`.

| | Glide 2B | Saif 2B |
|---|---:|---:|
| Followed both rules at 0.5 (target: 80%) | 71.3 [67.5, 74.8] | 81.2 [77.8, 84.2] |
| "Different" when the detail matters | 94.3 | 97.2 |
| "Same" when the detail may differ | 77.0 | 83.8 |
| Score higher under "may differ" than under "matters", same pair | 100.0 | 99.7 |
| Score higher under the strict rule about another detail than about this one | 100.0 | 99.8 |
| Controls right | 98.3 | 97.6 |

- **Both models read the rule.** It moves nearly every pair in the right direction, and a rule
  about another detail does not do the same, so it is not the strict tone.
- **"Matters" works, "may differ" is weaker,** above all for colour (Glide 28%, Saif 79%) and
  storage capacity (48% and 46%).
- By the target set in advance, Saif passes, with an interval that includes 80%, and Glide
  does not. The cutoff of 0.5 is part of that: the order of the scores is almost perfect.

**Limits.** Artificial pairs with one clean change and a rule about exactly that change. Real
pairs differ in several details at once, and a rule there names many. This does not show that
the models apply a rule on real data; on eight real datasets a rule per data type changed
mean F1 by +3.8 (Saif) and -1.2 (Glide). One wording per rule was tried.
