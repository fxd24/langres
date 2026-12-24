"""Does running layers 1 to 8 twice help Saif 2B to follow a rule? Description only.

Planned after the F1 gain on the datasets was known (see ``repeat_layers.py``), before any answer.

``python repeat_rules.py UNCHANGED_ANSWERS REPEATED_ANSWERS``. ``followed`` and ``auc`` as in
``rule_swap.py``. ``auc`` needs no cutoff, so a model that only says "same" more often gains
nothing there. ``copies_same`` and ``others_different`` are the controls, under both rules.
"""

import json
import sys
from pathlib import Path

import numpy as np
from repeat_layers import auc, write
from rule_swap import DETAILS

rng, table, follows = np.random.default_rng(0), [], {}
for name, folder in zip(("unchanged", "repeated"), sys.argv[1:], strict=True):
    rows = []
    for detail in DETAILS:
        p = {
            r: json.loads((Path(folder) / f"saif__{detail}_{r}.json").read_text())["p"]
            for r in ("matters", "ignored", "elsewhere")
        }
        s = {r: np.array([v[f"changed{i}"] for i in range(100)]) for r, v in p.items()}
        follows[name, detail] = (s["matters"] < 0.5) & (s["ignored"] >= 0.5)
        both = [p["matters"], p["ignored"]]
        copies = [v >= 0.5 for q in both for k, v in q.items() if k.startswith("copy")]
        others = [v < 0.5 for q in both for k, v in q.items() if k.startswith("other")]
        rows.append(
            {
                "model": name,
                "detail": detail,
                "followed": 100 * follows[name, detail].mean(),
                "different_if_it_matters": 100 * (s["matters"] < 0.5).mean(),
                "same_if_ignored": 100 * (s["ignored"] >= 0.5).mean(),
                "auc": 100 * auc(s["ignored"], s["matters"]),
                "auc_not_tone": 100 * auc(s["elsewhere"], s["matters"]),
                "copies_same": 100 * np.mean(copies),
                "others_different": 100 * np.mean(others),
            }
        )
    keys = list(rows[0])[2:]
    rows.append({"model": name, "detail": "all"} | {k: np.mean([r[k] for r in rows]) for k in keys})
    table += rows
write(
    "repeat_rules",
    [{k: v if isinstance(v, str) else round(float(v), 1) for k, v in r.items()} for r in table],
)
gain = [follows["repeated", d].astype(float) - follows["unchanged", d] for d in DETAILS]
draws = [100 * np.mean([rng.choice(g, len(g)).mean() for g in gain]) for _ in range(2000)]
low, high = np.percentile(draws, [2.5, 97.5])
print(f"followed: {100 * np.mean(gain):+.1f} [{low:.1f}, {high:.1f}]")
