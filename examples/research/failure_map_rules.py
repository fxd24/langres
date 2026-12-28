"""Does a matching rule for each data type fix the mistakes in the failure map?

Written and committed before any answer to the new questions existed.

* **Where the rules come from.** From reading the wrong pairs of the analyst half. The first
  analyst was Claude Opus 5.6; its reasons are in ``results/failure_map/reasons.json``.
* **The one change.** The plain question stays, and its two answers now state the rule below.
* **Judged on the check half,** which the analyst did not read. For each dataset and model,
  the plain question and the rule each get the cutoff with the best weighted F1 on the
  analyst half. The number that counts is the difference in weighted F1 on the check half.
  A better cutoff alone therefore does not count as progress. F1 at 0.5 is reported too.
* **Uncertainty.** 95% bootstrap over left records, 2,000 resamples, seed 0. There are 16
  comparisons, so a single interval above 0 is weak evidence.

Usage: ``python failure_map_rules.py run glide|saif IN_DIR OUT_DIR`` on the GPU machine, next
to ``failure_map_gpu.py``; ``python examples/research/failure_map_rules.py score ANSWERS_DIR``
here.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).parent / "results" / "failure_map"

_PRODUCT = (
    "Both records describe the same product in the same variant. Details that both state, such "
    "as edition, licence type, version, platform, size, quantity, capacity, colour or model "
    "number, agree. Different wording or a detail that only one record states is fine.",
    "The records describe different products or different variants: at least one stated detail "
    "such as edition, licence type (full, upgrade, academic), version, platform, size, "
    "quantity, capacity, colour, brand or model number differs.",
)
RULES = {
    "product": _PRODUCT,
    "software product": _PRODUCT,
    "publication": (
        "Both records describe the same publication: the same work in the same venue and year. "
        "Abbreviated names and venues, typos and missing details are fine.",
        "The records describe different publications. The conference and the journal version of "
        "one work are different, and so are columns or editorials with the same title from "
        "different issues or authors.",
    ),
    "restaurant": (
        "Both records describe the same restaurant. Different spellings are fine.",
        "The records describe different restaurants.",
    ),
    "person": (
        "Both records describe the same person. Typos, swapped digits, a different first name "
        "or a changed address are fine when most other details agree, above all the identity "
        "number or the date of birth.",
        "The records describe different people: neither the identity number nor the date of "
        "birth agrees, even with small typos.",
    ),
}


def run() -> None:
    import failure_map_gpu as gpu

    plain = gpu.question

    def with_rule(noun: str) -> dict[str, Any]:
        true, false = RULES[noun]
        return {**plain(noun), "criteria": {"true": true, "false": false}}

    gpu.question = with_rule
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    gpu.main()


def score(answers: Path) -> None:
    import numpy as np

    weights = json.loads((RESULTS / "sampling.json").read_text())
    table = []
    for file in sorted(RESULTS.glob("*.halves.csv")):
        dataset = file.name.split(".")[0]
        half = {(r["left"], r["right"]): r["half"] for r in csv.DictReader(file.open())}
        rows = list(csv.DictReader((RESULTS / f"{dataset}.scores.csv").open()))
        part = np.array([half[r["left"], r["right"]] for r in rows])
        y = np.array([r["label"] == "1" for r in rows])
        w = np.where(y, 1.0, weights[dataset]["non_match_weight"])
        for model in ("glide", "saif"):
            new = json.loads((answers / f"{model}__{dataset}.json").read_text())["p"]
            p = {
                "plain": np.array([float(r[f"{model}-2b"]) for r in rows]),
                "rule": np.array([new[f"{r['left']}|{r['right']}"] for r in rows]),
            }

            def counts(pred: Any, m: Any) -> Any:
                return np.stack([w * (pred & y), w * pred, w * y], 1)[m]

            def f1(c: Any) -> Any:
                return 200 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1e-9)

            a, c = part == "analyst", part == "check"
            row: dict[str, Any] = {"dataset": dataset, "model": model}
            tuned = {}
            for q, s in p.items():
                cuts = np.unique(s[a])
                cut = max(cuts, key=lambda t: f1(counts(s >= t, a).sum(0)))
                tuned[q] = counts(s >= cut, c)
                row |= {f"{q}_cutoff": round(float(cut), 3)}
                row |= {f"{q}_f1": round(float(f1(tuned[q].sum(0))), 1)}
                row |= {f"{q}_f1_at_half": round(float(f1(counts(s >= 0.5, c).sum(0))), 1)}
            _, group = np.unique(
                [r["left"] for r, k in zip(rows, c, strict=True) if k], return_inverse=True
            )
            both = np.zeros((group.max() + 1, 2, 3))
            np.add.at(both, group, np.stack([tuned["plain"], tuned["rule"]], 1))
            draws = np.random.default_rng(0).multinomial(
                len(both), np.full(len(both), 1 / len(both)), 2000
            )
            f = f1(np.einsum("bg,gqk->bqk", draws, both))
            low, high = np.percentile(f[:, 1] - f[:, 0], [2.5, 97.5])
            row |= {"gain": round(row["rule_f1"] - row["plain_f1"], 1)}
            row |= {"low": round(float(low), 1), "high": round(float(high), 1)}
            table.append(row)
    with (RESULTS / "rules_f1.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else score(Path(sys.argv[2]))
