"""Ask about each detail, and let the rule decide: better than one question?

Written and committed before any answer existed.

* **Questions.** For every pair and every detail of its data type: do the two records state
  a different one? The rule is then the list of details that count, applied outside the
  model. Changing the rule needs no new answers.
* **Data.** The eight datasets of the failure map. Cutoffs, and the weights of ``fitted``,
  come from the analyst half; everything reported comes from the check half. That half was
  scored once before, for ``failure_map_rules.py``, and nobody has read its pairs.
* **Ways to decide**, each with its own best cutoff:
  ``plain`` one question; ``rule`` one question with the long rule of the earlier test;
  ``split`` plain score times (1 - "differs" score) for each detail, no weights;
  ``fitted`` logistic regression (C=1) on the plain score and the details, as log odds. It
  needs labels, so it is not a zero-shot result.
* **What counts.** One number per model: mean weighted F1 over the eight datasets, ``split``
  minus ``plain``, with a 95% bootstrap over left records within each dataset (2,000
  resamples, seed 0). It is an improvement if the interval is above 0. ``split`` minus
  ``rule``, ``fitted`` and the single datasets are extra information.

**Second run, planned on 2026-12-24 after the results for the two 2B models and before any split
or rule answer of the 9B existed:** the same test with Saif 9B in 4 bits, same questions, same
rule, same success criterion (``split`` minus ``plain`` above 0).

The details were chosen by data type after reading the analyst half. Like the earlier rule,
``split`` counts conference and journal versions as different, which may not fit
DBLP-Scholar's labels. It is kept, so that both tests use the same rule.

Usage: ``build PAIRS DIR`` and ``score RULE_ANSWERS ANSWERS`` here, where ``PAIRS`` holds the
label-free files of ``failure_map.py prepare``; ``run glide|saif DIR ANSWERS`` on the GPU
machine, next to ``failure_map_gpu.py``. ``score RULE_ANSWERS ANSWERS PLAIN_ANSWERS NAME`` scores
another Saif size, run with ``size_quantization/full_test.py``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).parent / "results"
MAP = RESULTS / "failure_map"
OUT = RESULTS / "split_questions"
DETAILS = {
    "product": {
        "kind": "kind of product",
        "brand": "brand",
        "model": "model name or model number",
        "size": "size, length or capacity",
        "pack": "number of items in the pack",
        "colour": "colour or finish",
    },
    "software product": {
        "name": "product name",
        "edition": "edition",
        "licence": "licence type (full version, upgrade, academic)",
        "version": "version or year",
        "platform": "platform (Windows or Mac)",
    },
    "publication": {
        "title": "title",
        "authors": "group of authors",
        "venue": "venue (conference or journal)",
        "year": "year",
    },
    "restaurant": {"name": "name", "address": "street address", "phone": "phone number"},
    "person": {
        "identity": "identity number (soc_sec_id)",
        "birth": "date of birth",
        "surname": "surname",
        "first": "first name",
        "address": "home address",
    },
}
#: Details that may differ under the rule for the data type: asked, but only ``fitted`` uses them.
MAY_DIFFER = {("person", "first"), ("person", "address")}
MODELS = ("glide", "saif")


def question(key: str) -> dict[str, Any]:
    noun, detail = key.split("|")
    name = DETAILS[noun][detail]
    return {
        "type": "noul",
        "instructions": f"Do the two records state a different {name}?",
        "criteria": {
            "true": f"Both records state the {name}, and the two are clearly different.",
            "false": f"The {name} is the same, is only written differently or has a typo, or is "
            "missing in at least one record.",
        },
    }


def build(pairs: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for file in sorted(pairs.glob("*.jsonl")):
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        noun = rows[0]["noun"]
        for detail in DETAILS[noun]:
            with (target / f"{file.stem}__{detail}.jsonl").open("w", encoding="utf-8") as out:
                for r in rows:
                    out.write(json.dumps({**r, "noun": f"{noun}|{detail}"}) + "\n")


def run() -> None:
    import failure_map_gpu as gpu

    gpu.question = question
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    gpu.main()


def score(
    rule_answers: Path, answers: Path, plain_answers: Path | None = None, name: str = ""
) -> None:
    import numpy as np
    from failure_map import NOUNS
    from sklearn.linear_model import LogisticRegression

    def f1(c: Any) -> Any:
        return 200 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1e-9)

    def logit(p: Any) -> Any:
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    weights = json.loads((MAP / "sampling.json").read_text())
    ways = ("plain", "rule", "split", "fitted")
    table, summary = [], []
    for model in MODELS if plain_answers is None else ("saif",):
        draws_of = []
        for dataset, noun in NOUNS.items():
            half = {
                (r["left"], r["right"]): r["half"]
                for r in csv.DictReader((MAP / f"{dataset}.halves.csv").open())
            }
            rows = list(csv.DictReader((MAP / f"{dataset}.scores.csv").open()))
            ids = [f"{r['left']}|{r['right']}" for r in rows]
            part = np.array([half[r["left"], r["right"]] for r in rows])
            a, c = part == "analyst", part == "check"
            y = np.array([r["label"] == "1" for r in rows])
            w = np.where(y, 1.0, weights[dataset]["non_match_weight"])

            def read(path: Path) -> Any:
                p = json.loads(path.read_text())["p"]
                return np.array([p[i] for i in ids])

            differs = {d: read(answers / f"{model}__{dataset}__{d}.json") for d in DETAILS[noun]}
            if plain_answers is None:
                plain = np.array([float(r[f"{model}-2b"]) for r in rows])
            else:
                plain = read(plain_answers / f"{model}__{dataset}.json")
            split = plain.copy()
            for d, p in differs.items():
                if (noun, d) not in MAY_DIFFER:
                    split = split * (1 - p)
            x = np.stack([logit(plain), *map(logit, differs.values())], 1)
            fit = LogisticRegression(C=1.0, max_iter=1000).fit(x[a], y[a], sample_weight=w[a])
            scores = {
                "plain": plain,
                "rule": read(rule_answers / f"{model}__{dataset}.json"),
                "split": split,
                "fitted": fit.predict_proba(x)[:, 1],
            }
            row: dict[str, Any] = {"model": model, "dataset": dataset}
            counts = []
            for way in ways:
                s = scores[way]

                def count(cut: float, m: Any, s: Any = s) -> Any:
                    pred = s >= cut
                    return np.stack([w * (pred & y), w * pred, w * y], 1)[m]

                cut = max(np.unique(s[a]), key=lambda t: f1(count(t, a).sum(0)))
                counts.append(count(cut, c))
                row[way] = round(float(f1(counts[-1].sum(0))), 1)
            left = [r["left"] for r, k in zip(rows, c, strict=True) if k]
            _, group = np.unique(left, return_inverse=True)
            both = np.zeros((group.max() + 1, len(ways), 3))
            np.add.at(both, group, np.stack(counts, 1))
            picks = np.random.default_rng(0).multinomial(
                len(both), np.full(len(both), 1 / len(both)), 2000
            )
            draws = f1(np.einsum("bg,gqk->bqk", picks, both))
            draws_of.append(draws)
            low, high = np.percentile(draws[:, 2] - draws[:, 0], [2.5, 97.5])
            row |= {
                "split_minus_plain": round(row["split"] - row["plain"], 1),
                "low": round(float(low), 1),
                "high": round(float(high), 1),
            }
            table.append(row)
        mean = np.mean(draws_of, 0)
        own = [r for r in table if r["model"] == model]
        for i, j in ((2, 0), (2, 1), (3, 0)):
            low, high = np.percentile(mean[:, i] - mean[:, j], [2.5, 97.5])
            gain = float(np.mean([r[ways[i]] - r[ways[j]] for r in own]))
            summary.append(
                {
                    "model": model,
                    "comparison": f"{ways[i]} minus {ways[j]}",
                    "mean_gain": round(gain, 1),
                    "low": round(float(low), 1),
                    "high": round(float(high), 1),
                }
            )
    out = OUT.with_name(OUT.name + name)
    out.mkdir(parents=True, exist_ok=True)
    for file, data in (("datasets.csv", table), ("summary.csv", summary)):
        with (out / file).open("w", newline="") as fh:
            writer = csv.DictWriter(fh, list(data[0]))
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    elif sys.argv[1] == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        score(*map(Path, sys.argv[2:5]), *sys.argv[5:])
