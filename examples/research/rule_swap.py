"""Does a decision model read the matching rule? Same pair, opposite rules.

Written and committed before any answer existed.

* **Pairs.** One record and a copy in which exactly one detail was changed by this script:
  colour, capacity, licence type or version of a product, address of a person, venue of a
  publication. 100 such pairs per detail, plus 30 pairs with an unchanged copy and 30 with
  another record. No benchmark label and no benchmark pair is used.
* **Rules.** Each pair is judged under four texts: ``plain`` (no rule), ``matters`` (this
  detail makes a different thing), ``ignored`` (this detail may differ) and ``elsewhere``
  (``matters``, but about a detail that is equal in both records).
* **What counts.** ``followed``: the share of changed pairs answered "different" under
  ``matters`` and "same" under ``ignored``, at 0.5. We call a model a reader of the rule if
  that is at least 80% over all details. ``auc`` asks the same without a cutoff: how often a
  score under ``ignored`` is above a score under ``matters``; 0.5 means no effect.
* **Is it the rule or only the strict tone?** ``elsewhere`` is as strict in tone. If it lowers
  the score as much as ``matters`` does, the model reacts to the tone.
* **Controls.** Unchanged copies must stay "same" and other records "different" under
  ``matters`` and ``ignored``.

The changed pairs are artificial and easier than real ones, so this is a lower bar: failing
it is informative, passing it does not show that a model handles real data.

Usage: ``build DIR`` and ``score DIR ANSWERS`` here; ``run glide|saif DIR ANSWERS`` on the
GPU machine, next to ``failure_map_gpu.py``.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

DATA = Path(__file__).parents[2] / "src" / "langres" / "data" / "datasets"
RESULTS = Path(__file__).parent / "results" / "rule_swap"
RULES = ("plain", "matters", "ignored", "elsewhere")
#: detail -> (noun, how the rule names the detail, a detail that is equal in both records)
DETAILS = {
    "colour": ("product", "colour", "storage capacity"),
    "capacity": ("product", "storage capacity", "colour"),
    "licence": ("software product", "licence type (full version, upgrade, academic)", "platform"),
    "version": ("software product", "version", "platform"),
    "address": ("person", "address", "date of birth"),
    "venue": ("publication", "venue (conference or journal)", "year"),
}
_WORDS = {
    "colour": ("abt_buy", "name", ["black", "white", "red", "blue", "green", "silver", "pink"]),
    "capacity": (
        "walmart_amazon",
        "title",
        ["2gb", "4gb", "8gb", "16gb", "32gb", "250gb", "500gb"],
    ),
    "licence": ("amazon_google", "title", ["upgrade", "academic", "full version"]),
    "version": ("amazon_google", "title", ["4.0", "5.0", "6.0", "7.0", "8.0", "9.0", "10.0"]),
}


def question(key: str) -> dict[str, Any]:
    detail, rule = key.split("|")
    noun, own, other = DETAILS[detail]
    true = f"The two records describe the same real-world {noun}."
    plural = "people" if noun == "person" else f"{noun}s"
    false = f"The two records describe different real-world {plural}."
    if rule in ("matters", "elsewhere"):
        name = own if rule == "matters" else other
        true += f" They have the same {name}."
        false += f" A different {name} always makes a different {noun}."
    elif rule == "ignored":
        true += f" A different {own} is fine and still makes the same {noun}."
        false += f" They differ in more than the {own}."
    return {
        "type": "noul",
        "instructions": f"Do the two records describe the same real-world {noun}?",
        "criteria": {"true": true, "false": false},
    }


def _read(path: str) -> list[dict[str, str]]:
    with (DATA / path).open(encoding="utf-8", errors="replace", newline="") as fh:
        return [{k: v.strip() for k, v in r.items() if v and v.strip()} for r in csv.DictReader(fh)]


def _changed(detail: str, rng: random.Random) -> list[tuple[dict[str, str], dict[str, str]]]:
    """Records with exactly one value of the detail, each with a copy that has another one."""
    out = []
    if detail in _WORDS:
        dataset, field, values = _WORDS[detail]
        find = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, values)) + r")(?![\w.])")
        for r in _read(f"{dataset}/tableA.csv") + _read(f"{dataset}/tableB.csv"):
            keep = {k: r[k].lower() for k in (field, "manufacturer", "brand") if k in r}
            found = set(find.findall(keep.get(field, "")))
            if len(found) == 1:
                new = rng.choice([v for v in values if v not in found])
                out.append((keep, {**keep, field: find.sub(new, keep[field])}))
    elif detail == "venue":
        rows = [
            r
            for r in _read("dblp_acm/tableA.csv")
            if {"title", "authors", "venue", "year"} <= set(r)
        ]
        venues = sorted({r["venue"] for r in rows})
        for r in rows:
            keep = {k: r[k] for k in ("title", "authors", "venue", "year")}
            out.append(
                (keep, {**keep, "venue": rng.choice([v for v in venues if v != r["venue"]])})
            )
    else:
        where = ("street_number", "address_1", "suburb", "postcode")
        rows = [
            {k: v for k, v in r.items() if k not in ("id", "rec_id", "cluster_id", "source")}
            for r in _read(ADDRESS_FILE)
        ]
        rows = [r for r in rows if {*where, "given_name", "surname", "date_of_birth"} <= set(r)]
        for r in rows:
            other = rng.choice([o for o in rows if o["address_1"] != r["address_1"]])
            out.append((r, {**r, **{k: other[k] for k in where}}))
    return out


ADDRESS_FILE = "febrl_person/person_a.csv"


def build(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for detail, (noun, _, _) in DETAILS.items():
        rng = random.Random(0)
        pairs = _changed(detail, rng)
        rng.shuffle(pairs)
        if len(pairs) < 160:
            raise RuntimeError(f"{detail}: only {len(pairs)} records")
        rows = [(f"changed{i}", a, b) for i, (a, b) in enumerate(pairs[:100])]
        rows += [(f"copy{i}", a, a) for i, (a, _) in enumerate(pairs[100:130])]
        rows += [(f"other{i}", pairs[100 + i][0], pairs[130 + i][0]) for i in range(30)]
        for rule in RULES:
            with (target / f"{detail}_{rule}.jsonl").open("w", encoding="utf-8") as out:
                for name, a, b in rows:
                    state = "\n".join(
                        f"{noun.capitalize()} {n}: " + "; ".join(f"{k}: {v}" for k, v in r.items())
                        for n, r in ((1, a), (2, b))
                    )
                    out.write(
                        json.dumps({"id": name, "noun": f"{detail}|{rule}", "state": state}) + "\n"
                    )


def run() -> None:
    import failure_map_gpu as gpu

    gpu.question = question
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    gpu.main()


def score(answers: Path) -> None:
    import numpy as np

    table = []
    for model in ("glide", "saif"):
        every: dict[str, list[Any]] = {r: [] for r in RULES}
        controls = []
        for detail in [*DETAILS, "all"]:
            if detail != "all":
                p = {
                    r: json.loads((answers / f"{model}__{detail}_{r}.json").read_text())["p"]
                    for r in RULES
                }
                now = {r: np.array([p[r][f"changed{i}"] for i in range(100)]) for r in RULES}
                ok = [p[r][f"copy{i}"] >= 0.5 for r in RULES[1:3] for i in range(30)]
                ok += [p[r][f"other{i}"] < 0.5 for r in RULES[1:3] for i in range(30)]
                controls.append(np.mean(ok))
                for r in RULES:
                    every[r].append(now[r])
            else:
                now = {r: np.concatenate(every[r]) for r in RULES}
            above = now["ignored"][:, None] - now["matters"][None, :]
            table.append(
                {
                    "model": model,
                    "detail": detail,
                    "followed": round(
                        100 * np.mean((now["ignored"] >= 0.5) & (now["matters"] < 0.5)), 1
                    ),
                    **{f"same_{r}": round(100 * np.mean(now[r] >= 0.5), 1) for r in RULES},
                    **{f"mean_{r}": round(float(now[r].mean()), 3) for r in RULES},
                    "auc": round(float(((above > 0) + 0.5 * (above == 0)).mean()), 3),
                    "controls_right": round(
                        100 * float(controls[-1] if detail != "all" else np.mean(controls)), 1
                    ),
                }
            )
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "scores.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    elif sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    else:
        score(Path(sys.argv[2]))
