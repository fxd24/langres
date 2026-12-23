"""The first failure map: free matchers on development pairs of eight datasets.

Only train and validation pairs are used. ``test.csv`` is never opened: reading any file
with that name raises. Two datasets ship without a pair split, so this script defines one
(``splits``), which is committed before any pair is scored.

Protocol, fixed before the first score was computed:

* **Pairs.** The validation split. Above ``MAX_PAIRS`` all matches are kept and the
  non-matches are a random sample (seed 0). Every sampled non-match then stands for
  ``weight`` non-matches of the full split, and ``f1_weighted`` uses these weights.
* **Fodors-Zagat and FEBRL.** Each matched couple, and each unmatched record, falls into
  train (30%), dev (40%) or held-out (30%) by a hash of its id. Candidate pairs are built
  inside one part only: for each left record its ``NEIGHBOURS`` most similar right records
  by string similarity, plus the true matches. Held-out records are dropped on loading.
* **Models.** One neutral question per data type (``NOUNS``), a match at p >= 0.5.
* **String similarity.** ``token_sort_ratio`` of the joined fields. Its cutoff has the best
  F1 on the train pairs.
* **Random forest.** ``RandomForestMatcher`` with its defaults on one similarity per field,
  fitted on the train pairs, a match at p >= 0.5.

Usage::

    uv run --extra trained python examples/research/failure_map.py splits
    uv run --extra trained python examples/research/failure_map.py prepare
    # copy tmp/failure_map/*.jsonl to the GPU machine, run failure_map_gpu.py there and
    # copy its output back into tmp/failure_map/gpu/
    uv run --extra trained python examples/research/failure_map.py score
    uv run --extra trained python examples/research/failure_map.py halves
    uv run --extra trained python examples/research/failure_map.py export
    # GeoER places: counts only, from answers saved by an earlier run
    uv run --extra trained python examples/research/failure_map.py places \\
        --geoer-pairs DIR --geoer-answers DIR
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel
from rapidfuzz import fuzz, process

from langres.core.comparators import StringComparator
from langres.core.matchers.random_forest_judge import RandomForestMatcher
from langres.core.models import ERCandidate
from langres.data import _benchmark_utils
from langres.data._deepmatcher_loader import _record_from_row, _table_id_map

OUT = Path(__file__).parent / "results" / "failure_map"
WORK = Path("tmp/failure_map")
MAX_PAIRS = 1500
NEIGHBOURS = 5
SEED = 0

#: dataset -> what the question calls a record. Written down before the first run.
NOUNS = {
    "abt_buy": "product",
    "walmart_amazon": "product",
    "wdc_computers": "product",
    "amazon_google": "software product",
    "dblp_acm": "publication",
    "dblp_scholar": "publication",
    "fodors_zagat": "restaurant",
    "febrl_person": "person",
}
#: dataset -> (schema class, source names, id prefixes) for the datasets with split files.
FIXED = {
    "abt_buy": ("AbtBuySchema", ("abt", "buy"), "ab"),
    "walmart_amazon": ("WalmartAmazonSchema", ("a", "b"), "ab"),
    "wdc_computers": ("WdcComputersSchema", ("a", "b"), "ab"),
    "amazon_google": ("ProductSchema", ("amazon", "google"), "ag"),
    "dblp_acm": ("DblpAcmSchema", ("a", "b"), "ab"),
    "dblp_scholar": ("DblpScholarSchema", ("a", "b"), "ab"),
}
OWN = ("fodors_zagat", "febrl_person")
MATCHERS = ("string", "forest", "glide-2b", "saif-2b")


class Pair(NamedTuple):
    left: str
    right: str
    label: int


class Data(NamedTuple):
    records: dict[str, BaseModel]
    train: list[Pair]
    dev: list[Pair]


def read(dataset: str, filename: str) -> list[dict[str, str]]:
    """Read one packaged CSV, but never a test split."""
    if "test" in filename:
        raise RuntimeError(f"{dataset}/{filename}: test pairs stay unread")
    return _benchmark_utils.read_csv_rows(f"langres.data.datasets.{dataset}", filename)


def load_fixed(dataset: str) -> Data:
    """Train and validation pairs with only the records that they name."""
    schema_name, sources, prefixes = FIXED[dataset]
    schema = getattr(importlib.import_module(f"langres.data.{dataset}"), schema_name)
    tables = [read(dataset, f"table{t}.csv") for t in "AB"]
    ids = [_table_id_map(rows, "id", p) for rows, p in zip(tables, prefixes, strict=True)]
    train, dev = (
        [
            Pair(ids[0][r["ltable_id"].strip()], ids[1][r["rtable_id"].strip()], int(r["label"]))
            for r in read(dataset, f"{split}.csv")
        ]
        for split in ("train", "valid")
    )
    used = {i for p in train + dev for i in (p.left, p.right)}
    records = {
        ids[side][row["id"].strip()]: _record_from_row(
            schema, row, sources[side], ids[side][row["id"].strip()]
        )
        for side in (0, 1)
        for row in tables[side]
        if ids[side][row["id"].strip()] in used
    }
    return Data(records, train, dev)


def part_of(dataset: str, key: str) -> str:
    """The part of a record: 30% train, 40% dev, 30% held-out, by a hash of ``key``."""
    bucket = int(hashlib.sha256(f"failure-map|{dataset}|{key}".encode()).hexdigest(), 16) % 100
    return "train" if bucket < 30 else "dev" if bucket < 70 else "held_out"


def load_own(dataset: str) -> tuple[dict[str, BaseModel], dict[str, str], dict[str, str]]:
    """All records, the left id -> right id matches, and the part of every record."""
    if dataset == "fodors_zagat":
        from langres.data.er_benchmarks import load_fodors_zagat

        corpus, clusters = load_fodors_zagat()
    else:
        from langres.data.febrl_person import load_febrl_person

        corpus, clusters, _ = load_febrl_person()  # type: ignore[assignment]
    # Both id prefixes sort left before right: f < z and a < b.
    match = {min(c): max(c) for c in clusters if len(c) == 2}
    left_of = {right: left for left, right in match.items()}
    parts = {r.id: part_of(dataset, left_of.get(r.id, r.id)) for r in corpus}
    return {r.id: r for r in corpus}, match, parts


def text(record: BaseModel) -> str:
    """The record as one line; missing fields are left out."""
    fields = record.model_dump(exclude={"id", "source", "embed_text"})
    return "; ".join(f"{k}: {v}" for k, v in fields.items() if v)


def joined(record: BaseModel) -> str:
    """The field values only, for string similarity."""
    fields = record.model_dump(exclude={"id", "source", "embed_text"})
    return " ".join(str(v) for v in fields.values() if v).lower()


def candidates(
    records: dict[str, BaseModel], match: dict[str, str], parts: dict[str, str], part: str
) -> list[Pair]:
    """The nearest right records of each left record in ``part``, plus the true matches."""
    prefix = min(records)[0]
    right = {i: joined(r) for i, r in records.items() if parts[i] == part and i[0] != prefix}
    pairs = []
    for i in sorted(i for i in records if parts[i] == part and i[0] == prefix):
        near = process.extract(
            joined(records[i]), right, scorer=fuzz.token_sort_ratio, limit=NEIGHBOURS
        )
        found = {key for _, _, key in near} | ({match[i]} if i in match else set())
        pairs += [Pair(i, j, int(match.get(i) == j)) for j in sorted(found)]
    return pairs


def splits() -> None:
    """Write the parts of the two datasets without a split. Run once, then commit."""
    out: dict[str, Any] = {}
    for dataset in OWN:
        _, match, parts = load_own(dataset)
        out[dataset] = {
            "records": Counter(parts.values()),
            "matches": Counter(parts[left] for left in match),
            "ids": {
                p: sorted(i for i in parts if parts[i] == p) for p in ("train", "dev", "held_out")
            },
        }
    (OUT / "dev_splits.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


def load(dataset: str) -> Data:
    if dataset in FIXED:
        return load_fixed(dataset)
    records, match, parts = load_own(dataset)
    committed = json.loads((OUT / "dev_splits.json").read_text())[dataset]["ids"]
    if {i: p for p, ids in committed.items() for i in ids} != parts:
        raise RuntimeError(f"{dataset}: the committed split does not match the code")
    records = {i: r for i, r in records.items() if parts[i] != "held_out"}
    make = partial(candidates, records, match, parts)
    return Data(records, make("train"), make("dev"))


def sample(pairs: Sequence[Pair]) -> tuple[list[Pair], float]:
    """All matches plus random non-matches up to ``MAX_PAIRS``, and a non-match's weight."""
    matches = [p for p in pairs if p.label]
    others = [p for p in pairs if not p.label]
    n = min(len(others), MAX_PAIRS - len(matches))
    kept = set(random.Random(SEED).sample(others, n)) | set(matches)
    return [p for p in pairs if p in kept], len(others) / n


def prepare() -> None:
    """Write the sampled pairs with labels, and the model input without them."""
    WORK.mkdir(parents=True, exist_ok=True)
    summary = {}
    for dataset, noun in NOUNS.items():
        data = load(dataset)
        # Some split files list a pair twice; one row per pair is enough.
        dev = list(dict.fromkeys(data.dev))
        labels = {(p.left, p.right): p.label for p in dev}
        if len(labels) != len(dev):
            raise RuntimeError(f"{dataset}: a pair has two labels")
        rows, weight = sample(dev)
        with (OUT / f"{dataset}.pairs.csv").open("w", newline="") as fh:
            csv.writer(fh, lineterminator="\n").writerows([Pair._fields, *rows])
        title = noun[0].upper() + noun[1:]
        with (WORK / f"{dataset}.jsonl").open("w", encoding="utf-8") as fh:
            for p in rows:
                left, right = text(data.records[p.left]), text(data.records[p.right])
                state = f"{title} 1: {left}\n{title} 2: {right}"
                row = {"id": f"{p.left}|{p.right}", "noun": noun, "state": state}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[dataset] = {
            "source": "own dev part" if dataset in OWN else "valid.csv",
            "rows": len(data.dev),
            "pairs": len(dev),
            "matches": sum(p.label for p in dev),
            "sampled": len(rows),
            "sampled_matches": sum(p.label for p in rows),
            "non_match_weight": round(weight, 6),
            "train_pairs": len(data.train),
            "train_matches": sum(p.label for p in data.train),
        }
    (OUT / "sampling.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def halves() -> None:
    """Split each dataset's sampled pairs into an analyst half and a check half.

    No record is in both halves. All matches are kept. Records linked by matches stay
    together; so do whole connected groups of pairs, unless a group holds more than a fifth
    of the pairs. Such a group is cut in two where few pairs cross the cut, and the pairs
    that cross are in neither half (``unused``). Scores play no part in this.
    """
    import networkx as nx

    summary = {}
    for dataset in NOUNS:
        with (OUT / f"{dataset}.pairs.csv").open(newline="") as fh:
            rows = [Pair(r["left"], r["right"], int(r["label"])) for r in csv.DictReader(fh)]
        matched = nx.Graph()
        matched.add_nodes_from(i for p in rows for i in (p.left, p.right))
        matched.add_edges_from((p.left, p.right) for p in rows if p.label)
        groups = sorted(nx.connected_components(matched), key=min)
        group_of = {i: g for g, ids in enumerate(groups) for i in ids}
        graph = nx.Graph()
        graph.add_nodes_from(range(len(groups)))
        for p in rows:
            a, b = group_of[p.left], group_of[p.right]
            graph.add_edge(a, b, weight=graph.get_edge_data(a, b, {"weight": 0})["weight"] + 1)
        units: list[set[int]] = []
        for part in nx.connected_components(graph):
            if graph.subgraph(part).size("weight") > len(rows) / 5:
                units += nx.community.kernighan_lin_bisection(graph.subgraph(part), seed=SEED)
            else:
                units.append(part)

        def content(unit: set[int]) -> tuple[int, int]:
            inside = [p for p in rows if group_of[p.left] in unit and group_of[p.right] in unit]
            return len(inside), sum(p.label for p in inside)

        sized = sorted(((content(u), sorted(u)) for u in units), reverse=True)
        n, m = (sum(size[i] for size, _ in sized) for i in (0, 1))
        load_of = {"analyst": 0.0, "check": 0.0}
        half_of: dict[int, str] = {}
        for (pairs, matches), unit in sized:
            half = min(load_of, key=lambda h: load_of[h])
            load_of[half] += pairs / n + matches / m
            half_of |= dict.fromkeys(unit, half)
        out = []
        for p in rows:
            a, b = half_of[group_of[p.left]], half_of[group_of[p.right]]
            out.append((*p, a if a == b else "unused"))
        seen = {h: {i for *ids, _, x in out if x == h for i in ids} for h in load_of}
        if seen["analyst"] & seen["check"]:
            raise RuntimeError(f"{dataset}: a record is in both halves")
        with (OUT / f"{dataset}.halves.csv").open("w", newline="") as fh:
            csv.writer(fh, lineterminator="\n").writerows([(*Pair._fields, "half"), *out])
        summary[dataset] = {
            h: {
                "pairs": sum(o[3] == h for o in out),
                "matches": sum(o[2] for o in out if o[3] == h),
            }
            for h in ("analyst", "check", "unused")
        }
    (OUT / "halves.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


def export() -> None:
    """Write the analyst file of each dataset, and the pages for products and software.

    Both use the analyst half only, so that nobody reads the check half, and only the two
    decision models: the free matchers are wrong too often to be worth reading.
    """
    from langres.data.data_profile import failure_pairs

    (OUT / "analyst").mkdir(exist_ok=True)
    summary = {}
    given = json.loads((OUT / "reasons.json").read_text())
    titles = {"abt_buy": "Abt-Buy", "walmart_amazon": "Walmart-Amazon"}
    titles["amazon_google"] = "Amazon-Google"
    for dataset in NOUNS:
        with (OUT / f"{dataset}.halves.csv").open(newline="") as fh:
            half = {(r["left"], r["right"]): r["half"] for r in csv.DictReader(fh)}
        with (OUT / f"{dataset}.scores.csv").open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        judgements = [
            {
                "left_id": r["left"],
                "right_id": r["right"],
                "score": float(r[m]),
                "verdict": float(r[m]) >= 0.5,
                "model": m,
            }
            for r in rows
            if half[r["left"], r["right"]] == "analyst"
            for m in ("glide-2b", "saif-2b")
        ]
        used = {i for j in judgements for i in (j["left_id"], j["right_id"])}
        records = load(dataset).records
        found = failure_pairs(
            judgements,
            gold_pairs=[(r["left"], r["right"]) for r in rows if r["label"] == "1"],
            records={i: records[i].model_dump(exclude={"source", "embed_text"}) for i in used},
            reasons={tuple(k.split("|")): v for k, v in given.get(dataset, {}).items()},
        )
        prompt = found.to_analyst_prompt(seed=SEED)
        (OUT / "analyst" / f"{dataset}.txt").write_text(prompt, encoding="utf-8")
        summary[dataset] = {
            "analyst_half": len(found.pairs),
            "wrong": len(found.wrong),
            "wrong_by_both": sum(len(p.wrong_matchers) == 2 for p in found.wrong),
            "exported": sum(line.startswith('{"pair"') for line in prompt.splitlines()),
        }
        if title := titles.get(dataset):
            page = found.to_html(title=f"{title}: wrong pairs of Glide 2B and Saif 2B")
            (OUT / f"{dataset}.html").write_text(page, encoding="utf-8")
    (OUT / "analyst" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def f1(tp: float, fp: float, fn: float) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def best_cutoff(scores: Sequence[float], labels: Sequence[int]) -> float:
    """The cutoff with the best F1; equal scores are never split, ties take the highest."""
    ranked = sorted(zip(scores, labels, strict=True), reverse=True)
    total, tp, best = sum(labels), 0, (0.0, 1.0)
    for i, (score, label) in enumerate(ranked, 1):
        tp += label
        if i == len(ranked) or ranked[i][0] != score:
            best = max(best, (f1(tp, i - tp, total - tp), score), key=lambda b: b[0])
    return best[1]


def free_scores(data: Data, rows: Sequence[Pair]) -> tuple[dict[str, list[float]], float]:
    """Scores of the two free matchers on ``rows``, and the string cutoff from train."""
    line = {i: joined(r) for i, r in data.records.items()}

    def string(pairs: Sequence[Pair]) -> list[float]:
        return [fuzz.token_sort_ratio(line[p.left], line[p.right]) / 100 for p in pairs]

    schema = type(next(iter(data.records.values())))
    comparator: StringComparator[Any] = StringComparator.from_schema(
        schema, exclude={"id", "source"}
    )

    def build(pairs: Sequence[Pair]) -> list[ERCandidate[Any]]:
        found = [(data.records[p.left], data.records[p.right]) for p in pairs]
        return [
            ERCandidate(
                left=a, right=b, blocker_name="failure_map", comparison=comparator.compare(a, b)
            )
            for a, b in found
        ]

    forest: RandomForestMatcher[Any] = RandomForestMatcher(
        comparator.feature_specs, random_state=SEED
    )
    labels = [p.label for p in data.train]
    forest.fit(iter(build(data.train)), [bool(y) for y in labels])
    judged = [j.score for j in forest.forward(iter(build(rows)))]
    if any(s is None for s in judged):
        raise RuntimeError("the forest returned no score for a pair")
    scores = {"string": string(rows), "forest": [float(s) for s in judged if s is not None]}
    return scores, best_cutoff(string(data.train), labels)


def score() -> None:
    """Join all matchers per pair and write the F1 table."""
    sampling = json.loads((OUT / "sampling.json").read_text())
    table: list[dict[str, Any]] = []
    for dataset, noun in NOUNS.items():
        with (OUT / f"{dataset}.pairs.csv").open(newline="") as fh:
            rows = [Pair(r["left"], r["right"], int(r["label"])) for r in csv.DictReader(fh)]
        scores, cutoff = free_scores(load(dataset), rows)
        for model in ("glide", "saif"):
            path = WORK / "gpu" / f"{model}__{dataset}.json"
            if path.exists():
                p = json.loads(path.read_text())["p"]
                scores[f"{model}-2b"] = [p[f"{r.left}|{r.right}"] for r in rows]
            else:
                print(f"missing: {path}")
        names = [m for m in MATCHERS if m in scores]
        with (OUT / f"{dataset}.scores.csv").open("w", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow([*Pair._fields, *names])
            for i, r in enumerate(rows):
                writer.writerow([*r, *(round(scores[m][i], 6) for m in names)])
        weight = sampling[dataset]["non_match_weight"]
        for m in names:
            cut = cutoff if m == "string" else 0.5
            hits = Counter((s >= cut, r.label) for s, r in zip(scores[m], rows, strict=True))
            tp, fp, fn = hits[True, 1], hits[True, 0], hits[False, 1]
            table.append(
                {
                    "dataset": dataset,
                    "type": noun,
                    "matcher": m,
                    "cutoff": round(cut, 4),
                    "pairs": len(rows),
                    "matches": tp + fn,
                    "false_matches": fp,
                    "missed": fn,
                    "f1": round(100 * f1(tp, fp, fn), 1),
                    "f1_weighted": round(100 * f1(tp, fp * weight, fn), 1),
                }
            )
    with (OUT / "f1.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print((OUT / "f1.csv").read_text())
    models = {}
    for path in sorted((WORK / "gpu").glob("*.json")):
        models[path.stem] = {k: v for k, v in json.loads(path.read_text()).items() if k != "p"}
    (OUT / "models.json").write_text(json.dumps(models, indent=1) + "\n")


def places(pairs_dir: Path, answers_dir: Path) -> None:
    """Counts only for GeoER's Singapore validation pairs: its records have no licence."""
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    import geoer_baselines as geo
    from langres.data.geoer import load_pairs

    table = []
    for source in geo.SOURCES:
        train, dev = (
            geo.prepare(load_pairs(pairs_dir / f"{source}_sin_{split}.txt"))
            for split in ("train", "valid")
        )
        forest = RandomForestClassifier(random_state=SEED).fit(train.features, train.match)
        cutoff, _ = geo.best_cutoff(train.names["token_sort"], train.match)
        said = {
            "string": (cutoff / 100, dev.names["token_sort"] >= cutoff),
            "forest": (0.5, forest.predict_proba(dev.features)[:, 1] >= 0.5),
        }
        for model in ("glide", "saif"):
            answers = json.loads(
                (answers_dir / f"{model}__plain__{source}__valid.json").read_text()
            )
            said[f"{model}-2b"] = (0.5, np.array(answers["p"]) >= 0.5)
        for name, (cut, yes) in said.items():
            if len(yes) != len(dev.match):
                raise RuntimeError(f"{source}/{name}: answers and pairs differ in number")
            tp, fp = int((yes & dev.match).sum()), int((yes & ~dev.match).sum())
            fn = int((~yes & dev.match).sum())
            table.append(
                {
                    "dataset": f"geoer/{source}/sin",
                    "type": "place",
                    "matcher": name,
                    "cutoff": round(cut, 4),
                    "pairs": len(yes),
                    "matches": tp + fn,
                    "false_matches": fp,
                    "missed": fn,
                    "f1": round(100 * f1(tp, fp, fn), 1),
                }
            )
    with (OUT / "f1_places.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print((OUT / "f1_places.csv").read_text())


STEPS = {
    "splits": splits,
    "prepare": prepare,
    "score": score,
    "halves": halves,
    "export": export,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("step", choices=(*STEPS, "places"))
    parser.add_argument("--geoer-pairs", type=Path, help="places: folder of GeoER pair files")
    parser.add_argument("--geoer-answers", type=Path, help="places: folder of saved answers")
    args = parser.parse_args()
    if args.step == "places":
        places(args.geoer_pairs, args.geoer_answers)
    else:
        STEPS[args.step]()


if __name__ == "__main__":
    main()
