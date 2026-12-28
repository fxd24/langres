"""How much does ``align_pairs(split=0.2)`` hold out when records appear in many labelled pairs?

Real train splits with their original record ids; twenty seeds. Reads ids and labels only.
Writes ``results/holdout_check.json``.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langres.curation.harvest import _entity_disjoint_split, _UnionFind
from langres.data import _benchmark_utils as _bu

from examples.research.anymatch.data import _DEEPMATCHER, _DEEPMATCHER_URL, _VENDORED, fetch

SPLIT = 0.2


def rows(key: str) -> list[dict[str, str]]:
    if key in _VENDORED:
        return _bu.read_csv_rows(f"langres.data.datasets.{_VENDORED[key]}", "train.csv")
    name = _DEEPMATCHER[key]
    path = fetch(_DEEPMATCHER_URL.format(name=name, file="train"), f"{name}/train.csv")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    out: dict[str, Any] = {}
    for key in (*_VENDORED, *_DEEPMATCHER):
        ids = [(f"a{r['ltable_id']}", f"b{r['rtable_id']}") for r in rows(key)]
        groups = _UnionFind()
        for left, right in ids:
            groups.union(left, right)
        sizes = Counter(groups.find(left) for left, _ in ids)
        aligned: list[Any] = [
            (SimpleNamespace(left=SimpleNamespace(id=a), right=SimpleNamespace(id=b)), True)
            for a, b in ids
        ]
        held = [
            len(_entity_disjoint_split(aligned, split=SPLIT, seed=s)[1]) / len(ids)
            for s in range(20)
        ]
        out[key] = {
            "pairs": len(ids),
            "connected_groups": len(sizes),
            "largest_group_percent": round(100 * max(sizes.values()) / len(ids), 1),
            "held_out_percent_by_seed": sorted(round(100 * h, 1) for h in held),
        }
    path = Path(__file__).with_name("results") / "holdout_check.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for key, value in out.items():
        print(key, value)


if __name__ == "__main__":
    main()
