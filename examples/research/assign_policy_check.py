"""Run the shipped ``assign`` on the development blocks, with and without a policy. $0.

``assign_linking_study.py`` chose the rule with its own small linker. This runs the real
``AnchorStore`` on the same 45 blocks and must give the study's numbers for the same
settings. Held-out blocks are dropped when the data is loaded and there is no option to
score them.

Usage::

    python examples/research/assign_policy_check.py --cache-dir tmp/profile_accretion
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))

from assign_linking_study import Counts, parts, tally, total  # noqa: E402
from profile_accretion_replication import fetch  # noqa: E402

from langres.core import Clusterer, Resolver  # noqa: E402
from langres.core.blockers import AllPairsBlocker  # noqa: E402
from langres.core.comparators import StringComparator  # noqa: E402
from langres.core.matchers import WeightedAverageMatcher  # noqa: E402
from langres.curation.assign_policy import AssignPolicy  # noqa: E402
from langres.data.profile_accretion import StreamBlock, block_split, load_blocks  # noqa: E402


class Supplier(BaseModel):
    """One record of the stream."""

    id: str
    name: str
    location: str


class Run(NamedTuple):
    """One row of the report."""

    label: str
    location_weight: float
    threshold: float
    policy: AssignPolicy | None
    answer: bool = False  # a person settles each review, always correctly


RUNS = [
    Run("before (no policy), any scorer", 1.0, 0.7, None),
    Run("equal weights, 0.7", 1.0, 0.7, AssignPolicy()),
    Run("equal weights, 0.7, review from 0.5, unanswered", 1.0, 0.7, AssignPolicy(review_from=0.5)),
    Run(
        "equal weights, 0.7, review from 0.5, answered",
        1.0,
        0.7,
        AssignPolicy(review_from=0.5),
        True,
    ),
    Run("name only, 0.88", 0.0, 0.88, AssignPolicy()),
    Run("name only, 0.88, review from 0.68, unanswered", 0.0, 0.88, AssignPolicy(review_from=0.68)),
    Run(
        "name only, 0.88, review from 0.68, answered",
        0.0,
        0.88,
        AssignPolicy(review_from=0.68),
        True,
    ),
]


def link(block: StreamBlock, run: Run) -> Counts:
    """Send one block through ``assign``, starting from an empty store."""
    comparator = StringComparator.from_schema(Supplier, weights={"location": run.location_weight})
    store = Resolver(
        blocker=AllPairsBlocker(schema=Supplier),
        comparator=comparator,
        matcher=WeightedAverageMatcher(comparator.feature_specs),
        clusterer=Clusterer(threshold=run.threshold),
    ).build_anchor_store([], policy=run.policy)
    cluster_of: dict[str, int] = {}
    founded: dict[str, str] = {}  # true entity -> the first cluster it started
    chosen, asked = [], []
    for position, record in enumerate(block.records):
        name, location = parts(record.text)
        delta = store.assign({"id": str(position), "name": name, "location": location})
        asked.append(delta.type == "review")
        if delta.type == "review" and run.answer:
            delta = store.place(delta.record_id, founded.get(record.entity))
        # Without an answer the record is in no entity: count it as one of its own.
        cluster = delta.entity_id or f"review {position}"
        if delta.entity_id is not None and cluster not in cluster_of:
            founded.setdefault(record.entity, cluster)
        chosen.append(cluster_of.setdefault(cluster, len(cluster_of)))
    return tally([record.entity for record in block.records], chosen, asked)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("tmp/profile_accretion"))
    args = parser.parse_args(argv)
    logging.disable(logging.WARNING)
    blocks = [
        block
        for block in load_blocks(fetch(args.cache_dir, "data/raw/blocks_e2e.json"))
        if block_split(block) == "dev"
    ]
    print(f"{len(blocks)} development blocks, {sum(len(b.records) for b in blocks)} records\n")
    print("| Setting | False merges | Missed links | Sent to review | BCubed F1 |")
    print("|---|---:|---:|---:|---:|")
    for run in RUNS:
        row = total([link(block, run) for block in blocks])
        print(
            f"| {run.label} | {row['false_merges']} | {row['missed']} | {row['reviewed']} "
            f"| {row['bcubed_f1'] * 100:.1f} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
