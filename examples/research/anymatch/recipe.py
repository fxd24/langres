"""The AnyMatch training set, built from langres's miners. No model and no GPU here."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from langres.data.mining import flip_pairs, mine_misclassified_pairs, sample_negative_pairs
from langres.training.finetune import LabeledCandidate

from examples.research.anymatch.prompt import serialize_record

RECORD_PAIRS = 1200  # n_r in the paper
ATTRIBUTE_PAIRS = 600  # n_a in the paper


@dataclass(frozen=True)
class Variant:
    """Which parts of the recipe are on. The default is the paper's main model."""

    mine: bool = True
    attributes: bool = True
    flip: bool = True
    record_pairs: int = RECORD_PAIRS
    attribute_pairs: int = ATTRIBUTE_PAIRS


VARIANTS = {
    "full": Variant(),
    "no_mining": replace(Variant(), mine=False),
    "no_attr": replace(Variant(), attributes=False),
    "no_flip": replace(Variant(), flip=False),
}


@dataclass(frozen=True)
class Example:
    """One training text: two serialized sides, the label and where it came from."""

    left: str
    right: str
    label: int
    source: str
    level: str


def rng(*parts: object) -> random.Random:
    """A generator that depends on every part and on nothing else."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def serialize_side(record: object, columns: Sequence[str]) -> str:
    """Serialize one side of a candidate."""
    return serialize_record([getattr(record, c) for c in columns])


def record_level(
    labeled: Sequence[LabeledCandidate],
    columns: Sequence[str],
    *,
    source: str,
    variant: Variant,
    seed: int,
) -> list[Example]:
    """Record pairs of one dataset: hard matches first, twice as many random non-matches."""
    pairs = list(labeled)
    if len(pairs) > variant.record_pairs:
        # The miner keeps input order, so shuffle first: its cut is then a random sample.
        rng("record", source, seed).shuffle(pairs)
        cap = variant.record_pairs // 3
        positives = (
            mine_misclassified_pairs(pairs, cap=cap, seed=seed)
            if variant.mine
            else [p for p in pairs if p[1]][:cap]
        )
        negatives = [p for p in pairs if not p[1]]
        pairs = positives + sample_negative_pairs(positives + negatives, ratio=2.0, seed=seed)
    if variant.flip:
        pairs = pairs + flip_pairs(pairs)
    return [
        Example(
            serialize_side(c.left, columns),
            serialize_side(c.right, columns),
            int(y),
            source,
            "record",
        )
        for c, y in pairs
    ]


def attribute_level(
    datasets: Mapping[str, tuple[Sequence[LabeledCandidate], Sequence[str]]],
    *,
    cap: int,
    seed: int,
) -> list[Example]:
    """Pairs of single values, grouped by column name over all datasets and balanced."""
    out: list[Example] = []
    for name in sorted({c for _, columns in datasets.values() for c in columns}):
        groups: dict[int, list[Example]] = {0: [], 1: []}
        for source, (labeled, columns) in datasets.items():
            if name not in columns:
                continue
            for candidate, y in labeled:
                left, right = getattr(candidate.left, name), getattr(candidate.right, name)
                if left and right:
                    groups[int(y)].append(
                        Example(
                            serialize_record([left]),
                            serialize_record([right]),
                            int(y),
                            source,
                            f"attribute:{name}",
                        )
                    )
        generator = rng("attribute", name, seed)
        size = min(len(groups[0]), len(groups[1]))
        balanced = generator.sample(groups[0], size) + generator.sample(groups[1], size)
        out += balanced if len(balanced) <= cap else generator.sample(balanced, cap)
    return out
