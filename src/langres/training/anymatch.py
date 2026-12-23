"""The AnyMatch training set: which labelled pairs a small model learns matching from.

:func:`anymatch_pairs` builds it from one or more labelled datasets, after the AnyMatch paper
(arXiv 2409.04073). Train :class:`~langres.core.matchers.sequence_classifier.SequenceClassifierMatcher`
on the result::

    train, valid = anymatch_pairs(
        {"products": (products, product_labels), "customers": (customers, customer_labels)}
    )
    matcher = SequenceClassifierMatcher("openai-community/gpt2")
    matcher.fit(*zip(*train), valid=valid)

Because the matcher reads values and not column names, the datasets can have different columns,
and the matcher can be used on records with yet other columns.

A dataset with more than 1,200 labelled pairs needs scikit-learn (the ``[trained]`` extra) to
find its hard matches.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeAlias

from pydantic import BaseModel

from langres.core.matchers.sequence_classifier import require_matches_and_non_matches, set_aside
from langres.curation.harvest import AlignedSplit, Correction, LabeledPair
from langres.data.mining import (
    flip_pairs,
    mine_misclassified_pairs,
    named_rng,
    pairs_from_labels,
    sample_negative_pairs,
    value_pairs,
)
from langres.training.finetune import LabeledCandidate

__all__ = ["LabeledSource", "anymatch_pairs"]

logger = logging.getLogger(__name__)

#: One labelled dataset: its records and labels, or candidates that are already aligned.
LabeledSource: TypeAlias = (
    AlignedSplit[Any]
    | tuple[
        Sequence[dict[str, Any] | BaseModel],
        str | Path | Sequence[LabeledPair] | Sequence[Correction],
    ]
)

#: Matches and non-matches per dataset, and pairs of single values per column name (the paper).
MATCHES = 400
NON_MATCHES_PER_MATCH = 2
VALUE_PAIRS = 600


def anymatch_pairs(
    sources: Mapping[str, LabeledSource],
    *,
    valid: Mapping[str, LabeledSource] | None = None,
    seed: int = 0,
) -> tuple[list[LabeledCandidate], list[LabeledCandidate]]:
    """Build the pairs to train on and the pairs that decide when to stop.

    From each dataset: up to 400 matches, those that a random forest gets wrong first, and twice
    as many random non-matches; a dataset with 1,200 pairs or fewer is used whole. Every pair is
    also used in the other order. From all datasets together: up to 600 pairs of single values
    per column name.

    Args:
        sources: The labelled datasets by name. The name decides which pairs are drawn and is
            put in front of the record ids, so equal ids in two datasets stay different.
        valid: Pairs that decide when to stop, in the same form. By default a tenth of the
            matches and non-matches of each dataset, taken out before anything else
            (:func:`~langres.core.matchers.sequence_classifier.set_aside`). Records can be on
            both sides, so do not report a score on these pairs as quality.
        seed: Fixes every random choice.

    Returns:
        ``(train, valid)``.

    Raises:
        ValueError: If a dataset has only matches or only non-matches, if a label names an
            unknown record, or if there is nothing to decide early stopping with.
    """
    rest: dict[str, list[LabeledCandidate]] = {}
    held: list[LabeledCandidate] = []
    for name, source in sources.items():
        pairs = _labelled_pairs(name, source)
        require_matches_and_non_matches((y for _, y in pairs), f"dataset {name!r}")
        if valid is None:
            pairs, taken = set_aside(pairs, seed=seed)
            held += taken
        rest[name] = pairs
    for name, source in (valid or {}).items():
        held += _labelled_pairs(name, source)
    require_matches_and_non_matches(
        (y for _, y in held),
        "Nothing to decide early stopping with (add labels or pass valid=)",
    )

    train = [pair for name, pairs in rest.items() for pair in _record_pairs(name, pairs, seed)]
    n_records = len(train)
    train += value_pairs([p for pairs in rest.values() for p in pairs], cap=VALUE_PAIRS, seed=seed)
    logger.info(
        "anymatch_pairs: %d record pairs, %d value pairs, %d pairs for early stopping",
        n_records,
        len(train) - n_records,
        len(held),
    )
    return train, held


def _record_pairs(name: str, pairs: list[LabeledCandidate], seed: int) -> list[LabeledCandidate]:
    """Hard matches first, twice as many random non-matches, and all of it flipped."""
    if len(pairs) > MATCHES * (1 + NON_MATCHES_PER_MATCH):
        # The miner keeps the input order, so shuffle first: its cut is then a random sample.
        pairs = list(pairs)
        named_rng("record", name, seed).shuffle(pairs)
        matches = mine_misclassified_pairs(pairs, cap=MATCHES, seed=seed)
        non_matches = [pair for pair in pairs if not pair[1]]
        pairs = matches + sample_negative_pairs(
            matches + non_matches, ratio=NON_MATCHES_PER_MATCH, seed=seed
        )
    return pairs + flip_pairs(pairs)


def _labelled_pairs(name: str, source: LabeledSource) -> list[LabeledCandidate]:
    """The pairs of one dataset, with its name in front of the record ids."""
    if isinstance(source, AlignedSplit):
        pairs = list(zip(source.candidates, source.labels, strict=True))
    else:
        try:
            pairs = pairs_from_labels(*source)
        except ValueError as exc:
            raise ValueError(f"dataset {name!r}: {exc}") from exc

    def named(record: Any) -> Any:
        return record.model_copy(update={"id": f"{name}:{record.id}"})

    return [
        (c.model_copy(update={"left": named(c.left), "right": named(c.right)}), label)
        for c, label in pairs
    ]
