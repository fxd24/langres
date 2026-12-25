"""Incremental-linking benchmark and prompts from *Growing Clusters Lower the Bar*.

Han, Xu & Tian (arXiv 2611.22485; repo ``xuemian168/profile-accretion``) feed 80
blocks of confusable French supplier records to a matcher one record at a time.
Each record either joins an entity seen earlier in its block or starts a new one.
This module holds the reusable half of the reproduction:

* :func:`load_blocks` reads the blocks in their archived order;
* :func:`run_stream` hands a linker one record text at a time, with fresh state per
  block, so it can see neither later records nor the true entity;
* :func:`score_stream` counts false merges and missed links and adds BCubed and
  pairwise scores;
* :func:`render_user_prompt` rebuilds the paper's prompt.

The linker, the download and the comparison with the published values live in
``examples/research/profile_accretion_replication.py``.

Licence of the data, as the repo states it: the source records are from FOPPA (CC BY 4.0)
and the TED CSV dataset (EU reuse policy), and the authors' own tables are CC BY 4.0
(https://github.com/xuemian168/profile-accretion). No data is shipped: some record strings contain people's names. Records hide their
text and registry number from ``repr`` and from the message of a validation error, and
:func:`load_blocks` reports invalid data by field name only. A ``ValidationError`` from
building a record directly still holds the input in ``errors()`` and ``json()``. The
blocks are not in :mod:`langres.data.registry`,
whose entries are whole-corpus benchmarks without an arrival order.

The prompt wording is from the authors' code: MIT License, Copyright (c) 2026
Huixue Han.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from langres.metrics.metrics import calculate_bcubed_metrics, calculate_pairwise_metrics

__all__ = [
    "MAX_SHOWN_MEMBERS",
    "SYSTEM_PROMPT",
    "ArrivalCounts",
    "StreamBlock",
    "StreamRecord",
    "StreamScore",
    "block_split",
    "load_blocks",
    "render_user_prompt",
    "run_stream",
    "score_stream",
    "shown_members",
]

SYSTEM_PROMPT = (
    "You are an entity-resolution expert for French public-procurement supplier records. "
    "Each record is 'NAME | CITY POSTCODE'. Two records refer to the same legal entity if they "
    "share the same SIREN (different establishments/branches of one company count as the SAME). "
    "Distinct legal entities in the same corporate group (subsidiaries, sister companies, "
    "franchisees) count as DIFFERENT."
)

#: The paper shows the matcher at most this many members of an entity.
MAX_SHOWN_MEMBERS = 16


class StreamRecord(BaseModel):
    """One arriving record: its display text and its true entity."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    text: str = Field(repr=False)
    entity: str = Field(repr=False)


class StreamBlock(BaseModel):
    """One independent stream of records, in arrival order."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    name: str = Field(repr=False)
    records: tuple[StreamRecord, ...]


class ArrivalCounts(BaseModel):
    """What happened to one kind of arrival; ``correct`` is the remainder."""

    arrivals: int = 0
    false_merges: int = 0
    missed_links: int = 0

    @property
    def correct(self) -> int:
        """Arrivals that were neither falsely merged nor missed."""
        return self.arrivals - self.false_merges - self.missed_links


class StreamScore(BaseModel):
    """Counts and cluster metrics pooled over all blocks.

    The three arrival kinds depend only on the data, never on the linker's
    decisions, so their totals are the same for every linker being compared.

    Attributes:
        first: First record of an entity. Correct means it started a new cluster.
        repeat: Later record of an entity that first appeared in this stream.
        known: Record of an entity that was known before the stream started.
        clusters: Clusters that received at least one arrival.
        mixed_clusters: Those whose arrivals belong to more than one true entity.
        bcubed: BCubed precision, recall and F1 over the arrivals.
        pairwise: Pairwise precision, recall and F1 with their counts.
    """

    first: ArrivalCounts
    repeat: ArrivalCounts
    known: ArrivalCounts
    clusters: int
    mixed_clusters: int
    bcubed: dict[str, float]
    pairwise: dict[str, float]

    @property
    def false_merges(self) -> int:
        """Records that joined a cluster founded by a different entity."""
        return self.first.false_merges + self.repeat.false_merges + self.known.false_merges

    @property
    def missed_links(self) -> int:
        """Records that started a new cluster although their entity had been seen."""
        return self.repeat.missed_links + self.known.missed_links


def load_blocks(path: Path) -> list[StreamBlock]:
    """Load the archived ``blocks_e2e.json``, keeping block and record order.

    Raises:
        ValueError: If a value is invalid. It names the field, never the value.
    """
    try:
        return [
            StreamBlock(
                name=block["block"],
                records=tuple(
                    StreamRecord(text=record["text"], entity=record["siren"])
                    for record in block["records"]
                ),
            )
            for block in json.loads(path.read_text(encoding="utf-8"))
        ]
    except ValidationError as error:
        fields = [detail["loc"] for detail in error.errors()]
    # Raised outside the handler, so the original error and its input are not attached.
    raise ValueError(f"invalid block data in {fields}")


def block_split(block: StreamBlock) -> Literal["dev", "heldout"]:
    """Assign a block to development or held-out data by the hash of its name.

    Fixed before any linker was scored on these blocks. Choose settings on ``dev``
    and report ``heldout``; do not change this rule after seeing results.
    """
    digest = hashlib.sha256(f"langres/profile-accretion/v1/{block.name}".encode()).digest()
    return "heldout" if digest[0] % 2 else "dev"


def run_stream(
    blocks: Sequence[StreamBlock], make_linker: Callable[[], Callable[[str], int]]
) -> list[list[int]]:
    """Feed every block to a fresh linker, one record text at a time.

    Args:
        blocks: The streams.
        make_linker: Called once per block. The linker it returns maps a record
            text to a cluster number; a number it has not used yet starts a cluster.

    Returns:
        The cluster number of every record, per block.
    """
    assignments = []
    for block in blocks:
        link = make_linker()
        assignments.append([link(record.text) for record in block.records])
    return assignments


def score_stream(
    blocks: Sequence[StreamBlock],
    assignments: Sequence[Sequence[int]],
    known: Sequence[Mapping[int, str]] | None = None,
) -> StreamScore:
    """Score the cluster chosen for each arriving record.

    A cluster stands for the entity of the record that founded it. Joining a cluster
    founded by a different entity is a false merge. Starting a new cluster although
    the entity is known, or arrived earlier in the block, is a missed link.

    Args:
        blocks: The streams that were linked.
        assignments: Cluster number per record, per block (see :func:`run_stream`).
        known: Clusters that existed before each block started, as cluster number to
            true entity. ``None`` means that every block started empty.

    Raises:
        ValueError: If the assignments do not cover every record exactly once.
    """
    if [len(block.records) for block in blocks] != [len(chosen) for chosen in assignments]:
        raise ValueError("assignments must hold one cluster number per record, per block")
    if known is not None and len(known) != len(blocks):
        raise ValueError("known must hold one mapping per block")

    counts = {kind: ArrivalCounts() for kind in ("first", "repeat", "known")}
    # Block positions are part of every key: an entity can occur in several blocks.
    predicted: dict[tuple[int, int], set[str]] = {}
    gold: dict[tuple[int, str], set[str]] = {}
    entity_of: dict[str, str] = {}
    for position, (block, chosen) in enumerate(zip(blocks, assignments, strict=True)):
        founder = dict(known[position]) if known is not None else {}
        known_entities = set(founder.values())
        seen: set[str] = set()
        for index, (record, cluster) in enumerate(zip(block.records, chosen, strict=True)):
            if record.entity in known_entities:
                kind = "known"
            else:
                kind = "repeat" if record.entity in seen else "first"
            counts[kind].arrivals += 1
            if cluster not in founder:
                founder[cluster] = record.entity
                counts[kind].missed_links += kind != "first"
            elif founder[cluster] != record.entity:
                counts[kind].false_merges += 1
            seen.add(record.entity)

            record_id = f"{position}:{index}"
            entity_of[record_id] = record.entity
            predicted.setdefault((position, cluster), set()).add(record_id)
            gold.setdefault((position, record.entity), set()).add(record_id)

    clusters = list(predicted.values())
    return StreamScore(
        **counts,
        clusters=len(clusters),
        mixed_clusters=sum(len({entity_of[i] for i in members}) > 1 for members in clusters),
        bcubed=calculate_bcubed_metrics(clusters, list(gold.values())),
        pairwise=calculate_pairwise_metrics(clusters, list(gold.values())),
    )


def shown_members(members: Sequence[str]) -> list[str]:
    """The members the paper puts in a prompt: the founder and the most recent ones."""
    if len(members) <= MAX_SHOWN_MEMBERS:
        return list(members)
    return [members[0], *members[-(MAX_SHOWN_MEMBERS - 1) :]]


def render_user_prompt(members: Sequence[str], record: str) -> str:
    """Render the paper's question: does ``record`` belong to the entity of ``members``?"""
    listing = "\n".join(f"{number}. {member}" for number, member in enumerate(members, start=1))
    return (
        f"Known entity — the following {len(members)} record(s) were verified to belong to "
        f"ONE legal entity:\n{listing}\n\n"
        f"New record: {record}\n\n"
        "Does the new record belong to that same legal entity? "
        "Answer with exactly one word: YES or NO."
    )
