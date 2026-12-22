"""Tests for the incremental-linking stream and its scorer. All records are invented."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from langres.data.profile_accretion import (
    MAX_SHOWN_MEMBERS,
    StreamBlock,
    StreamRecord,
    block_split,
    load_blocks,
    render_user_prompt,
    run_stream,
    score_stream,
    shown_members,
)


def _block(entities: str) -> StreamBlock:
    """One record per letter; the letter is the true entity."""
    return StreamBlock(
        name="b", records=tuple(StreamRecord(text=f"Firm {e}", entity=e) for e in entities)
    )


def test_load_blocks_keeps_order(tmp_path: Path) -> None:
    raw = [
        {"block": "z", "neighbors": [], "records": [{"text": "Zeta | Oz 1", "siren": "9"}]},
        {
            "block": "a",
            "neighbors": [],
            "records": [{"text": "B | Oz 2", "siren": "2"}, {"text": "A | Oz 3", "siren": "1"}],
        },
    ]
    path = tmp_path / "blocks.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    blocks = load_blocks(path)
    assert [b.name for b in blocks] == ["z", "a"]
    assert [r.entity for r in blocks[1].records] == ["2", "1"]


def test_record_text_is_hidden_from_repr_and_validation_errors() -> None:
    record = StreamRecord(text="Invented Name", entity="42")
    block = StreamBlock(name="42", records=(record,))
    assert "Invented" not in repr(block) and "42" not in repr(block)
    with pytest.raises(ValidationError) as error:
        StreamRecord(text=["Invented Name"], entity="42")  # type: ignore[arg-type]
    assert "Invented" not in str(error.value)


def test_load_blocks_reports_invalid_data_without_its_text(tmp_path: Path) -> None:
    path = tmp_path / "blocks.json"
    record = {"text": ["Invented Name"], "siren": "1"}
    path.write_text(json.dumps([{"block": "b", "records": [record]}]), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid block data") as error:
        load_blocks(path)
    # A ValidationError would still carry the text in errors() and json().
    assert not isinstance(error.value, ValidationError)
    assert error.value.__cause__ is None and error.value.__context__ is None
    assert "Invented" not in str(error.value) and "text" in str(error.value)


def test_block_split_is_fixed() -> None:
    names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    assert [block_split(StreamBlock(name=n, records=())) for n in names] == [
        "heldout",
        "heldout",
        "dev",
        "dev",
        "dev",
        "heldout",
    ]


def test_run_stream_resets_state_for_each_block() -> None:
    seen: list[list[str]] = []

    def make_linker():  # type: ignore[no-untyped-def]
        texts: list[str] = []
        seen.append(texts)

        def link(text: str) -> int:
            texts.append(text)
            return len(texts) - 1

        return link

    assert run_stream([_block("AB"), _block("C")], make_linker) == [[0, 1], [0]]
    assert seen == [["Firm A", "Firm B"], ["Firm C"]]


def test_perfect_linking_has_no_errors() -> None:
    score = score_stream([_block("ABAB")], [[0, 1, 0, 1]])
    assert (score.false_merges, score.missed_links) == (0, 0)
    assert (score.first.correct, score.repeat.correct) == (2, 2)
    assert score.bcubed["f1"] == score.pairwise["f1"] == 1.0


def test_always_new_misses_every_repeat() -> None:
    score = score_stream([_block("AABA")], [[0, 1, 2, 3]])
    assert (score.false_merges, score.missed_links) == (0, 2)
    assert score.repeat.arrivals == 2 and score.first.arrivals == 2


def test_false_merge_into_a_ten_member_entity_counts_once() -> None:
    score = score_stream([_block("A" * 10 + "B")], [[0] * 11])
    assert score.first.false_merges == 1
    assert (score.missed_links, score.mixed_clusters, score.clusters) == (0, 1, 1)
    # Eleven records in one cluster: 45 true pairs, and B paired with each of the ten.
    assert (score.pairwise["tp"], score.pairwise["fp"]) == (45, 10)


def test_cluster_keeps_its_founders_entity_after_a_false_merge() -> None:
    # B is absorbed by A's cluster; B's next record then joins it too, and a third
    # B record starts a cluster of its own.
    score = score_stream([_block("ABBB")], [[0, 0, 0, 1]])
    assert score.first.false_merges == 1
    assert (score.repeat.false_merges, score.repeat.missed_links) == (1, 1)


def test_known_entities_are_scored_apart_from_repeats() -> None:
    score = score_stream([_block("AABB")], [[7, 1, 2, 7]], known=[{7: "A"}])
    assert (score.known.arrivals, score.known.missed_links, score.known.correct) == (2, 1, 1)
    assert (score.first.arrivals, score.first.correct) == (1, 1)
    assert (score.repeat.arrivals, score.repeat.false_merges) == (1, 1)


def test_same_entity_and_cluster_number_in_two_blocks_stay_separate() -> None:
    score = score_stream([_block("A"), _block("A")], [[0], [0]])
    assert score.clusters == 2
    assert score.pairwise["tp"] == score.pairwise["fn"] == 0
    assert score.missed_links == 0


def test_scorer_rejects_incomplete_input() -> None:
    with pytest.raises(ValueError, match="one cluster number per record"):
        score_stream([_block("AB")], [[0]])
    with pytest.raises(ValueError, match="one mapping per block"):
        score_stream([_block("A")], [[0]], known=[])


def test_prompt_numbers_the_members() -> None:
    prompt = render_user_prompt(["Acme | Oz 1", "Acme SA | Oz 1"], "ACME | Oz 2")
    assert prompt.startswith("Known entity — the following 2 record(s) were verified")
    assert "\n1. Acme | Oz 1\n2. Acme SA | Oz 1\n\nNew record: ACME | Oz 2\n\n" in prompt
    assert prompt.endswith("Answer with exactly one word: YES or NO.")


def test_shown_members_keeps_the_founder_and_the_latest() -> None:
    members = [str(i) for i in range(MAX_SHOWN_MEMBERS + 4)]
    assert shown_members(members[:3]) == ["0", "1", "2"]
    shown = shown_members(members)
    assert len(shown) == MAX_SHOWN_MEMBERS
    assert shown[:2] == ["0", "5"] and shown[-1] == "19"
