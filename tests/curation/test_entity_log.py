"""The entity history log: event rules, replay, and what survives a crash."""

import json
import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from langres.curation import entity_log as entity_log_module
from langres.curation.entity_log import (
    EntityEvent,
    EntityLog,
    EntityState,
    Evidence,
    Move,
    replay,
)


def move(record_id: str, before: str | None, after: str | None) -> Move:
    return Move(record_id=record_id, before=before, after=after)


def content(record_id: str) -> dict[str, Any]:
    return {"id": record_id, "name": f"name of {record_id}"}


def add(log: EntityLog, record_id: str, entity_id: str | None = None) -> EntityEvent:
    """A record arrives: a link to ``entity_id``, or a new entity."""
    return log.append(
        "link" if entity_id else "new",
        [move(record_id, None, entity_id or log.next_entity_id())],
        records={record_id: content(record_id)},
    )


def merge(log: EntityLog, source: str, target: str) -> EntityEvent:
    return log.append("merge", [move(r, source, target) for r in log.state.members(source)])


@pytest.fixture
def log() -> EntityLog:
    """a and b are e0, c is e1, d is e2."""
    log = EntityLog()
    add(log, "a")
    add(log, "b", "e0")
    add(log, "c")
    add(log, "d")
    return log


def undo_merge_of_c(log: EntityLog) -> tuple[EntityEvent, EntityEvent]:
    merged = merge(log, "e1", "e0")
    undone = log.append(
        "split",
        [move("c", "e0", "e1")],
        keep_apart=[["a", "b"], ["c"]],
        undoes=merged.seq,
    )
    return merged, undone


# ---------------------------------------------------------------------------
# Event shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"type": "link", "moves": []}, "at least one record"),
        ({"type": "new", "moves": [move("a", None, "e0")] * 2}, "more than once"),
        ({"type": "reject", "moves": []}, "keep_apart"),
        (
            {
                "type": "reject",
                "moves": [move("a", "e0", None)],
                "keep_apart": [["a"], ["b"]],
            },
            "moves nothing",
        ),
        ({"type": "reject", "moves": [], "keep_apart": [["a"]]}, "two or more sides"),
        ({"type": "reject", "moves": [], "keep_apart": [["a"], []]}, "two or more sides"),
        ({"type": "reject", "moves": [], "keep_apart": [["a"], ["a", "b"]]}, "both sides"),
        (
            {"type": "link", "moves": [move("a", None, "e0")], "keep_apart": [["a"], ["b"]]},
            "only a split or a reject",
        ),
        (
            {"type": "link", "moves": [move("a", None, "e0")], "undoes": 0},
            "only a merge or a split",
        ),
        ({"type": "review", "moves": [move("a", None, None)]}, "candidate_entity_ids"),
    ],
)
def test_malformed_events_are_refused(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        EntityEvent(seq=0, **fields)


def test_unknown_event_fields_are_refused_not_dropped() -> None:
    with pytest.raises(ValidationError, match="confidence"):
        EntityEvent.model_validate(
            {
                "seq": 0,
                "type": "new",
                "moves": [{"record_id": "a", "before": None, "after": "e0"}],
                "confidence": 1,
            }
        )


def test_a_score_that_json_cannot_hold_is_refused() -> None:
    with pytest.raises(ValidationError):
        Evidence(score=float("nan"))


# ---------------------------------------------------------------------------
# Arrivals: new, link, review
# ---------------------------------------------------------------------------


def test_new_and_link_give_membership_in_arrival_order(log: EntityLog) -> None:
    assert log.state.members("e0") == ["a", "b"]
    assert log.state.entity_of("c") == "e1"
    assert log.state.entity_ids == ["e0", "e1", "e2"]
    assert log.state.record_ids == ["a", "b", "c", "d"]
    assert "a" in log.state
    assert "zz" not in log.state
    assert [e.seq for e in log.events] == [0, 1, 2, 3]


def test_one_new_event_can_hold_a_whole_group() -> None:
    log = EntityLog()
    log.append(
        "new",
        [move("a", None, "e0"), move("b", None, "e0")],
        records={"a": content("a"), "b": content("b")},
    )
    assert log.state.members("e0") == ["a", "b"]


def test_review_then_placed(log: EntityLog) -> None:
    for record_id in ("x", "y"):
        log.append(
            "review",
            [move(record_id, None, None)],
            records={record_id: content(record_id)},
            evidence=Evidence(
                matched_record_ids=["a", "c"],
                candidate_entity_ids=["e0", "e1"],
                score=0.7,
                threshold=0.8,
                runner_up_entity_id="e1",
                runner_up_score=0.69,
            ),
        )
    assert log.state.in_review == ["x", "y"]
    assert log.state.entity_of("x") is None

    # A person places them: the content is already known and is not sent again.
    log.append("link", [move("x", None, "e1")])
    log.append("new", [move("y", None, log.next_entity_id())])
    assert log.state.in_review == []
    assert log.state.members("e1") == ["c", "x"]
    assert log.state.members("e3") == ["y"]
    assert log.content("y") == content("y")


@pytest.mark.parametrize(
    ("type_", "moves", "message"),
    [
        ("new", [move("x", None, "e0")], "never reused"),
        ("new", [move("x", None, None)], "needs an entity"),
        ("new", [move("x", None, "e8"), move("y", None, "e9")], "one entity"),
        ("link", [move("x", None, "e9")], "does not exist"),
        ("link", [move("x", None, None)], "needs an entity"),
        ("link", [move("a", None, "e1")], "is in 'e0'"),
        ("link", [move("a", "e0", "e1")], "only place records"),
        ("review", [move("a", "e0", None)], "only place records"),
        ("review", [move("x", None, "e0")], "in no entity"),
        ("merge", [move("x", "e0", "e1")], "unknown record"),
        ("merge", [move("x", None, "e1")], "unknown record"),
        ("merge", [move("a", "e0", "e1")], "every member"),
        ("merge", [move("c", "e1", "e1")], "into itself"),
        ("merge", [move("c", "e1", None)], "needs an entity"),
        ("merge", [move("c", "e1", "e9")], "does not exist"),
        ("split", [move("a", "e0", "e1")], "never reused"),
        ("split", [move("a", "e0", None)], "needs an entity"),
        ("split", [move("a", "e0", "e3"), move("c", "e1", "e3")], "one entity"),
        ("split", [move("c", "e1", "e3")], "must stay"),
    ],
)
def test_events_that_contradict_the_state_are_refused(
    log: EntityLog, type_: Any, moves: list[Move], message: str
) -> None:
    evidence = Evidence(candidate_entity_ids=["e0"])
    new = {m.record_id: content(m.record_id) for m in moves if m.record_id not in log.state}
    before = log.events
    with pytest.raises(ValueError, match=message):
        log.append(type_, moves, evidence=evidence, records=new if type_ != "merge" else None)
    assert log.events == before


def test_a_reviewed_record_cannot_be_merged_or_sent_to_review_again(log: EntityLog) -> None:
    evidence = Evidence(candidate_entity_ids=["e0"])
    log.append("review", [move("x", None, None)], records={"x": content("x")}, evidence=evidence)
    with pytest.raises(ValueError, match="in review"):
        log.append("merge", [move("x", None, "e0")])
    with pytest.raises(ValueError, match="already in review"):
        log.append(
            "review", [move("x", None, None)], evidence=Evidence(candidate_entity_ids=["e1"])
        )


def test_evidence_and_keep_apart_must_name_known_ids(log: EntityLog) -> None:
    for evidence in (
        Evidence(matched_record_ids=["e0"]),  # an entity id where a record id belongs
        Evidence(candidate_entity_ids=["e9"]),
        Evidence(runner_up_entity_id="e9"),
    ):
        with pytest.raises(ValueError, match="unknown"):
            log.append(
                "link",
                [move("x", None, "e0")],
                records={"x": content("x")},
                evidence=evidence,
            )
    with pytest.raises(ValueError, match="unknown"):
        log.append("reject", keep_apart=[["a"], ["zz"]])


def test_unknown_ids_raise_on_read(log: EntityLog) -> None:
    for read in (log.state.entity_of, log.state.members, log.state.resolve, log.content):
        with pytest.raises(KeyError, match="zz"):
            read("zz")


# ---------------------------------------------------------------------------
# Merge, split, undo
# ---------------------------------------------------------------------------


def test_a_merged_away_id_resolves_to_the_survivor(log: EntityLog) -> None:
    merge(log, "e1", "e0")
    merge(log, "e0", "e2")
    assert log.state.entity_ids == ["e2"]
    assert log.state.members("e1") == []
    assert [log.state.resolve(e) for e in ("e0", "e1", "e2")] == ["e2", "e2", "e2"]
    with pytest.raises(ValueError, match="'e1' was merged into 'e2'"):
        add(log, "x", "e1")
    # A merged-away id is spent: the next id is a fresh one.
    assert log.next_entity_id() == "e3"


def test_three_entities_merge_in_one_event_and_come_back(log: EntityLog) -> None:
    moves = [move("c", "e1", "e0"), move("d", "e2", "e0")]
    merged = log.append("merge", moves)
    assert log.state.members("e0") == ["a", "b", "c", "d"]
    log.append(
        "split",
        [move("c", "e0", "e1"), move("d", "e0", "e2")],
        keep_apart=[["a", "b"], ["c"], ["d"]],
        undoes=merged.seq,
    )
    assert log.state.entity_ids == ["e0", "e1", "e2"]
    assert log.state.resolve("e1") == "e1"
    assert log.state.are_apart(["c", "d"])


def test_arrival_order_survives_a_merge_and_its_undo(log: EntityLog) -> None:
    merged = merge(log, "e0", "e1")
    assert log.state.members("e1") == ["a", "b", "c"]
    log.append("split", [move("b", "e1", "e0"), move("a", "e1", "e0")], undoes=merged.seq)
    assert log.state.members("e0") == ["a", "b"]


def test_merging_back_and_forth_still_resolves(log: EntityLog) -> None:
    merged = merge(log, "e1", "e0")
    log.append("split", [move("c", "e0", "e1")], undoes=merged.seq)
    merge(log, "e0", "e1")
    assert log.state.resolve("e0") == "e1"
    assert log.state.resolve("e1") == "e1"


def test_an_undone_merge_cannot_recur_unless_keep_apart_is_left_out(log: EntityLog) -> None:
    merged, _ = undo_merge_of_c(log)
    with pytest.raises(ValueError, match="kept apart"):
        merge(log, "e1", "e0")

    other = merge(log, "e2", "e1")
    log.append("split", [move("d", "e1", "e2")], undoes=other.seq)  # no keep_apart
    merge(log, "e2", "e1")
    assert log.state.members("e1") == ["c", "d"]


def test_keep_apart_follows_records_through_later_merges(log: EntityLog) -> None:
    undo_merge_of_c(log)
    merge(log, "e2", "e1")  # d joins c, so d's entity is now on c's side
    with pytest.raises(ValueError, match="kept apart"):
        merge(log, "e1", "e0")
    assert log.state.are_apart(["a", "d", "c"])
    assert not log.state.are_apart(["a", "b"])
    assert not log.state.are_apart(["a", "d"])  # d itself was never ruled out


def test_a_split_keeps_the_member_out_and_undoing_it_lifts_that(log: EntityLog) -> None:
    split = log.append("split", [move("b", "e0", "e3")], keep_apart=[["b"], ["a"]])
    with pytest.raises(ValueError, match="kept apart"):
        merge(log, "e3", "e0")
    log.append("reject", keep_apart=[["b"], ["d"]])
    log.append("merge", [move("b", "e3", "e0")], undoes=split.seq)
    assert log.state.members("e0") == ["a", "b"]
    assert not log.state.are_apart(["a", "b"])
    assert log.state.are_apart(["b", "d"])  # a separate decision, still in force


def test_undoing_an_undo_lifts_its_block(log: EntityLog) -> None:
    _, undone = undo_merge_of_c(log)
    log.append("merge", [move("c", "e1", "e0")], undoes=undone.seq)
    assert log.state.members("e0") == ["a", "b", "c"]
    assert not log.state.are_apart(["a", "c"])


def test_a_reject_blocks_a_match_without_moving_anything(log: EntityLog) -> None:
    log.append("reject", keep_apart=[["c"], ["a"]])
    assert log.state.entity_of("c") == "e1"
    with pytest.raises(ValueError, match="kept apart"):
        merge(log, "e1", "e0")


def test_a_reviewed_record_cannot_be_linked_across_a_reject(log: EntityLog) -> None:
    log.append(
        "review",
        [move("x", None, None)],
        records={"x": content("x")},
        evidence=Evidence(candidate_entity_ids=["e0"]),
    )
    log.append("reject", keep_apart=[["x"], ["a", "b"]])
    with pytest.raises(ValueError, match="kept apart"):
        log.append("link", [move("x", None, "e0")])


def test_keep_apart_must_be_true_when_it_is_recorded(log: EntityLog) -> None:
    with pytest.raises(ValueError, match="kept apart"):
        log.append("reject", keep_apart=[["a"], ["b"]])  # they share e0
    assert not log.state.are_apart(["a", "b"])


def test_records_that_arrived_after_a_merge_can_follow_or_go_to_review(log: EntityLog) -> None:
    merged = merge(log, "e1", "e0")
    add(log, "x", "e0")
    add(log, "y", "e0")
    undone = log.append(
        "split",
        [move("c", "e0", "e1"), move("x", "e0", "e1"), move("y", "e0", None)],
        evidence=Evidence(candidate_entity_ids=["e0", "e1"]),
        undoes=merged.seq,
    )
    assert log.state.members("e1") == ["c", "x"]
    assert log.state.in_review == ["y"]
    # Undoing that undo also takes y back out of review.
    log.append(
        "merge",
        [move("c", "e1", "e0"), move("x", "e1", "e0"), move("y", None, "e0")],
        undoes=undone.seq,
    )
    assert log.state.members("e0") == ["a", "b", "c", "x", "y"]


@pytest.mark.parametrize(
    ("type_", "moves", "undoes", "message"),
    [
        ("split", [move("c", "e0", "e1")], 99, "not an earlier"),
        ("split", [move("c", "e0", "e1")], 0, "not an earlier merge"),
        ("merge", [move("c", "e0", "e1")], 4, "not an earlier split"),
        ("split", [move("b", "e0", "e1")], 4, "put back"),
        ("split", [move("c", "e0", "e1"), move("a", "e0", "e2")], 4, "did not touch"),
        ("split", [move("c", "e0", "e1"), move("d", "e2", "e1")], 4, "did not touch"),
    ],
)
def test_an_undo_must_reverse_exactly_the_event_it_names(
    log: EntityLog, type_: Any, moves: list[Move], undoes: int, message: str
) -> None:
    assert merge(log, "e1", "e0").seq == 4
    with pytest.raises(ValueError, match=message):
        log.append(type_, moves, undoes=undoes)


def test_undo_is_refused_twice_and_after_a_later_change_to_the_same_records(
    log: EntityLog,
) -> None:
    merged, _ = undo_merge_of_c(log)
    log.append("merge", [move("c", "e1", "e2")])
    with pytest.raises(ValueError, match="already undone"):
        log.append("split", [move("c", "e0", "e1")], undoes=merged.seq)

    add(log, "x")
    second = merge(log, "e2", "e3")
    log.append("split", [move("c", "e3", "e4")])
    with pytest.raises(ValueError, match="is in 'e4'"):
        log.append("split", [move("c", "e3", "e2"), move("d", "e3", "e2")], undoes=second.seq)


def test_an_older_merge_can_be_undone_past_an_unrelated_newer_one(log: EntityLog) -> None:
    add(log, "z")
    older = merge(log, "e1", "e0")
    merge(log, "e3", "e2")
    log.append("split", [move("c", "e0", "e1")], undoes=older.seq)
    assert log.state.entity_ids == ["e0", "e1", "e2"]


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


def view(state: EntityState) -> dict[str, Any]:
    return {
        "entities": {e: state.members(e) for e in state.entity_ids},
        "review": state.in_review,
        "next": state.next_entity_id(),
    }


def test_replay_gives_the_live_state_and_any_earlier_one(log: EntityLog) -> None:
    earlier = view(log.state)
    n = len(log.events)
    undo_merge_of_c(log)
    assert view(replay(log.events)) == view(log.state)
    assert view(replay(log.events[:n])) == earlier


def test_replay_refuses_a_repeated_or_missing_event(log: EntityLog) -> None:
    events = log.events
    with pytest.raises(ValueError, match="expected event 1"):
        replay([events[0], events[0]])
    with pytest.raises(ValueError, match="expected event 0"):
        replay(events[1:])


def test_next_entity_id_skips_every_id_ever_used() -> None:
    log = EntityLog()
    for record_id, entity_id in (("a", "e1"), ("b", "p0")):
        log.append(
            "new", [move(record_id, None, entity_id)], records={record_id: content(record_id)}
        )
    assert log.next_entity_id() == "e2"
    assert log.next_entity_id("p") == "p2"
    log.append("new", [move("c", None, "e3")], records={"c": content("c")})
    assert log.next_entity_id() == "e4"


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------


def test_content_is_required_once_for_exactly_the_new_records(log: EntityLog) -> None:
    with pytest.raises(ValueError, match="content"):
        log.append("new", [move("x", None, "e3")])
    with pytest.raises(ValueError, match="content"):
        log.append("merge", [move("c", "e1", "e0")], records={"c": content("c")})


def test_content_can_be_declared_unavailable() -> None:
    """A version 1 anchor store kept only the id of records it had assigned."""
    log = EntityLog()
    log.append("new", [move("old", None, "e0")], records={"old": None})
    assert log.content("old") is None


def test_stored_content_is_isolated_from_the_caller(log: EntityLog) -> None:
    mine = {"id": "x", "tags": ["one"]}
    log.append("new", [move("x", None, "e3")], records={"x": mine})
    mine["tags"].append("two")
    returned = log.content("x")
    assert returned == {"id": "x", "tags": ["one"]}
    returned["tags"].append("three")
    assert log.content("x") == {"id": "x", "tags": ["one"]}


@pytest.mark.parametrize("value", [float("nan"), (1, 2), {1: "a"}, object()])
def test_content_that_would_change_in_json_is_refused(value: Any) -> None:
    log = EntityLog()
    with pytest.raises(ValueError, match="'x'.*JSON"):
        log.append("new", [move("x", None, "e0")], records={"x": {"v": value}})
    assert log.events == ()


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "nested" / "entities.jsonl"


def test_every_append_is_on_disk_when_it_returns(path: Path) -> None:
    log = EntityLog(path)
    assert not path.exists()  # opening writes nothing
    add(log, "a")
    add(log, "bü", "e0")
    again = EntityLog(path)
    assert again.events == log.events
    assert again.content("bü") == content("bü")
    add(again, "c")
    assert EntityLog(path).state.entity_ids == ["e0", "e1"]


def test_the_file_format_is_pinned(path: Path) -> None:
    add(EntityLog(path), "a")
    header, line = path.read_text().splitlines()
    assert json.loads(header) == {"format": "langres-entity-log", "version": 1, "rewrites": 0}
    assert json.loads(line) == {
        "event": {
            "seq": 0,
            "type": "new",
            "moves": [{"record_id": "a", "before": None, "after": "e0"}],
            "evidence": None,
            "keep_apart": [],
            "undoes": None,
        },
        "records": {"a": {"id": "a", "name": "name of a"}},
    }


def test_a_torn_last_line_is_ignored_then_removed_by_the_next_append(path: Path) -> None:
    log = EntityLog(path)
    add(log, "a")
    good = path.read_bytes()
    add(log, "b")
    whole = path.read_bytes()
    # Cut at every byte of the last event, short of its closing brace.
    for cut in range(len(good) + 1, len(whole) - 1):
        path.write_bytes(whole[:cut])
        reopened = EntityLog(path)
        assert reopened.state.record_ids == ["a"]
        assert path.read_bytes() == whole[:cut]  # reading never writes
    add(reopened, "b")
    assert path.read_bytes() == whole


def test_a_last_line_missing_only_its_newline_is_kept(path: Path) -> None:
    log = EntityLog(path)
    add(log, "a")
    add(log, "b")
    path.write_bytes(path.read_bytes()[:-1])
    reopened = EntityLog(path)
    assert reopened.state.record_ids == ["a", "b"]
    add(reopened, "c")
    assert EntityLog(path).state.record_ids == ["a", "b", "c"]


@pytest.mark.parametrize("text", [b"", b'{"format": "langres-ent'])
def test_a_file_torn_before_its_first_event_starts_empty(path: Path, text: bytes) -> None:
    path.parent.mkdir()
    path.write_bytes(text)
    log = EntityLog(path)
    assert log.events == ()
    add(log, "a")
    assert EntityLog(path).state.record_ids == ["a"]


def test_a_damaged_complete_line_is_an_error_not_a_gap(path: Path) -> None:
    log = EntityLog(path)
    add(log, "a")
    add(log, "b")
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0] + b'{"event": \n' + lines[2])
    with pytest.raises(ValueError, match="line 2"):
        EntityLog(path)


def test_a_line_written_twice_is_an_error(path: Path) -> None:
    add(EntityLog(path), "a")
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join([*lines, lines[1]]))
    with pytest.raises(ValueError, match="line 3.*expected event 1"):
        EntityLog(path)


def test_a_line_that_lost_its_content_is_an_error(path: Path) -> None:
    add(EntityLog(path), "a")
    header, line = path.read_text().splitlines()
    path.write_text(f"{header}\n{json.dumps(json.loads(line) | {'records': {}})}\n")
    with pytest.raises(ValueError, match="line 2.*do not match"):
        EntityLog(path)


@pytest.mark.parametrize("version", [2, "1", None])
def test_an_unknown_version_is_refused_and_left_alone(path: Path, version: Any) -> None:
    path.parent.mkdir()
    text = json.dumps({"format": "langres-entity-log", "version": version}) + "\n{}\n"
    path.write_text(text)
    with pytest.raises(ValueError, match="version"):
        EntityLog(path)
    assert path.read_text() == text


@pytest.mark.parametrize("text", ["id,name\n1,x\n", "[]\n", "{}\n", "a note without a newline"])
def test_some_other_file_is_refused(path: Path, text: str) -> None:
    path.parent.mkdir()
    path.write_text(text)
    with pytest.raises(ValueError, match="not an entity log"):
        EntityLog(path)


# -- retries and other writers ----------------------------------------------


def test_content_the_file_could_not_be_read_with_is_refused(path: Path) -> None:
    nested: list[Any] = []
    for _ in range(300):
        nested = [nested]
    log = EntityLog(path)
    add(log, "a")
    for value in ("half a character \ud800", nested):
        with pytest.raises(ValueError, match="could not be read back"):
            log.append("new", [move("b", None, "e1")], records={"b": {"id": "b", "x": value}})
    add(log, "b")
    assert EntityLog(path).content("b") == content("b")


def test_repeating_an_append_returns_the_stored_event(path: Path) -> None:
    log = EntityLog(path)
    first = add(log, "a")
    add(log, "b")
    args: dict[str, Any] = {"records": {"a": content("a")}}
    assert log.append("new", [move("a", None, "e0")], **args) == first
    reject = log.append("reject", keep_apart=[["a"], ["b"]])
    assert log.append("reject", keep_apart=[["a"], ["b"]]) == reject
    assert len(EntityLog(path).events) == 3


def test_a_repeat_with_different_content_is_refused(log: EntityLog) -> None:
    with pytest.raises(ValueError, match="'c' is in 'e1'"):
        log.append("new", [move("c", None, "e1")], records={"c": {"id": "c", "name": "other"}})


def test_retry_after_a_crash_between_write_and_return(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = EntityLog(path)
    add(log, "a")

    def failing_fsync(fd: int) -> None:
        raise OSError("disk went away")

    with monkeypatch.context() as patch:
        patch.setattr(entity_log_module.os, "fsync", failing_fsync)
        with pytest.raises(OSError, match="disk went away"):
            add(log, "b")
    assert log.state.record_ids == ["a"]
    with pytest.raises(ValueError, match="open the log again"):
        add(log, "b")
    reopened = EntityLog(path)
    event = reopened.append("new", [move("b", None, "e1")], records={"b": content("b")})
    assert event.seq == 1
    assert len(EntityLog(path).events) == 2


def test_a_second_writer_is_told_to_reopen(path: Path) -> None:
    first, second = EntityLog(path), EntityLog(path)
    add(first, "a")
    with pytest.raises(ValueError, match="open the log again"):
        add(second, "b")
    assert second.events == ()
    assert EntityLog(path).state.record_ids == ["a"]


def test_a_writer_is_told_to_reopen_after_a_delete_elsewhere(path: Path) -> None:
    first = EntityLog(path)
    add(first, "a")
    second = EntityLog(path)
    first.delete_content("a")
    for write in (lambda: add(second, "b"), lambda: second.delete_content("a")):
        with pytest.raises(ValueError, match="open the log again"):
            write()
    assert EntityLog(path).content("a") is None


def test_a_log_that_disappeared_is_not_started_over(path: Path) -> None:
    log = EntityLog(path)
    add(log, "a")
    path.unlink()
    with pytest.raises(FileNotFoundError):
        add(log, "b")
    assert not path.exists()


def test_a_file_replaced_while_waiting_for_the_lock_is_noticed(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = EntityLog(path)
    add(log, "a")
    same = path.read_bytes()

    def replace_file(fd: int, operation: int) -> None:
        other = path.with_name("other")
        other.write_bytes(same)
        os.replace(other, path)

    monkeypatch.setattr(entity_log_module.fcntl, "flock", replace_file)
    with pytest.raises(ValueError, match="open the log again"):
        add(log, "b")
    assert path.read_bytes() == same


def test_works_without_file_locking(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(entity_log_module, "fcntl", None)
    add(EntityLog(path), "a")
    assert EntityLog(path).state.record_ids == ["a"]


# -- deleting content --------------------------------------------------------


def test_deleting_content_leaves_the_history_and_replay_unchanged(path: Path) -> None:
    log = EntityLog(path)
    add(log, "a")
    add(log, "b", "e0")
    add(log, "c")
    merged = merge(log, "e1", "e0")
    before = view(log.state)

    assert log.delete_content("c") is True
    assert log.delete_content("c") is False

    assert b"name of c" not in path.read_bytes()
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # no temporary copy left
    reopened = EntityLog(path)
    assert reopened.events == log.events
    assert view(reopened.state) == before
    assert reopened.content("c") is None
    assert reopened.content("a") == content("a")
    # Both the instance that deleted and a fresh one can carry on, undo included.
    log.append("split", [move("c", "e0", "e1")], undoes=merged.seq)
    assert EntityLog(path).state.members("e1") == ["c"]


def test_a_retry_does_not_bring_deleted_content_back(log: EntityLog) -> None:
    log.delete_content("c")
    with pytest.raises(ValueError, match="'c' is in 'e1'"):
        log.append("new", [move("c", None, "e1")], records={"c": content("c")})
    assert log.content("c") is None


def test_deleting_content_of_an_unknown_record_raises(log: EntityLog) -> None:
    with pytest.raises(KeyError, match="zz"):
        log.delete_content("zz")


def test_a_failed_delete_changes_nothing(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = EntityLog(path)
    add(log, "a")
    whole = path.read_bytes()

    def failing_replace(source: object, target: object) -> None:
        raise OSError("no")

    with monkeypatch.context() as patch:
        patch.setattr(entity_log_module.os, "replace", failing_replace)
        with pytest.raises(OSError, match="no"):
            log.delete_content("a")
    assert path.read_bytes() == whole
    assert log.content("a") == content("a")
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_deleting_keeps_file_permissions_and_follows_links(path: Path) -> None:
    log = EntityLog(path)
    add(log, "a")
    path.chmod(0o600)
    link = path.with_name("link.jsonl")
    link.symlink_to(path)
    EntityLog(link).delete_content("a")
    assert link.is_symlink()
    assert path.stat().st_mode & 0o777 == 0o600
    assert b"name of a" not in path.read_bytes()


# -- saving ------------------------------------------------------------------


def test_save_writes_an_in_memory_log_that_can_be_carried_on(log: EntityLog, path: Path) -> None:
    undo_merge_of_c(log)
    log.delete_content("d")
    log.save(path)
    opened = EntityLog(path)
    assert opened.events == log.events
    assert [opened.content(r) for r in "abcd"] == [content("a"), content("b"), content("c"), None]
    with pytest.raises(ValueError, match="kept apart"):
        merge(opened, "e1", "e0")
    add(opened, "x", "e1")


def test_save_never_replaces_a_file(log: EntityLog, path: Path) -> None:
    log.save(path)
    whole = path.read_bytes()
    with pytest.raises(FileExistsError):
        EntityLog().save(path)
    assert path.read_bytes() == whole


# ---------------------------------------------------------------------------
# Found in review
# ---------------------------------------------------------------------------


def test_an_undo_cannot_move_a_record_that_was_there_before_the_merge(log: EntityLog) -> None:
    merged = merge(log, "e1", "e0")
    with pytest.raises(ValueError, match="before"):
        log.append("split", [move("c", "e0", "e1"), move("a", "e0", "e1")], undoes=merged.seq)


def test_an_empty_entity_id_follows_the_same_rules() -> None:
    log = EntityLog()
    add(log, "a", None)
    log.append("new", [move("b", None, "")], records={"b": content("b")})
    log.append("link", [move("c", None, "")], records={"c": content("c")})
    with pytest.raises(ValueError, match="never reused"):
        log.append("new", [move("d", None, "")], records={"d": content("d")})
    with pytest.raises(ValueError, match="every member"):
        log.append("merge", [move("b", "", "e0")])


def test_a_repeat_is_refused_once_any_of_its_records_moved_on(log: EntityLog) -> None:
    merged = merge(log, "e0", "e1")
    assert log.append("merge", merged.moves) == merged
    log.append("split", [move("b", "e1", "e9")])
    with pytest.raises(ValueError, match="'b' is in 'e9'|'a' is in 'e1'"):
        log.append("merge", merged.moves)


def test_writing_leaves_other_files_alone(log: EntityLog, path: Path) -> None:
    neighbour = path.with_name(path.name + ".tmp")
    neighbour.parent.mkdir(parents=True, exist_ok=True)
    neighbour.write_text("mine")
    log.save(path)
    EntityLog(path).delete_content("a")
    assert neighbour.read_text() == "mine"
    assert sorted(path.parent.iterdir()) == sorted([path, neighbour])


def test_save_does_not_replace_a_file_created_meanwhile(
    log: EntityLog, path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fsync = os.fsync

    def other_process_saves_first(fd: int) -> None:
        real_fsync(fd)
        if not path.exists():
            path.write_text("theirs")

    monkeypatch.setattr(entity_log_module.os, "fsync", other_process_saves_first)
    with pytest.raises(FileExistsError):
        log.save(path)
    assert path.read_text() == "theirs"
    assert list(path.parent.iterdir()) == [path]
