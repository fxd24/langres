"""``assign`` with an :class:`AssignPolicy`, and proof that nothing changes without one."""

import json
import logging
from collections.abc import Iterator
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from langres.core import (
    Clusterer,
    CompanySchema,
    ERCandidate,
    Matcher,
    PairwiseJudgement,
    Resolver,
)
from langres.core.blockers import AllPairsBlocker
from langres.core.blockers.vector import VectorBlocker
from langres.core.embeddings import FakeEmbedder
from langres.core.indexes.vector_index import FAISSIndex, FakeVectorIndex
from langres.core.matchers import EmbeddingScoreMatcher
from langres.core.spend import BudgetExceeded
from langres.curation.anchor_store import AnchorStore, history_digest
from langres.curation.assign_policy import AssignPolicy
from langres.curation.entity_log import EntityLog, Evidence, Move, replay

ACME = {"id": "1", "name": "Acme Tools", "address": "1 Main St"}
ACME_2 = {"id": "2", "name": "Acme Tools", "address": "1 Main St."}
ZENITH = {"id": "3", "name": "Zenith Bank", "address": "9 Far Rd"}
BATCH = [ACME, ACME_2, ZENITH]
ORBIT = {"name": "Orbit Foods", "address": "77 Hill Ave"}

#: Score by the two names, new record first; a missing pair scores 0.
Verdict = float | bool | str | None


class TableMatcher(Matcher[CompanySchema]):
    """Answers from a table: a score, a yes/no, ``None`` to abstain, "drop" for no answer."""

    def __init__(self, table: dict[tuple[str, str], Verdict], cost: float = 0.0) -> None:
        self.table = table
        self.cost = cost
        self.calls = 0

    def forward(
        self, candidates: Iterator[ERCandidate[CompanySchema]]
    ) -> Iterator[PairwiseJudgement]:
        for pair in candidates:
            self.calls += 1
            verdict = self.table.get((pair.left.name, pair.right.name), 0.0)
            if verdict == "drop":
                continue
            decided = isinstance(verdict, bool)
            yield PairwiseJudgement(
                left_id=pair.left.id,
                right_id=pair.right.id,
                decision=verdict if decided else None,
                score=None if decided else verdict,
                score_type="heuristic",
                decision_step="table",
                provenance={"cost_usd": self.cost},
            )


def named(name: str, record_id: str | None = None) -> dict[str, Any]:
    return {"id": record_id or name, "name": name}


def table_store(
    anchors: str,
    table: dict[tuple[str, str], Verdict],
    *,
    review_from: float | None = None,
    **resolver: Any,
) -> AnchorStore:
    """A store with one entity per letter of ``anchors``: e0, e1, ..."""
    model = Resolver(
        blocker=AllPairsBlocker(schema=CompanySchema),
        comparator=None,
        matcher=TableMatcher(table),
        clusterer=Clusterer(threshold=0.7),
        **resolver,
    )
    return model.build_anchor_store(
        [named(a) for a in anchors], policy=AssignPolicy(review_from=review_from)
    )


def string_resolver() -> Resolver:
    return Resolver.from_schema(CompanySchema, matcher="string", threshold=0.6)


def string_store(batch: list[dict[str, Any]] = BATCH, **policy: Any) -> AnchorStore:
    return AnchorStore.build(string_resolver(), batch, policy=AssignPolicy(**policy))


def vector_resolver(k_neighbors: int = 10, threshold: float = 0.99) -> Resolver:
    return Resolver(
        blocker=VectorBlocker(
            vector_index=FAISSIndex(embedder=FakeEmbedder(), metric="cosine"),
            schema=CompanySchema,
            text_field="name",
            k_neighbors=k_neighbors,
        ),
        comparator=None,
        matcher=EmbeddingScoreMatcher(threshold=threshold),
        clusterer=Clusterer(threshold=threshold),
    )


def snapshot(store: AnchorStore) -> tuple[Any, ...]:
    assert store.log is not None
    return store.log.events, store.assignments, store.log.state.in_review


# --- Without a policy nothing changes ------------------------------------------------

#: Written by langres before policies existed, for BATCH plus two assigned records.
VERSION_1 = """{
  "store_version": "1",
  "entity_prefix": "e",
  "next_ordinal": 3,
  "anchor_ids": [
    "1",
    "2",
    "3"
  ],
  "records": {
    "1": {
      "id": "1",
      "name": "Acme Tools",
      "address": "1 Main St"
    },
    "2": {
      "id": "2",
      "name": "Acme Tools",
      "address": "1 Main St."
    },
    "3": {
      "id": "3",
      "name": "Zenith Bank",
      "address": "9 Far Rd"
    }
  },
  "assignments": {
    "1": "e0",
    "2": "e0",
    "3": "e1",
    "4": "e0",
    "5": "e2"
  }
}"""


@pytest.fixture
def version_1(tmp_path: Path) -> Path:
    path = tmp_path / "old"
    string_resolver().save(path / "resolver")
    (path / "anchor_store.json").write_text(VERSION_1)
    return path


def test_without_a_policy_the_saved_file_is_the_same_to_the_byte(tmp_path: Path) -> None:
    store = AnchorStore.build(string_resolver(), BATCH)
    linked = store.assign({**ACME, "id": "4"})
    new = store.assign({**ORBIT, "id": "5"})
    store.save(tmp_path / "s")

    assert (tmp_path / "s" / "anchor_store.json").read_text() == VERSION_1
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == ["anchor_store.json", "resolver"]
    assert store.log is None
    # The one addition: ``evidence``, always ``None`` without a policy (see CHANGELOG).
    assert linked.model_dump() == {
        "type": "link",
        "record_id": "4",
        "entity_id": "e0",
        "matched_anchor_ids": ["1", "2"],
        "score": 1.0,
        "reasoning": "linked to existing entity via 2 matched anchor(s)",
        "evidence": None,
    }
    assert (new.type, new.entity_id, new.evidence) == ("new", "e2", None)


def test_without_a_policy_a_version_1_store_loads_as_before(version_1: Path) -> None:
    store = AnchorStore.load(version_1)

    assert store.log is None
    assert store.assignments == {"1": "e0", "2": "e0", "3": "e1", "4": "e0", "5": "e2"}
    # Still not searchable: records assigned later are only remembered by id.
    assert store.assign({**ORBIT, "id": "6"}).type == "new"
    store.save(version_1)
    assert json.loads((version_1 / "anchor_store.json").read_text())["store_version"] == "1"


def test_place_needs_a_policy() -> None:
    with pytest.raises(RuntimeError, match="AssignPolicy"):
        AnchorStore.build(string_resolver(), BATCH).place("1", "e0")


# --- Growing ---------------------------------------------------------------------------


def test_a_batch_gets_the_same_entity_ids_with_and_without_a_policy() -> None:
    plain = AnchorStore.build(string_resolver(), BATCH)
    store = string_store()

    assert store.assignments == plain.assignments == {"1": "e0", "2": "e0", "3": "e1"}
    assert store.entity_ids == plain.entity_ids
    assert store.log is not None
    assert store.log.state.record_ids == ["1", "2", "3"]
    assert store.log.content("1") == ACME


def test_records_added_later_are_searchable() -> None:
    store = string_store([])

    first, second, third = (store.assign({**ORBIT, "id": i}) for i in "abc")

    assert (first.type, second.type, third.type) == ("new", "link", "link")
    assert first.entity_id == second.entity_id == third.entity_id == "e0"
    assert third.matched_anchor_ids == ["a", "b"]


def test_every_record_gives_exactly_one_event_with_its_full_content() -> None:
    store = string_store()
    assert store.log is not None
    before = len(store.log.events)
    record = {**ORBIT, "id": "9", "not_in_the_schema": {"kept": [1, 2]}}

    delta = store.assign(record)

    (event,) = store.log.events[before:]
    assert event.type == delta.type == "new"
    assert event.moves == (Move(record_id="9", before=None, after=delta.entity_id),)
    assert event.evidence == delta.evidence
    assert store.log.content("9") == record


def test_resolver_assign_uses_the_policy() -> None:
    resolver = string_resolver()
    resolver.build_anchor_store([], policy=AssignPolicy())
    resolver.assign({**ORBIT, "id": "a"})
    assert resolver.assign({**ORBIT, "id": "b"}).type == "link"


# --- Choosing -------------------------------------------------------------------------


def test_the_best_match_wins_over_the_oldest_and_the_others_are_listed() -> None:
    store = table_store("ABC", {("X", "A"): 0.8, ("X", "B"): 0.95, ("X", "C"): 0.1})

    delta = store.assign(named("X"))

    assert (delta.type, delta.entity_id, delta.score) == ("link", "e1", 0.95)
    assert delta.evidence is not None
    assert delta.evidence.model_dump() == {
        "matched_record_ids": ("A", "B"),
        "candidate_entity_ids": ("e1", "e0"),
        "score": 0.95,
        "threshold": 0.7,
        "runner_up_entity_id": "e0",
        "runner_up_score": 0.8,
    }
    assert store.entity_ids == {"e0", "e1", "e2"}  # nothing was merged


def test_equal_scores_go_to_the_oldest_entity() -> None:
    store = table_store("AB", {("X", "A"): 0.8, ("X", "B"): 0.8})
    assert store.assign(named("X")).entity_id == "e0"


@pytest.mark.parametrize(
    ("score", "expected"), [(0.7, "link"), (0.69, "review"), (0.5, "review"), (0.49, "new")]
)
def test_the_limits_are_inclusive(score: float, expected: str) -> None:
    store = table_store("A", {("X", "A"): score}, review_from=0.5)
    delta = store.assign(named("X"))
    assert delta.type == expected
    assert delta.score == score
    assert delta.evidence is not None and delta.evidence.threshold == 0.7


def test_an_explicit_no_is_never_sent_to_review() -> None:
    store = table_store("AB", {("X", "A"): False, ("X", "B"): False}, review_from=0.0)
    delta = store.assign(named("X"))
    assert (delta.type, delta.score) == ("new", None)


def test_an_explicit_yes_links_without_inventing_a_score() -> None:
    store = table_store("AB", {("X", "A"): False, ("X", "B"): True})
    delta = store.assign(named("X"))
    assert (delta.type, delta.entity_id, delta.score) == ("link", "e1", None)


def test_the_judges_calibrator_is_applied_before_the_threshold() -> None:
    class Halve:
        def fit_calibrator(self, scores: Any, labels: Any) -> None: ...

        def transform(self, scores: Any) -> list[float]:
            return [score / 2 for score in scores]

    store = table_store("AB", {("X", "A"): 1.0, ("X", "B"): True}, calibrator=Halve())
    delta = store.assign(named("X"))
    assert (delta.entity_id, delta.matched_anchor_ids) == ("e1", ["B"])
    assert delta.evidence is not None and delta.evidence.runner_up_score == 0.5


# --- Review ---------------------------------------------------------------------------


def test_review_lists_every_possible_entity_and_keeps_the_record_out_of_search() -> None:
    table: dict[tuple[str, str], Verdict] = {
        ("X", "A"): 0.55,
        ("X", "B"): 0.65,
        ("X", "C"): 0.2,
        ("Y", "X"): 1.0,
    }
    store = table_store("ABC", table, review_from=0.5)

    delta = store.assign(named("X"))

    assert (delta.type, delta.entity_id) == ("review", None)
    assert delta.evidence is not None
    assert delta.evidence.candidate_entity_ids == ("e1", "e0")
    assert store.log is not None and store.log.state.in_review == ["X"]
    assert store.entity_id_of("X") is None
    assert "X" not in store.assignments
    assert store.assign(named("Y")).type == "new"  # X would have matched

    placed = store.place("X", "e1")
    assert (placed.type, placed.entity_id) == ("link", "e1")
    assert store.assign(named("Y", "Y2")).entity_id == "e1"


@pytest.mark.parametrize("silence", [None, "drop"])
def test_an_abstention_never_becomes_new(silence: Verdict) -> None:
    store = table_store("AB", {("X", "A"): 0.1, ("X", "B"): silence})
    delta = store.assign(named("X"))
    assert (delta.type, delta.entity_id) == ("review", None)
    assert delta.evidence is not None and delta.evidence.candidate_entity_ids == ("e1",)


def test_a_clear_match_stands_although_another_comparison_abstained() -> None:
    store = table_store("AB", {("X", "A"): None, ("X", "B"): 0.9})
    delta = store.assign(named("X"))
    assert (delta.type, delta.entity_id) == ("link", "e1")
    assert delta.evidence is not None
    assert delta.evidence.candidate_entity_ids == ("e1", "e0")
    assert (delta.evidence.runner_up_entity_id, delta.evidence.runner_up_score) == ("e0", None)


@pytest.mark.parametrize("other_side", [0.9, 0.6, None])
def test_possible_matches_on_both_sides_of_a_keep_apart_go_to_review(other_side: Verdict) -> None:
    store = table_store("ABC", {("X", "A"): 1.0, ("X", "B"): other_side}, review_from=0.5)
    assert store.log is not None
    store.log.append("reject", keep_apart=[["A"], ["B"]])

    delta = store.assign(named("X"))

    assert delta.type == "review"
    assert delta.evidence is not None
    assert delta.evidence.candidate_entity_ids == ("e0", "e1")


def test_a_keep_apart_counts_for_later_members_of_the_two_entities() -> None:
    table = {("A2", "A"): 1.0, ("B2", "B"): 1.0, ("X", "A2"): 1.0, ("X", "B2"): 1.0}
    store = table_store("AB", dict(table))
    assert store.log is not None
    store.log.append("reject", keep_apart=[["A"], ["B"]])
    assert [store.assign(named(n)).entity_id for n in ("A2", "B2")] == ["e0", "e1"]

    assert store.assign(named("X")).type == "review"


def test_a_match_on_one_side_of_a_keep_apart_is_linked() -> None:
    store = table_store("AB", {("X", "A"): 1.0})
    assert store.log is not None
    store.log.append("reject", keep_apart=[["A"], ["B"]])
    assert store.assign(named("X")).entity_id == "e0"


# --- Placing --------------------------------------------------------------------------


def test_place_as_a_new_entity_and_repeating_the_answer() -> None:
    store = table_store("AB", {("X", "A"): None})
    store.assign(named("X"))

    first = store.place("X", None)

    assert (first.type, first.entity_id) == ("new", "e2")
    before = snapshot(store)
    assert store.place("X", None).entity_id == "e2"
    assert store.place("X", "e2").entity_id == "e2"
    assert snapshot(store) == before
    with pytest.raises(ValueError, match="already in 'e2'"):
        store.place("X", "e0")


def test_place_refuses_unknown_records_and_entities() -> None:
    store = table_store("A", {("X", "A"): None})
    store.assign(named("X"))
    with pytest.raises(KeyError, match="unknown record"):
        store.place("nobody", "e0")
    with pytest.raises(ValueError, match="does not exist"):
        store.place("X", "e99")
    assert store.log is not None and store.log.state.in_review == ["X"]


# --- Repeats, undo and errors -----------------------------------------------------------


def test_repeating_a_record_returns_its_decision_without_scoring_it_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = table_store("AB", {("X", "A"): None, ("Y", "B"): 0.9})
    originals = [store.assign(named(n)) for n in ("X", "Y", "Z")]
    before = snapshot(store)
    calls = store._resolver.module.calls  # type: ignore[attr-defined]

    repeats = [store.assign(named(n)) for n in ("X", "Y", "Z")]

    assert [d.type for d in repeats] == ["review", "link", "new"]
    for original, repeat in zip(originals, repeats, strict=True):
        assert repeat.reasoning == "record id already assigned"
        assert repeat.model_copy(update={"reasoning": original.reasoning}) == original
    assert snapshot(store) == before
    assert store._resolver.module.calls == calls  # type: ignore[attr-defined]
    assert not caplog.records

    # Other content under a known id is not stored; say so instead of losing it silently.
    with caplog.at_level(logging.WARNING):
        store.assign({**named("Y"), "address": "secret street"})
    assert "'Y'" in caplog.text and "secret street" not in caplog.text
    assert snapshot(store) == before


def test_a_repeat_names_the_entity_the_record_is_in_today() -> None:
    store = table_store("AB", {("X", "B"): 0.9})
    assert store.log is not None
    assert store.assign(named("X")).entity_id == "e1"
    store.log.append("merge", [Move(record_id=r, before="e1", after="e0") for r in ("B", "X")])

    repeat = store.assign(named("X"))

    assert (repeat.type, repeat.entity_id) == ("link", "e0")
    assert store.entity_ids == {"e0"}


def test_undoing_a_merge_changes_what_later_records_are_compared_with() -> None:
    store = table_store("AB", {("X", "A"): 0.9, ("X", "B"): 0.8, ("Y", "B"): 0.9})
    assert store.log is not None
    merged = store.log.append("merge", [Move(record_id="B", before="e1", after="e0")])
    store.log.append(
        "split",
        [Move(record_id="B", before="e0", after="e1")],
        keep_apart=[["A"], ["B"]],
        undoes=merged.seq,
    )
    assert store.assign(named("X")).type == "review"
    assert store.assign(named("Y")).entity_id == "e1"


def test_running_out_of_budget_writes_nothing_and_can_be_retried() -> None:
    store = table_store("AB", {("X", "B"): 0.9}, budget_usd=0.5)
    before = snapshot(store)
    store._resolver.module.cost = 0.6  # type: ignore[attr-defined]

    with pytest.raises(BudgetExceeded):
        store.assign(named("X"))

    assert snapshot(store) == before
    assert store.entity_id_of("X") is None


def test_a_failing_judge_writes_nothing() -> None:
    store = table_store("A", {})
    before = snapshot(store)

    def broken(candidates: Any) -> Any:
        raise ConnectionError("no network")

    store._resolver.module.forward = broken  # type: ignore[method-assign]
    with pytest.raises(ConnectionError):
        store.assign(named("X"))
    assert snapshot(store) == before


def test_replaying_the_log_gives_the_live_entities() -> None:
    store = string_store()
    for i in range(4):
        store.assign({**ORBIT, "id": f"o{i}"})
    assert store.log is not None
    state = replay(store.log.events)
    assert {r: state.entity_of(r) for r in state.record_ids} == store.assignments


# --- Record content ----------------------------------------------------------------------


class Contract(BaseModel):
    id: str
    name: str
    signed: date | None = None
    value: Decimal | None = None
    note: Any = None


def contract_store(batch: list[dict[str, Any]]) -> AnchorStore:
    resolver = Resolver.from_schema(Contract, matcher="string", threshold=0.6)
    return resolver.build_anchor_store(batch, policy=AssignPolicy())


def test_dates_and_decimals_are_stored_as_text_the_schema_reads_back(tmp_path: Path) -> None:
    first = {"id": "1", "name": "Lease", "signed": date(2026, 1, 2), "value": Decimal("1.10")}
    store = contract_store([first])
    store.assign({**first, "id": "2", "seen": datetime(2026, 1, 2, 3, 4), "tags": ("a", "b")})

    store.save(tmp_path / "s")

    log = EntityLog(tmp_path / "s" / "entities.jsonl")
    assert log.content("1") == {**first, "signed": "2026-01-02", "value": "1.10"}
    content = log.content("2")
    assert content is not None
    assert (content["seen"], content["tags"]) == ("2026-01-02T03:04:00", ["a", "b"])


@pytest.mark.parametrize(
    "field",
    [
        {"note": float("nan")},  # JSON has no NaN
        {"note": date(2026, 1, 2)},  # `Any` would read it back as text, not as a date
        {"note": object()},
        {"extra": "\ud800"},  # half a surrogate pair cannot be written
    ],
)
def test_content_that_cannot_be_kept_is_refused_before_anything_is_scored(
    field: dict[str, Any],
) -> None:
    store = contract_store([{"id": "1", "name": "Lease"}])
    before = snapshot(store)
    record = {"id": "2", "name": "Private Name", **field}

    def never(candidates: Any) -> Any:
        raise AssertionError("scored a record that cannot be stored")

    store._resolver.module.forward = never  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="record '2'") as caught:
        store.assign(record)
    assert "Private Name" not in str(caught.value)
    assert snapshot(store) == before
    with pytest.raises(ValueError, match="record '2'"):
        store._resolver.build_anchor_store([record], policy=AssignPolicy())


def test_a_batch_with_repeated_ids_is_refused() -> None:
    with pytest.raises(ValueError, match="unique record ids"):
        string_store([ACME, ACME])


# --- Saving -----------------------------------------------------------------------------


def test_save_and_load_keep_everything(tmp_path: Path) -> None:
    store = string_store(review_from=0.3)
    store.assign({**ORBIT, "id": "o"})
    store.assign({"id": "r", "name": "Acme Foods", "address": "5 Long Rd"})
    assert store.log is not None and store.log.state.in_review == ["r"]
    before = snapshot(store)

    store.save(tmp_path / "s")
    loaded = AnchorStore.load(tmp_path / "s")

    assert snapshot(loaded) == snapshot(store) == before
    assert loaded.policy == AssignPolicy(review_from=0.3)
    assert loaded.assign({**ORBIT, "id": "o2"}).entity_id == store.entity_id_of("o")
    manifest = json.loads((tmp_path / "s" / "anchor_store.json").read_text())
    assert manifest == {
        "store_version": "2",
        "entity_log": "entities.jsonl",
        "entity_prefix": "e",
        "policy": {"review_from": 0.3},
        "event_count": 5,
        "history_digest": history_digest(before[0]),
        "pipeline": next((tmp_path / "s").glob("resolver-*")).name,
        "anchor_ids": [],
        "index_digest": None,
    }


def test_after_a_save_every_decision_is_on_disk_at_once(tmp_path: Path) -> None:
    store = string_store()
    store.save(tmp_path / "s")
    first = store.assign({**ORBIT, "id": "o"})

    # The process dies here: nothing is saved again, and the caller repeats its last call.
    loaded = AnchorStore.load(tmp_path / "s")
    before = snapshot(loaded)
    assert loaded.assign({**ORBIT, "id": "o"}).entity_id == first.entity_id
    assert snapshot(loaded) == before
    assert loaded.assign({**ORBIT, "id": "o2"}).type == "link"


def test_a_decision_cut_off_while_being_written_is_made_again(tmp_path: Path) -> None:
    store = string_store()
    store.save(tmp_path / "s")
    first = store.assign({**ORBIT, "id": "o"})
    log = tmp_path / "s" / "entities.jsonl"
    log.write_bytes(log.read_bytes()[:-20])

    loaded = AnchorStore.load(tmp_path / "s")
    assert loaded.entity_id_of("o") is None
    again = loaded.assign({**ORBIT, "id": "o"})

    assert again == first
    assert snapshot(AnchorStore.load(tmp_path / "s")) == snapshot(store)


def test_saving_twice_to_the_same_folder(tmp_path: Path) -> None:
    store = string_store()
    store.save(tmp_path / "s")
    store.assign({**ORBIT, "id": "o"})
    store.save(tmp_path / "s")
    loaded = AnchorStore.load(tmp_path / "s")
    loaded.assign({**ORBIT, "id": "o2"})
    loaded.save(tmp_path / "s")
    assert AnchorStore.load(tmp_path / "s").assignments["o2"] == store.assignments["o"]


def test_saving_elsewhere_makes_a_copy_and_keeps_writing_to_the_first(tmp_path: Path) -> None:
    store = string_store()
    store.save(tmp_path / "first")
    store.save(tmp_path / "copy")
    store.assign({**ORBIT, "id": "o"})
    assert "o" in AnchorStore.load(tmp_path / "first").assignments
    assert "o" not in AnchorStore.load(tmp_path / "copy").assignments


def test_a_history_is_never_replaced_by_another_store(tmp_path: Path) -> None:
    string_store().save(tmp_path / "s")
    files = {p: p.read_bytes() for p in (tmp_path / "s").rglob("*") if p.is_file()}
    for other in (string_store([ZENITH]), AnchorStore.build(string_resolver(), BATCH)):
        with pytest.raises(FileExistsError, match="history"):
            other.save(tmp_path / "s")
    assert {p: p.read_bytes() for p in files} == files


def test_a_failed_save_can_be_repeated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = string_store()

    def full(self: Path, target: Any) -> Any:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", full)
        with pytest.raises(OSError, match="disk full"):
            store.save(tmp_path / "s")
    store.save(tmp_path / "s")
    assert snapshot(AnchorStore.load(tmp_path / "s")) == snapshot(store)


def test_a_missing_or_foreign_history_is_an_error_not_an_empty_store(tmp_path: Path) -> None:
    vector = AnchorStore.build(vector_resolver(), BATCH, policy=AssignPolicy())
    vector.save(tmp_path / "s")
    log = tmp_path / "s" / "entities.jsonl"
    log.unlink()
    with pytest.raises(FileNotFoundError, match="entities.jsonl"):
        AnchorStore.load(tmp_path / "s")
    EntityLog().save(log)
    with pytest.raises(ValueError, match="is missing events"):
        AnchorStore.load(tmp_path / "s")


def test_an_empty_store_round_trips(tmp_path: Path) -> None:
    string_store([]).save(tmp_path / "s")
    loaded = AnchorStore.load(tmp_path / "s")
    assert loaded.assign({**ORBIT, "id": "a"}).entity_id == "e0"


def test_a_policy_given_to_load_replaces_the_saved_one(tmp_path: Path) -> None:
    string_store().save(tmp_path / "s")
    loaded = AnchorStore.load(tmp_path / "s", policy=AssignPolicy(review_from=0.2))
    assert loaded.policy == AssignPolicy(review_from=0.2)


def test_policy_limits_are_checked() -> None:
    with pytest.raises(ValidationError):
        AssignPolicy(review_from=1.5)
    with pytest.raises(ValueError, match="review_from"):
        string_store(review_from=0.61)


# --- Opening a version 1 store with a policy ------------------------------------------------


def test_a_version_1_store_can_be_switched_on(
    version_1: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        store = AnchorStore.load(version_1, policy=AssignPolicy())

    assert store.assignments == {"1": "e0", "2": "e0", "3": "e1", "4": "e0", "5": "e2"}
    assert "2 of 5 records" in caplog.text
    assert (version_1 / "anchor_store.json").read_text() == VERSION_1  # loading writes nothing
    # Record 5 was linked without its content, so it keeps its id but cannot be found.
    assert store.assign({**ORBIT, "id": "5"}).entity_id == "e2"
    assert store.assign({**ORBIT, "id": "6"}).entity_id == "e3"
    assert store.assign({**ORBIT, "id": "7"}).entity_id == "e3"

    store.save(version_1)
    assert snapshot(AnchorStore.load(version_1)) == snapshot(store)


# --- Vector search ----------------------------------------------------------------------


def test_new_records_are_found_through_the_vector_index(tmp_path: Path) -> None:
    store = AnchorStore.build(vector_resolver(), BATCH, policy=AssignPolicy())
    assert store.assign({**ORBIT, "id": "a"}).type == "new"
    linked = store.assign({**ORBIT, "id": "b"})
    assert (linked.type, linked.matched_anchor_ids) == ("link", ["a"])

    store.save(tmp_path / "s")
    manifest = json.loads((tmp_path / "s" / "anchor_store.json").read_text())
    assert manifest["anchor_ids"] == ["1", "2", "3", "a", "b"]
    store.assign({**ORBIT, "id": "c"})  # in the log, but not in the saved index

    loaded = AnchorStore.load(tmp_path / "s")
    assert sorted(loaded.assign({**ORBIT, "id": "d"}).matched_anchor_ids) == ["a", "b", "c"]


def test_only_new_records_are_embedded(monkeypatch: pytest.MonkeyPatch) -> None:
    store = AnchorStore.build(vector_resolver(), BATCH, policy=AssignPolicy())
    embedded: list[int] = []
    encode = FakeEmbedder.encode

    def counting(self: FakeEmbedder, texts: list[str], prompt: str | None = None) -> Any:
        embedded.append(len(texts))
        return encode(self, texts, prompt)

    monkeypatch.setattr(FakeEmbedder, "encode", counting)
    for record_id in "abc":
        store.assign({**ORBIT, "id": record_id})
    assert embedded == [1, 1, 1, 1, 1]  # three queries, and "a" and "b" added once each


def test_an_empty_vector_store_grows() -> None:
    store = AnchorStore.build(vector_resolver(), BATCH, policy=AssignPolicy())
    empty = AnchorStore(
        resolver=store._resolver,
        records={},
        assignments={},
        anchor_ids=[],
        next_ordinal=0,
        policy=AssignPolicy(),
    )
    assert [empty.assign({**ORBIT, "id": i}).type for i in "abc"] == ["new", "link", "link"]


def test_an_index_rebuilt_for_other_records_is_rebuilt_for_the_store() -> None:
    resolver = vector_resolver()
    store = resolver.build_anchor_store(BATCH, policy=AssignPolicy())
    resolver.resolve([{**ORBIT, "id": "x"}, {**ZENITH, "id": "y"}, {**ORBIT, "id": "z"}])
    assert store.assign({**ZENITH, "id": "9"}).matched_anchor_ids == ["3"]


def test_records_in_review_do_not_use_up_the_nearest_neighbours() -> None:
    """An undo can send an indexed record to review; it must not crowd out the others."""
    anchors = [{**ZENITH, "id": "z"}, {**ORBIT, "id": "a"}]
    store = AnchorStore.build(vector_resolver(k_neighbors=1), anchors, policy=AssignPolicy())
    assert store.log is not None
    merged = store.log.append("merge", [Move(record_id="a", before="e1", after="e0")])
    assert store.assign({**ORBIT, "id": "b"}).entity_id == "e0"
    assert store.assign({**ORBIT, "id": "c"}).entity_id == "e0"  # "b" is indexed from here on
    store.log.append(
        "split",
        [
            Move(record_id="a", before="e0", after="e1"),
            Move(record_id="b", before="e0", after=None),
            Move(record_id="c", before="e0", after=None),
        ],
        undoes=merged.seq,
        evidence=Evidence(candidate_entity_ids=("e0", "e1")),
    )

    delta = store.assign({**ORBIT, "id": "d"})

    assert (delta.entity_id, delta.matched_anchor_ids) == ("e1", ["a"])


def test_deleted_content_leaves_the_search_and_the_saved_index(tmp_path: Path) -> None:
    store = AnchorStore.build(
        vector_resolver(), [*BATCH, {**ORBIT, "id": "o"}], policy=AssignPolicy()
    )
    store.save(tmp_path / "s")
    assert store.log is not None
    assert store.log.delete_content("o")

    store.save(tmp_path / "s")

    files = [p for p in (tmp_path / "s").rglob("*") if p.is_file()]
    assert files and not [p for p in files if b"Orbit" in p.read_bytes()]
    assert store.assign({**ORBIT, "id": "p"}).type == "new"


def test_an_index_that_cannot_grow_is_refused_at_the_start() -> None:
    resolver = vector_resolver()
    resolver.blocker.vector_index = FakeVectorIndex()  # type: ignore[attr-defined]
    with pytest.raises(NotImplementedError, match="FakeVectorIndex"):
        resolver.build_anchor_store(BATCH, policy=AssignPolicy())


def test_faiss_add_equals_building_at_once(tmp_path: Path) -> None:
    texts = ["Acme", "Zenith", "Orbit", "Nova"]
    for metric in ("cosine", "L2"):
        whole = FAISSIndex(embedder=FakeEmbedder(), metric=metric)  # type: ignore[arg-type]
        whole.create_index(texts)
        grown = FAISSIndex(embedder=FakeEmbedder(), metric=metric)  # type: ignore[arg-type]
        grown.create_index(texts[:2])
        grown.add(texts[2:])
        for left, right in zip(whole.search_all(4), grown.search_all(4), strict=True):
            assert left.tolist() == right.tolist()
        assert grown._corpus_texts == texts
    with pytest.raises(RuntimeError, match="create_index"):
        FAISSIndex(embedder=FakeEmbedder()).add(["Acme"])
