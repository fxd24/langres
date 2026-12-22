"""The golden-record prototype keeps its promises on public FEBRL3 records ($0)."""

from __future__ import annotations

import random
from typing import Any

import pytest

from examples.golden_records_prototype import EntityLedger, load_people, merge
from langres.curation.canonicalizer import Canonicalizer, FieldContext
from langres.data.febrl_dedup import load_febrl_dedup


@pytest.fixture(scope="module")
def people() -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in load_people()}


@pytest.fixture(scope="module")
def gold() -> list[list[str]]:
    return [sorted(c) for c in load_febrl_dedup()[1]]


@pytest.fixture
def ledger(people: dict[str, dict[str, Any]], gold: list[list[str]]) -> EntityLedger:
    clusters = [c for c in gold if len(c) >= 3][:40]
    rows = [people[r] for c in clusters for r in c]
    return EntityLedger.from_clusters(rows, [set(c) for c in clusters])


@pytest.mark.parametrize(
    "rule", ["most_complete", "most_frequent", "longest", "first", "most_recent"]
)
def test_provenance_agrees_with_the_shipped_canonicalizer(
    rule: str, people: dict[str, dict[str, Any]], gold: list[list[str]]
) -> None:
    """Same values as today's Canonicalizer, and the named record really has the value."""
    canon = Canonicalizer(default_strategy=rule, timestamp_field="date_of_birth")
    for cluster in gold:
        rows = [people[r] for r in cluster]
        merged = merge(canon, rows, "e0")
        assert merged.record == canon.canonicalize(rows, entity_id="e0")
        for field, prov in merged.provenance.items():
            if prov.record_id is not None:
                assert people[prov.record_id][field] == merged.record[field]


def test_custom_rule_can_express_a_trusted_source() -> None:
    def trusted(ctx: FieldContext) -> int | None:
        rank = {"crm": 0, "web": 1}
        return min((i for i, _ in ctx.present()), key=lambda i: rank[ctx.records[i]["src"]])

    rows = [{"id": "1", "src": "web", "phone": "1"}, {"id": "2", "src": "crm", "phone": "2"}]
    merged = merge(Canonicalizer(), rows, "e0", custom={"phone": trusted})
    assert (merged.record["phone"], merged.provenance["phone"].record_id) == ("2", "2")
    assert merged.provenance["phone"].rule == "custom:trusted"


def test_undoing_every_merge_restores_each_prior_state(ledger: EntityLedger) -> None:
    """Many random merges, undone newest first: every intermediate state comes back."""
    rng = random.Random(0)
    states = []
    for _ in range(25):
        states.append(ledger.state())
        ledger.merge(*rng.sample(ledger.entity_ids(), 2))
    merges = [c.seq for c in ledger.events[-25:]]
    for seq, before in zip(reversed(merges), reversed(states), strict=True):
        assert ledger.state() != before
        ledger.undo(seq, keep_apart=False)
        assert ledger.state() == before


def test_an_older_merge_can_be_undone_when_the_newer_one_is_unrelated(
    ledger: EntityLedger,
) -> None:
    a, b, c, d = ledger.entity_ids()[:4]
    before = {e: ledger.golden(e) for e in (a, b)}
    first = ledger.merge(a, b)
    ledger.merge(c, d)
    ledger.undo(first.seq)
    assert {e: ledger.golden(e) for e in (a, b)} == before


def test_undo_is_refused_when_a_later_change_moved_the_same_records(
    ledger: EntityLedger,
) -> None:
    a, b, c = ledger.entity_ids()[:3]
    first = ledger.merge(b, c)
    ledger.merge(a, b)
    with pytest.raises(ValueError, match="undo that first"):
        ledger.undo(first.seq)


def test_undone_merge_does_not_silently_come_back(ledger: EntityLedger) -> None:
    a, b = ledger.entity_ids()[:2]
    ledger.undo(ledger.merge(a, b).seq)
    with pytest.raises(ValueError, match="separated"):
        ledger.merge(a, b)


def test_removing_one_wrong_member_leaves_no_trace_of_it(
    people: dict[str, dict[str, Any]], gold: list[list[str]]
) -> None:
    """The golden record equals one that never saw the wrong member."""
    right, wrong = next(c for c in gold if len(c) >= 3), next(c for c in gold if len(c) == 1)[0]
    rows = [people[r] for r in [wrong, *right]]
    ledger = EntityLedger.from_clusters(rows, [{wrong, *right}])
    entity = ledger.entity_of[wrong]
    ledger.split(wrong)
    clean = merge(ledger.canon, [people[r] for r in right], entity)
    assert ledger.golden(entity) == clean


def test_later_arrivals_follow_their_evidence_after_an_undo() -> None:
    ledger = EntityLedger()
    for rid in ("a", "b"):
        ledger.add({"id": rid, "name": rid})
    bad = ledger.merge("e0", "e1")
    ledger.add({"id": "x", "name": "bb"}, link_to="e0", matched=["b"])
    ledger.add({"id": "x2", "name": "bbb"}, link_to="e0", matched=["x"])  # evidence is a chain
    ledger.add({"id": "y", "name": "aa"}, link_to="e0", matched=["a"])
    ledger.add({"id": "z", "name": "ab"}, link_to="e0", matched=["a", "b"])
    undone = ledger.undo(bad.seq)
    assert ledger.entity_of == {"a": "e0", "b": "e1", "x": "e1", "x2": "e1", "y": "e0", "z": None}
    assert (undone.type, undone.undoes) == ("split", bad.seq)
    assert undone.evidence is not None
    assert undone.evidence.candidate_entity_ids == ["e0", "e1"]

    assert EntityLedger.loads(ledger.dumps()).state() == ledger.state()  # review survives a save
    ledger.resolve("z", "e1")
    assert ledger.members("e1") == ["b", "x", "x2", "z"]


def test_one_merge_of_three_entities_is_undone_as_one_event(ledger: EntityLedger) -> None:
    before = ledger.state()
    event = ledger.merge(*ledger.entity_ids()[:3])
    assert len({m.before for m in event.moves}) == 2  # one from_entity_id could not say this
    ledger.undo(event.seq)
    assert ledger.state() == before


def test_undoing_a_split_puts_the_member_back(ledger: EntityLedger) -> None:
    before = ledger.state()
    event = ledger.split(ledger.members(ledger.entity_ids()[0])[1])
    undone = ledger.undo(event.seq)
    assert (undone.type, ledger.state(), ledger.apart) == ("merge", before, set())


def test_save_and_load_replays_to_the_same_state(ledger: EntityLedger) -> None:
    a, b = ledger.entity_ids()[:2]
    ledger.undo(ledger.merge(a, b).seq)
    ledger.split(ledger.members(a)[0])
    reloaded = EntityLedger.loads(ledger.dumps())
    assert reloaded.state() == ledger.state()
    assert reloaded.dumps() == ledger.dumps()
    assert (reloaded.apart, reloaded._next) == (ledger.apart, ledger._next)


@pytest.mark.xfail(strict=True, reason="known gap: enrich() folds, so it forgets losing values")
@pytest.mark.parametrize("rule", ["most_frequent", "most_recent"])
def test_enrich_one_at_a_time_equals_one_batch_merge(rule: str) -> None:
    canon = Canonicalizer(field_strategies={"name": rule}, timestamp_field="ts")
    rows = [
        {"id": str(i), "name": name, "ts": ts}
        for i, (name, ts) in enumerate([("X", 1), ("Y", 4), ("Y", 3), ("Y", 2), ("X", 2)])
    ]
    folded = rows[0]
    for row in rows[1:]:
        folded = canon.enrich(folded, row)
    assert folded["name"] == canon.canonicalize(rows)["name"]


def test_evidence_in_an_unrelated_entity_does_not_affect_an_undo() -> None:
    ledger = EntityLedger()
    for rid in ("a", "b", "q"):
        ledger.add({"id": rid, "name": rid})
    bad = ledger.merge("e0", "e1")
    ledger.add({"id": "x", "name": "bb"}, link_to="e0", matched=["b", "q"])  # q is in e2
    ledger.undo(bad.seq)
    assert ledger.entity_of["x"] == "e1"
