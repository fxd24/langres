"""One store used by both features: ``assign`` adds records, ``GoldenRecords`` corrects them."""

from pathlib import Path
from typing import Any

import pytest

from langres.core import Clusterer, CompanySchema, Resolver
from langres.core.blockers.vector import VectorBlocker
from langres.core.embeddings import FakeEmbedder
from langres.core.indexes.vector_index import FAISSIndex
from langres.core.matchers import EmbeddingScoreMatcher
from langres.curation.anchor_store import AnchorStore
from langres.curation.assign_policy import AssignPolicy
from langres.curation.golden_records import GoldenRecords


def vector_resolver() -> Resolver:
    """Only equal names match."""
    index = FAISSIndex(embedder=FakeEmbedder(), metric="cosine")
    return Resolver(
        blocker=VectorBlocker(
            vector_index=index, schema=CompanySchema, text_field="name", k_neighbors=50
        ),
        comparator=None,
        matcher=EmbeddingScoreMatcher(threshold=0.99),
        clusterer=Clusterer(threshold=0.99),
    )


def record(record_id: str, name: str, **fields: str) -> dict[str, Any]:
    return {"id": record_id, "name": name, **fields}


@pytest.fixture
def store(tmp_path: Path) -> AnchorStore:
    """Acme is e0, Zenith is e1, on disk."""
    batch = [record("1", "Acme Tools", phone="111"), record("2", "Zenith Bank", phone="222")]
    store = AnchorStore.build(vector_resolver(), batch, policy=AssignPolicy())
    store.save(tmp_path / "s")
    return store


def golden_of(store: AnchorStore) -> GoldenRecords:
    assert store.log is not None
    return GoldenRecords(store.log)


def test_assign_follows_a_merge_and_undo_places_its_records(store: AnchorStore) -> None:
    golden = golden_of(store)
    merged = golden.merge("e0", "e1")
    late = store.assign(record("3", "Zenith Bank", address="Main St 1"))
    assert (late.type, late.entity_id) == ("link", "e0")
    assert golden.get("e0").provenance["address"].record_id == "3"

    golden.undo(merged.seq)

    # Record 3 matched record 2, so it goes with it, and is found there from now on.
    assert store.assignments == {"1": "e0", "2": "e1", "3": "e1"}
    assert golden.get("e1").record["address"] == "Main St 1"
    assert golden.get("e0").record["phone"] == "111"
    assert store.assign(record("4", "Zenith Bank")).entity_id == "e1"
    assert store.assign(record("5", "Acme Tools")).entity_id == "e0"


def test_a_match_with_both_sides_of_an_undone_merge_goes_to_review(tmp_path: Path) -> None:
    batch = [record("1", "Acme Tools"), record("2", "Zenith Bank")]
    store = AnchorStore.build(vector_resolver(), batch, policy=AssignPolicy())
    golden = golden_of(store)
    assert store.assign(record("3", "Acme Tools")).entity_id == "e0"
    golden.split(["3"])  # a person says: same name, other company

    delta = store.assign(record("4", "Acme Tools"))

    assert delta.type == "review" and delta.evidence is not None
    assert set(delta.evidence.candidate_entity_ids) == {"e0", "e2"}
    assert store.place("4", "e2").entity_id == "e2"
    assert golden.get("e2").member_ids == ("3", "4")


def test_both_continue_from_the_saved_folder(store: AnchorStore, tmp_path: Path) -> None:
    merged = golden_of(store).merge("e0", "e1")
    store.assign(record("3", "Zenith Bank"))

    store = AnchorStore.load(tmp_path / "s")  # never saved again: every step is on disk
    golden = golden_of(store)
    golden.undo(merged.seq)
    assert store.assignments == {"1": "e0", "2": "e1", "3": "e1"}
    golden.log.delete_content("2")
    assert golden.get("e1").record == {"id": "e1", "name": "Zenith Bank"}
    store.save(tmp_path / "s")

    again = AnchorStore.load(tmp_path / "s")
    assert again.assignments == store.assignments
    assert again.assign(record("4", "Zenith Bank")).entity_id == "e1"
    assert not any(b"222" in p.read_bytes() for p in (tmp_path / "s").rglob("*") if p.is_file())
