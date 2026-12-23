"""The folder of a store with an ``AssignPolicy``: interrupted, foreign, damaged, cleaned."""

import json
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest

from langres.core import Clusterer, CompanySchema, Resolver
from langres.core.blockers import CompositeBlocker
from langres.core.blockers.vector import VectorBlocker
from langres.core.embeddings import FakeEmbedder
from langres.core.indexes.vector_index import FAISSIndex
from langres.core.matchers import EmbeddingScoreMatcher
from langres.core.spend import BudgetExceeded
from langres.curation.anchor_store import AnchorStore
from langres.curation.assign_policy import AssignPolicy
from langres.curation.entity_log import EntityLog, Move
from langres.data.data_profile.embedding_source import NpySource

NAMES = {"1": "Acme Tools", "2": "Zenith Bank", "3": "Nova Labs", "4": "Kilo Foods"}


def record(record_id: str, name: str) -> dict[str, Any]:
    return {"id": record_id, "name": name}


BATCH = [record(i, name) for i, name in NAMES.items()]


def index_blocker() -> VectorBlocker[CompanySchema]:
    return VectorBlocker(
        vector_index=FAISSIndex(embedder=FakeEmbedder(), metric="cosine"),
        schema=CompanySchema,
        text_field="name",
        k_neighbors=50,
    )


def vector_resolver(blocker: Any = None) -> Resolver:
    return Resolver(
        blocker=blocker or index_blocker(),
        comparator=None,
        matcher=EmbeddingScoreMatcher(threshold=0.99),
        clusterer=Clusterer(threshold=0.99),
    )


def string_resolver() -> Resolver:
    return Resolver.from_schema(CompanySchema, matcher="string", threshold=0.6)


def build(resolver: Resolver, batch: list[dict[str, Any]] = BATCH) -> AnchorStore:
    return AnchorStore.build(resolver, batch, policy=AssignPolicy())


def files(folder: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()
    }


def history(store: AnchorStore) -> EntityLog:
    assert store.log is not None
    return store.log


def check_search(store: AnchorStore) -> None:
    """A twin of every stored record must match exactly the records with its name."""
    log = history(store)
    by_name: dict[str, set[str]] = {}
    for record_id in log.state.record_ids:
        if (content := log.content(record_id)) is not None:
            by_name.setdefault(content["name"], set()).add(record_id)
    for name, expected in by_name.items():
        found = store.assign(record(uuid.uuid4().hex, name)).matched_anchor_ids
        assert set(found) == expected, name


def only(folder: Path, name: str) -> Path:
    (path,) = folder.rglob(name)
    return path


# --- 1. Another store's folder ----------------------------------------------------------


@pytest.mark.parametrize("elsewhere", [False, True])
def test_a_version_1_store_is_not_replaced_by_an_unrelated_store(
    tmp_path: Path, elsewhere: bool
) -> None:
    old = AnchorStore.build(string_resolver(), BATCH)
    old.save(tmp_path / "old")
    before = files(tmp_path / "old")
    store = build(string_resolver(), [record("x", "Other")])
    if elsewhere:  # loaded from a version 1 folder, but from a different one
        AnchorStore.build(string_resolver(), BATCH[:1]).save(tmp_path / "other")
        store = AnchorStore.load(tmp_path / "other", policy=AssignPolicy())

    with pytest.raises(FileExistsError, match="another store"):
        store.save(tmp_path / "old")

    assert files(tmp_path / "old") == before


def test_a_version_1_store_can_still_be_upgraded_in_its_own_folder(tmp_path: Path) -> None:
    AnchorStore.build(vector_resolver(), BATCH).save(tmp_path / "s")
    AnchorStore.load(tmp_path / "s", policy=AssignPolicy()).save(tmp_path / "s")
    check_search(AnchorStore.load(tmp_path / "s"))


# --- 2. Does the history belong to the store? ----------------------------------------------


def _empty(log: Path) -> None:
    log.write_bytes(b"")


def _header_only(log: Path) -> None:
    log.write_bytes(log.read_bytes().split(b"\n")[0] + b"\n")


def _shorter(log: Path) -> None:
    log.write_bytes(b"\n".join(log.read_bytes().split(b"\n")[:3]) + b"\n")


def _foreign(log: Path) -> None:
    log.unlink()
    history(build(string_resolver(), [record(f"f{i}", f"Foreign {i}") for i in range(6)])).save(log)


@pytest.mark.parametrize("damage", [_empty, _header_only, _shorter, _foreign])
def test_a_history_that_does_not_fit_is_refused(
    tmp_path: Path, damage: Callable[[Path], None]
) -> None:
    build(string_resolver()).save(tmp_path / "s")
    damage(tmp_path / "s" / "entities.jsonl")
    with pytest.raises(ValueError, match="does not belong|is missing events"):
        AnchorStore.load(tmp_path / "s")


def test_appending_and_deleting_content_need_no_new_manifest(tmp_path: Path) -> None:
    store = build(string_resolver())
    store.save(tmp_path / "s")
    manifest = (tmp_path / "s" / "anchor_store.json").read_bytes()
    store.assign(record("new", "Orbit"))
    assert history(store).delete_content("1")
    history(store).append("merge", [Move(record_id="2", before="e1", after="e0")])

    loaded = AnchorStore.load(tmp_path / "s")

    assert (tmp_path / "s" / "anchor_store.json").read_bytes() == manifest
    assert history(loaded).events == history(store).events


# --- 3. A save that fails -----------------------------------------------------------------


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("step", ["log", "manifest"])
def test_a_failed_save_leaves_nothing_behind_and_can_be_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str, copy: bool
) -> None:
    store = build(vector_resolver())
    if copy:
        store.save(tmp_path / "first")
    target = tmp_path / "target"
    target.mkdir()
    (target / "notes.txt").write_text("not ours")

    def full(*args: Any, **kwargs: Any) -> Any:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(*((EntityLog, "save") if step == "log" else (Path, "replace")), full)
        with pytest.raises(OSError, match="disk full"):
            store.save(target)
    assert files(target) == {"notes.txt": b"not ours"}

    store.save(target)
    check_search(AnchorStore.load(target))
    assert (target / "notes.txt").read_text() == "not ours"


def test_a_log_written_by_someone_else_meanwhile_is_not_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = build(string_resolver())
    save = EntityLog.save

    def beaten(self: EntityLog, path: Path) -> None:
        save(EntityLog(), path)
        save(self, path)

    monkeypatch.setattr(EntityLog, "save", beaten)
    with pytest.raises(FileExistsError):
        store.save(tmp_path / "s")
    assert list(files(tmp_path / "s")) == ["entities.jsonl"]


def test_a_killed_first_save_is_named_as_such(tmp_path: Path) -> None:
    store = build(string_resolver())
    history(store).save(tmp_path / "s" / "entities.jsonl")  # killed before the manifest

    with pytest.raises(FileExistsError, match="unfinished save"):
        store.save(tmp_path / "s")
    with pytest.raises(FileNotFoundError, match="unfinished save"):
        AnchorStore.load(tmp_path / "s")


# --- 4. A save that is killed --------------------------------------------------------------


def snapshots_of_a_save(
    store: AnchorStore, folder: Path, out: Path, monkeypatch: pytest.MonkeyPatch
) -> list[Path]:
    """Copies of ``folder`` after every single write of ``store.save(folder)``.

    Each copy is what a process killed at that point would leave behind.
    """
    taken: list[Path] = []

    def after(owner: Any, name: str) -> None:
        original = getattr(owner, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            taken.append(copytree(folder, out / str(len(taken))))
            return result

        patch.setattr(owner, name, wrapped)

    copytree = shutil.copytree
    with monkeypatch.context() as patch:
        after(faiss, "write_index")
        after(np, "save")
        after(EntityLog, "save")
        after(Path, "write_text")
        after(Path, "replace")
        after(shutil, "rmtree")
        store.save(folder)
    return [Path(p) for p in taken]


@pytest.mark.parametrize("change", ["grow", "delete", "delete and grow", "reorder"])
def test_a_repeated_save_may_be_killed_at_any_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    store = build(vector_resolver())
    store.save(tmp_path / "s")
    if "delete" in change:
        assert history(store).delete_content("2")
    if "grow" in change:
        store.assign(record("5", "Orbit"))
    if change == "reorder":  # same rows, other positions
        store._anchor_ids = ["4", "3", "2", "1"]
        store._indexed_texts = [NAMES[i] for i in store._anchor_ids]
        store._resolver.blocker.vector_index.create_index(store._indexed_texts)  # type: ignore[attr-defined]

    points = snapshots_of_a_save(store, tmp_path / "s", tmp_path / "killed", monkeypatch)

    assert len(points) >= 5  # index, vectors, texts, pipeline, manifest
    for point in points:
        killed = AnchorStore.load(point)
        assert history(killed).events == history(store).events
        check_search(killed)
        killed.save(point)  # and the next save works and leaves one pipeline
        assert len(list(point.rglob("index.faiss"))) == 1
        check_search(AnchorStore.load(point))


def test_an_upgrade_may_be_killed_at_any_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    AnchorStore.build(vector_resolver(), BATCH).save(tmp_path / "s")
    store = AnchorStore.load(tmp_path / "s", policy=AssignPolicy())
    for record_id in "abc":
        store.assign(record(record_id, "Orbit"))

    points = snapshots_of_a_save(store, tmp_path / "s", tmp_path / "killed", monkeypatch)

    for point in points:
        killed = AnchorStore.load(point)
        if killed.log is None:  # not switched yet: the old store, unharmed
            assert killed.assign(record("t", "Orbit")).type == "new"
            assert killed.assign(record("u", "Zenith Bank")).matched_anchor_ids == ["2"]
        else:
            check_search(killed)


@pytest.mark.parametrize("damage", ["extra row", "swapped rows", "swapped index", "other text"])
def test_an_index_that_disagrees_with_the_records_is_rebuilt(tmp_path: Path, damage: str) -> None:
    build(vector_resolver()).save(tmp_path / "s")
    index_file, vector_file = (only(tmp_path, n) for n in ("index.faiss", "corpus_embeddings.npy"))
    index, vectors = faiss.read_index(str(index_file)), np.load(vector_file)
    if damage == "extra row":
        index.add(vectors[:1])
    elif damage == "other text":
        corpus = only(tmp_path, "corpus.json")
        corpus.write_text(corpus.read_text().replace("Nova Labs", "Something"))
    else:
        index.reset()
        index.add(vectors[::-1].copy())
        if damage == "swapped rows":
            np.save(vector_file, vectors[::-1].copy())
    faiss.write_index(index, str(index_file))

    check_search(AnchorStore.load(tmp_path / "s"))


def test_a_failed_rebuild_is_tried_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build(vector_resolver()).save(tmp_path / "s")
    vector_file, index_file = (only(tmp_path, n) for n in ("corpus_embeddings.npy", "index.faiss"))
    index, vectors = faiss.read_index(str(index_file)), np.load(vector_file)[::-1].copy()
    index.reset()
    index.add(vectors)
    np.save(vector_file, vectors)
    faiss.write_index(index, str(index_file))
    store = AnchorStore.load(tmp_path / "s")

    def offline(*args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("no network")

    with monkeypatch.context() as patch:
        patch.setattr(FakeEmbedder, "encode", offline)
        with pytest.raises(ConnectionError):
            store.assign(record("x", "Acme Tools"))
    check_search(store)


# --- 5. Reading the vectors for a profile ----------------------------------------------------


def test_the_embedding_source_follows_a_growing_store(tmp_path: Path) -> None:
    store = build(vector_resolver())
    store.save(tmp_path / "s")
    assert NpySource.from_anchor_store(tmp_path / "s", "m").id_order == list(NAMES)

    store.assign(record("5", "Orbit"))
    store.save(tmp_path / "s")

    source = NpySource.from_anchor_store(tmp_path / "s", "m")
    assert source.id_order == [*NAMES, "5"]
    assert source.metric == "cosine"


@pytest.mark.parametrize("damage", ["ids", "vectors"])
def test_the_embedding_source_still_refuses_misaligned_vectors(tmp_path: Path, damage: str) -> None:
    build(vector_resolver()).save(tmp_path / "s")  # never read before, so nothing to compare with
    if damage == "ids":
        path = tmp_path / "s" / "anchor_store.json"
        manifest = json.loads(path.read_text())
        manifest["anchor_ids"].reverse()
        path.write_text(json.dumps(manifest))
    else:
        path = only(tmp_path, "corpus_embeddings.npy")
        np.save(path, np.load(path)[::-1].copy())
    with pytest.raises(ValueError, match="do not line up"):
        NpySource.from_anchor_store(tmp_path / "s", "m")


# --- 6. Deleted text -------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [BATCH[:1], BATCH], ids=["last record", "one of several"])
@pytest.mark.parametrize("upgraded", [False, True])
def test_deleted_content_is_in_no_file_after_a_save(
    tmp_path: Path, batch: list[dict[str, Any]], upgraded: bool
) -> None:
    folder = tmp_path / "s"
    resolver = vector_resolver()
    if upgraded:
        AnchorStore.build(resolver, batch).save(folder)
        store = AnchorStore.load(folder, policy=AssignPolicy())
    else:
        store = build(resolver, batch)
    store.save(folder)
    assert any(b"Acme Tools" in data for data in files(folder).values())
    gone = np.load(only(folder, "corpus_embeddings.npy"))[0].tobytes()

    assert history(store).delete_content("1")
    store.save(folder)

    assert not [n for n, data in files(folder).items() if b"Acme Tools" in data or gone in data]
    loaded = AnchorStore.load(folder)
    check_search(loaded)
    assert loaded.assign(record("again", "Acme Tools")).type == "new"
    assert loaded.assign(record("twice", "Acme Tools")).matched_anchor_ids == ["again"]


def test_a_composite_blocker_saves_no_vectors_and_rebuilds_them(tmp_path: Path) -> None:
    store = build(vector_resolver(CompositeBlocker([index_blocker(), index_blocker()])))
    assert history(store).delete_content("1")
    store.save(tmp_path / "s")
    assert not [n for n, data in files(tmp_path / "s").items() if b"Acme Tools" in data]
    check_search(AnchorStore.load(tmp_path / "s"))


# --- 7. Running out of budget ------------------------------------------------------------------


def test_after_the_budget_is_spent_the_loaded_store_can_go_on(tmp_path: Path) -> None:
    store = build(string_resolver())
    store.save(tmp_path / "s")
    store._resolver._spend_monitor.add(2.0)

    for _ in range(2):  # the budget is for the life of the resolver: repeating does not help
        with pytest.raises(BudgetExceeded):
            store.assign(record("x", "Orbit"))
    assert store.entity_id_of("x") is None

    assert AnchorStore.load(tmp_path / "s").assign(record("x", "Orbit")).type == "new"


# --- FAISSIndex --------------------------------------------------------------------------------


def test_a_failed_add_leaves_the_index_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    index = FAISSIndex(embedder=FakeEmbedder(), metric="cosine")
    index.create_index(["a", "b"])

    def no_memory(*args: Any, **kwargs: Any) -> Any:
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(np, "concatenate", no_memory)
        with pytest.raises(MemoryError):
            index.add(["c"])
    index.add(["c"])
    contents = index.contents()
    assert contents is not None
    assert (contents[0].shape[0], contents[1]) == (3, ["a", "b", "c"])


def test_contents_and_clear() -> None:
    index = FAISSIndex(embedder=FakeEmbedder())
    index.clear()
    assert index.contents() is None  # never built
    index.create_index(["a", "b"])
    index.clear()
    contents = index.contents()
    assert contents is not None
    assert (contents[0].shape[0], contents[1]) == (0, [])


def test_saving_never_removes_a_folder_someone_else_made(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    backup = folder / "resolver-20261223"
    backup.mkdir(parents=True)
    (backup / "mine.txt").write_text("keep")
    store = build(string_resolver())
    store.save(folder)
    store.save(folder)
    assert (backup / "mine.txt").read_text() == "keep"
    assert len(list(folder.glob("resolver-*"))) == 2  # the backup and the one in use
