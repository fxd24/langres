"""Tests for the audit of the Magellan 784 datasets. All records are invented."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from examples.research import magellan_784_audit as script
from examples.research.magellan_784_audit import (
    DATASETS,
    DOUBTS,
    FIELDS,
    FILES,
    Fields,
    audit,
    best_cutoff,
    find_doubts,
    keys,
    leave_one_out_f1,
    number_of,
    overlaps,
    render_report,
    same_title_labels,
    text_scores,
)
from langres.data.magellan_784 import RecordPair


def _pair(left: str, right: str, match: bool, a: str = "1", b: str = "2") -> RecordPair:
    def record(side: str, text: str) -> dict[str, str | None]:
        title, year, number = text.split("|")
        record_id = f"{side}:{a if side == 'left' else b}"
        return {"id": record_id, "title": title, "year": year or None, "isbn": number or None}

    return RecordPair(left=record("left", left), right=record("right", right), match=match)


THREE = Fields("title", "year", "isbn")


def test_every_dataset_has_fields_and_files() -> None:
    assert set(FIELDS) == set(DATASETS)
    assert sum(path.endswith("labeled_data.csv") for path in FILES) == 24


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("(608) 555-0100", "6085550100"),
        ("978-0000000019", "9780000000019"),
        ("9780000000019.0", "9780000000019"),
        ("1445980000000", ""),  # a phone number that a spreadsheet turned into a rounded number
        ("12347", ""),
        (None, ""),
    ],
)
def test_number_of(value: str | None, expected: str) -> None:
    assert number_of(value) == expected


def test_leave_one_out_does_not_use_the_pair_itself() -> None:
    scores, match = np.array([90.0, 80.0, 40.0]), np.array([True, True, False])
    assert best_cutoff(scores, match) == 80.0
    # Without the match at 80, the best cutoff of the others is 90, so that match is missed.
    assert leave_one_out_f1(scores, match) == pytest.approx(2 / 3)


def test_find_doubts_names_each_reason() -> None:
    isbn, other = "9780000000019", "9780000000026"
    pairs = [
        _pair("Moon|1999|", "moon!|1999|", False),
        _pair(f"Moon|1999|{isbn}", f"Mars|2001|{isbn}", False, a="3", b="4"),
        _pair(f"Moon|1999|{isbn}", f"Moon|1999|{other}", True, a="5", b="6"),
        _pair("Moon|1999|", "Xyz|1999|", True, a="7", b="8"),
        # 9-10, 11-10 and 11-12 are matches, so 9-12 is linked although labelled otherwise.
        _pair("A|1|", "A|1|", True, a="9", b="10"),
        _pair("A|1|", "A|1|", True, a="11", b="10"),
        _pair("A|1|", "A|1|", True, a="11", b="12"),
        _pair("A|1|", "A b|1|", False, a="9", b="12"),
    ]
    doubts = find_doubts(pairs, THREE, text_scores(pairs, ["title"]))
    assert doubts == {
        "same_text_non_match": [0],
        "same_title_year_non_match": [0],
        "same_number_non_match": [1],
        "other_number_match": [2],
        "unlike_titles_match": [3],
        "non_match_inside_cluster": [7],
    }
    assert doubts.keys() == DOUBTS.keys()


def test_same_title_labels_ignores_missing_values() -> None:
    pairs = [
        _pair("Moon|1999|1", "Moon|1999|1", True),
        _pair("Moon|1999|1", "Moon|1999|2", False),
        _pair("Moon|1999|1", "Moon|1999|", True),
        _pair("Moon|1999|1", "Zoo|1999|1", False),
    ]
    assert same_title_labels(pairs, "isbn", text_scores(pairs, ["title"])) == {
        "equal": {"match": 1, "non_match": 0},
        "different": {"match": 0, "non_match": 1},
    }


def test_keys_of_a_record() -> None:
    record = {"title": "The Moon!", "year": "20 July 1969 (USA)", "isbn": "978-0000000019"}
    assert keys(record, THREE) == {
        "title:the moon",
        "title+year:the moon|1969",
        "number:9780000000019",
    }
    assert keys({"title": None, "year": None, "isbn": None}, THREE) == set()


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """All 24 datasets with the same two invented pairs, one match and one non-match."""
    for name in DATASETS:
        columns = [c for c in FIELDS[name] if c] + ["Color", "ENTRYTYPE"]
        columns = list(dict.fromkeys(columns))
        rows = [["Moon"] * len(columns), ["Zoo"] * len(columns)]
        if name in script.PUBLISHED_SPLITS:
            folder = tmp_path / "raw" / script.PUBLISHED_SPLITS[name]
            folder.mkdir(parents=True)
            table = "\n".join(
                [",".join(["id", *columns]), *(f"{i}," + ",".join(r) for i, r in enumerate(rows))]
            )
            for file in ("tableA", "tableB"):
                (folder / f"{file}.csv").write_text(table)
            for split in ("train", "valid", "test"):
                (folder / f"{split}.csv").write_text("ltable_id,rtable_id,label\n0,0,1\n0,1,0\n")
            continue
        folder = tmp_path / "784_data" / name / "csv_files"
        folder.mkdir(parents=True)
        if name == "electronics":
            for file in ("amazon", "best_buy"):
                (folder / f"{file}.csv").write_text("ID,Name\n0,Moon\n1,Zoo\n")
            (folder / "labeled_data.csv").write_text(
                "_id,ltable.ID,rtable.ID,gold\n0,0,0,1\n1,0,1,0\n"
            )
            continue
        head = [f"{side}.{c}" for side in ("ltable", "rtable") for c in ("ID", *columns)]
        lines = [",".join(["_id", *head, "gold"])]
        for i, row in enumerate(rows):
            lines.append(",".join([str(i), "0", *rows[0], str(i), *row, str(1 - i)]))
        (folder / "labeled_data.csv").write_text("\n".join(lines) + "\n")
    return tmp_path


def test_audit_and_report_hold_no_record_text(data_dir: Path) -> None:
    found = {name: audit(name, data_dir) for name in DATASETS}
    assert found["beer"]["pairs"] == 2
    assert found["movies1"]["split"] == {"train": [2, 1], "valid": [2, 1], "test": [2, 1]}
    assert found["movies1"]["test_f1"] == {"title": 1.0, "text": 1.0}
    results = {"datasets": found, "overlaps": overlaps(data_dir)}
    shared = next(r for r in results["overlaps"] if (r["a"], r["b"]) == ("ebooks1", "ebooks2"))
    assert (shared["records_a"], shared["same_pairs"], shared["same_pairs_other_label"]) == (
        3,
        2,
        0,
    )
    report = render_report(json.loads(json.dumps(results)))
    assert "| movies1 (rotten_imdb) | 2 / 1 |" in report
    assert "Moon" not in report + json.dumps(results)


def test_main_downloads_to_the_paths_the_loader_reads(
    data_dir: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    label_file = "784_data/beer/csv_files/labeled_data.csv"
    digest = hashlib.sha256((data_dir / label_file).read_bytes()).hexdigest()
    target = tmp_path_factory.mktemp("cache")
    monkeypatch.setattr(script, "FILES", {label_file: digest})
    monkeypatch.setattr(script, "SOURCES", {"784_data": data_dir.as_uri()})
    assert script.main(["--data-dir", str(target), "--download-only"]) == 0
    assert (target / label_file).read_bytes() == (data_dir / label_file).read_bytes()

    (target / label_file).write_text("changed")
    assert script.main(["--data-dir", str(target), "--download-only"]) == 1


def test_the_committed_report_matches_the_results() -> None:
    folder = Path(script.__file__).parent / "results" / "magellan_784"
    results = json.loads((folder / "results.json").read_text())
    assert render_report(results) == (folder / "report.md").read_text()
