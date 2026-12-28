"""Tests for the audit of the FlexER datasets. All records are invented."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from examples.research import flexer_audit as script
from examples.research.flexer_audit import (
    IMPLIES,
    PAPER_POSITIVE,
    audit,
    download,
    overlap,
    render_report,
)
from langres.data.flexer import DATASETS, MEANINGS, FlexERDataset, LabelledPair, Name

TITLES = {"1": "Lumo desk lamp", "2": "Lumo desk lamp red", "3": "Sedia oak chair", "4": "Lampa"}


def _pair(name: Name, left: str, right: str, labels: str) -> LabelledPair:
    return LabelledPair(
        left={"id": left, "title": TITLES[left]},
        right={"id": right, "title": TITLES[right]},
        labels={m: digit == "1" for m, digit in zip(MEANINGS[name], labels, strict=True)},
    )


def _dataset(name: Name, train: list[tuple[str, str, str]], test: tuple[str, str, str]):  # type: ignore[no-untyped-def]
    rows = tuple(_pair(name, *row) for row in train)
    return FlexERDataset(name=name, train=rows, valid=rows[:1], test=(_pair(name, *test),))


def test_every_meaning_has_its_paper_values_and_rules_use_known_names() -> None:
    for name in DATASETS:
        assert len(PAPER_POSITIVE[name]) == len(MEANINGS[name])
        assert {m for rule in IMPLIES[name] for m in rule} <= set(MEANINGS[name])


def test_audit_counts_contradictions() -> None:
    data = _dataset(
        "wdc",
        [
            ("1", "2", "111"),
            ("2", "4", "101"),  # equivalent, but not in the same category
            ("1", "4", "011"),  # not equivalent, but linked by the two pairs above
            ("3", "3", "001"),  # the same text twice, not equivalent
        ],
        ("2", "1", "011"),  # the first pair the other way round, with another label
    )
    found = audit(data)
    assert found["pairs"] == {"train": 4, "valid": 1, "test": 1}
    assert (found["records"], found["distinct_pairs"]) == (4, 4)
    assert found["broken_implications"] == [
        ["equivalence", "same_category", 1, 3],
        ["same_category", "same_general_category", 0, 4],
    ]
    assert found["record_with_itself"] == {"pairs": 1, "not_equivalent": 1}
    assert found["non_match_inside_cluster"] == 2
    contradicting = {m: v["contradicting"] for m, v in found["meanings"].items()}
    assert contradicting == {"equivalence": 1, "same_category": 0, "same_general_category": 0}
    assert found["test_seen_before"] == {"pairs": 1, "one_record": 1, "both_records": 1}


def test_overlap_compares_titles_and_matches_with_the_shipped_dataset() -> None:
    data = _dataset("walmart_amazon", [("1", "2", "1111")], ("1", "3", "0000"))
    found = overlap(data)
    assert found == {
        "shipped": "walmart_amazon",
        "titles": 3,
        "titles_shared": 0,
        "matches": 1,
        "matches_shared": 0,
    }
    assert overlap(_dataset("amazon_mi", [("1", "2", "11111")], ("1", "3", "00000"))) is None


def test_the_committed_report_belongs_to_the_committed_results() -> None:
    folder = Path("examples/research/results/flexer")
    results = json.loads((folder / "results.json").read_text())
    assert render_report(results) == (folder / "report.md").read_text(encoding="utf-8")


def test_download_checks_the_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    content = b"invented"
    name = "data/WDC/x.txt"
    monkeypatch.setattr(script, "FILES", {name: hashlib.sha256(content).hexdigest()})
    (tmp_path / "data/WDC").mkdir(parents=True)
    (tmp_path / name).write_bytes(content)
    download(tmp_path)
    (tmp_path / name).write_bytes(b"changed")
    with pytest.raises(script.ReplicationError, match="checksum mismatch"):
        download(tmp_path)
