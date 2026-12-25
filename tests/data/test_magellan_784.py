"""Tests for the loader of the 24 Magellan "784" datasets. All records are invented."""

import logging
from pathlib import Path

import pytest

from langres.data.magellan_784 import (
    DATASETS,
    PUBLISHED_SPLITS,
    Magellan784Dataset,
    Name,
    load_magellan_784,
)

COMMENTS = "#key=_id\n#ltable=POINTER\n#rtable=POINTER\n"
HEADER = "_id,ltable.ID,rtable.ID,ltable.Title,ltable.Year,rtable.Title,rtable.Year,gold\n"


def _write(root: Path, name: str, text: str | bytes, file: str = "labeled_data.csv") -> None:
    path = root / "784_data" / name / "csv_files" / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode())


def _load(root: Path, text: str | bytes, name: Name = "movies2") -> Magellan784Dataset:
    _write(root, name, text)
    return load_magellan_784(root, name)


def test_there_are_24_datasets() -> None:
    assert len(DATASETS) == 24
    assert PUBLISHED_SPLITS.keys() <= set(DATASETS)


def test_reads_pairs_with_the_same_field_names_on_both_sides(tmp_path: Path) -> None:
    data = _load(tmp_path, COMMENTS + HEADER + "0,7,7,Moon Café,1999,Moon Cafe , ,1\n")
    (pair,) = data.pairs
    assert pair.left == {"id": "left:7", "Title": "Moon Café", "Year": "1999"}
    assert pair.right == {"id": "right:7", "Title": "Moon Cafe", "Year": None}
    assert pair.match is True
    assert (data.name, data.unlabelled, data.split) == ("movies2", 0, None)


def test_copes_with_the_header_variants_in_the_collection(tmp_path: Path) -> None:
    text = (
        "#key=_id,,,,,,\n"
        "Unnamed: 0,_id,ltable.Sno,rtable.Sno,table.KIND,rtable.KIND,Gold\r\n"
        '0,0,A1,B1,"two\r\nlines",x,0\r\n'
        "\r\n"
    )
    (pair,) = _load(tmp_path, text).pairs
    assert pair.left == {"id": "left:A1", "KIND": "two\r\nlines"}
    assert pair.right == {"id": "right:B1", "KIND": "x"}
    assert pair.match is False


def test_text_that_is_not_utf8_is_read_as_windows_text(tmp_path: Path) -> None:
    row = b"0,1,2,Moon Caf\xe9,1999,broken \x90,1999,1\n"  # 0x90 has no meaning in cp1252
    (pair,) = _load(tmp_path, HEADER.encode() + row).pairs
    assert pair.left["Title"] == "Moon Café"
    assert pair.right["Title"] == "broken \ufffd"


def test_rows_without_a_label_are_counted_and_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        data = _load(tmp_path, HEADER + "0,1,2,A,1,B,1,\n1,1,3,A,1,A,1,1\n")
    assert (len(data.pairs), data.unlabelled) == (1, 1)
    assert "left out 1 row(s)" in caplog.text


def test_an_id_always_stands_for_one_record_text(tmp_path: Path) -> None:
    rows = "0,1,2,A,1990,B,1,1\n1,1,2,A,1991,B,1,1\n2,1,3,A,1990,C,1,0\n"
    pairs = _load(tmp_path, HEADER + rows).pairs
    assert [p.left["id"] for p in pairs] == ["left:1", "left:1#2", "left:1"]
    assert [p.right["id"] for p in pairs] == ["right:2", "right:2", "right:3"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (HEADER + "0,1,2,A,1,B,1,1\n1,1,2,Secret,1,B,1,2\n", "line 3 has a label that is neither"),
        (COMMENTS + HEADER + "0,1,2,Secret,1,1\n", "line 5 has 6 columns, not 8"),
        ("a,b,c\n1,2,Secret\n", "is not a label file"),
        ("", "is empty"),
    ],
)
def test_an_invalid_file_is_named_without_its_content(
    tmp_path: Path, text: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message) as caught:
        _load(tmp_path, text)
    assert "Secret" not in str(caught.value)
    assert caught.value.__context__ is None


def test_electronics_takes_its_fields_from_the_tables(tmp_path: Path) -> None:
    _write(tmp_path, "electronics", "ID,Name,Amazon_Price\n1,Moon Lamp,$5\n", "amazon.csv")
    _write(tmp_path, "electronics", "ID,Name,Price\n1,Mars Lamp,$6\n", "best_buy.csv")
    labels = "_id,ltable.ID,rtable.ID,gold\n0,1,1,0\n"
    (pair,) = _load(tmp_path, labels, "electronics").pairs
    assert pair.left == {"id": "left:1", "Name": "Moon Lamp", "Price": "$5"}
    assert pair.right == {"id": "right:1", "Name": "Mars Lamp", "Price": "$6"}

    with pytest.raises(ValueError, match="names a record that its table does not have"):
        _load(tmp_path, labels + "1,1,9,0\n", "electronics")


def _write_split(root: Path, name: Name, **splits: str) -> None:
    folder = root / "raw" / PUBLISHED_SPLITS[name]
    folder.mkdir(parents=True)
    (folder / "tableA.csv").write_text("id,name,zip\n1,Moon,\n2,Mars,11\n")
    (folder / "tableB.csv").write_text("id,name,zip\n1,Moon Bar,10\n")
    for split, rows in splits.items():
        (folder / f"{split}.csv").write_text("ltable_id,rtable_id,label\n" + rows)


@pytest.mark.parametrize("name", list(PUBLISHED_SPLITS))
def test_the_published_split_is_kept(tmp_path: Path, name: Name) -> None:
    _write_split(tmp_path, name, train="1,1,1\n2,1,0\n", valid="2,1,0\n", test="1,1,1\n")
    data = load_magellan_784(tmp_path, name)
    assert data.split is not None
    assert [len(s) for s in (data.split.train, data.split.valid, data.split.test)] == [2, 1, 1]
    assert data.pairs == (*data.split.train, *data.split.valid, *data.split.test)
    first = data.split.train[0]
    assert first.left == {"id": "left:1", "name": "Moon", "zip": None}
    assert first.right == {"id": "right:1", "name": "Moon Bar", "zip": "10"}
    assert first.match is True


@pytest.mark.parametrize(
    ("train", "message"),
    [("1,1,\n", "line 2 has no label"), ("5,1,1\n", "names a record that its table does not")],
)
def test_an_invalid_split_raises(tmp_path: Path, train: str, message: str) -> None:
    _write_split(tmp_path, "movies1", train=train, valid="", test="")
    with pytest.raises(ValueError, match=message):
        load_magellan_784(tmp_path, "movies1")


def test_a_split_file_with_other_columns_raises(tmp_path: Path) -> None:
    _write_split(tmp_path, "movies1", train="", valid="", test="")
    (tmp_path / "raw" / "rotten_imdb" / "train.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="is not a split file"):
        load_magellan_784(tmp_path, "movies1")


def test_an_unknown_name_lists_the_known_ones(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown dataset 'zomato'.*restaurants2"):
        load_magellan_784(tmp_path, "zomato")  # type: ignore[arg-type]
