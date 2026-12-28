"""Tests for the FlexER loader. All records are invented."""

from pathlib import Path

import pytest

from langres.data.flexer import MEANINGS, Name, load_flexer

LAMP, RED_LAMP, CHAIR = (
    "COL title VAL Lumo desk lamp COL price VAL 10.0",
    "COL title VAL Lumo desk lamp red COL price VAL ",
    "COL title VAL Sedia chair\x85 oak COL price VAL 80.0",
)


def _write(folder: Path, name: str, rows: list[tuple[str, str, str]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    text = "".join("\t".join(row) + "\n" for row in rows)
    (folder / name).write_text(text, encoding="utf-8")


def _write_walmart(data_dir: Path, test_label: str = "0000") -> None:
    folder = data_dir / "er_magellan/Structured/Walmart-Amazon"
    _write(folder, "Walmart-Amazon_train_Multilabel.txt", [(LAMP, RED_LAMP, "0111")])
    _write(folder, "Walmart-Amazon_valid_Multilabel.txt", [(LAMP, LAMP, "1111")])
    _write(folder, "Walmart-Amazon_test_Multilabel.txt", [(RED_LAMP, CHAIR, test_label)])


def test_a_pair_keeps_one_label_per_meaning(tmp_path: Path) -> None:
    _write_walmart(tmp_path)
    data = load_flexer(tmp_path, "walmart_amazon")
    (pair,) = data.train
    assert pair.labels == {
        "equivalence": False,
        "same_brand": True,
        "same_main_category": True,
        "same_general_category": True,
    }
    assert pair.left == {"id": "1", "title": "Lumo desk lamp", "price": "10.0"}
    assert pair.right == {"id": "2", "title": "Lumo desk lamp red", "price": None}


def test_equal_texts_have_equal_ids_across_splits(tmp_path: Path) -> None:
    _write_walmart(tmp_path)
    data = load_flexer(tmp_path, "walmart_amazon")
    assert [data.valid[0].left["id"], data.valid[0].right["id"]] == ["1", "1"]
    assert [data.test[0].left["id"], data.test[0].right["id"]] == ["2", "3"]


def test_amazon_mi_joins_one_file_per_meaning(tmp_path: Path) -> None:
    folder = tmp_path / "Amazon/Amazon-Website"
    for split in ("train", "valid", "test"):
        for number, label in enumerate("01101"):
            _write(folder, f"Amazon-Website_{split}{number}.txt", [(LAMP, CHAIR, label)])
    data = load_flexer(tmp_path, "amazon_mi")
    assert tuple(data.test[0].labels) == MEANINGS["amazon_mi"]
    assert list(data.test[0].labels.values()) == [False, True, True, False, True]

    _write(folder, "Amazon-Website_valid3.txt", [(LAMP, RED_LAMP, "1")])
    with pytest.raises(ValueError, match="valid files of amazon_mi do not have the same pairs"):
        load_flexer(tmp_path, "amazon_mi")


@pytest.mark.parametrize("label", ["011", "01112", "0x11", ""])
def test_a_wrong_label_is_an_error_that_does_not_quote_data(tmp_path: Path, label: str) -> None:
    _write_walmart(tmp_path, test_label=label)
    with pytest.raises(ValueError, match="test_Multilabel.txt line 1 is not two texts") as error:
        load_flexer(tmp_path, "walmart_amazon")
    assert "Lumo" not in str(error.value)


def test_a_text_without_fields_is_an_error(tmp_path: Path) -> None:
    _write(tmp_path / "WDC/WDC_small", "WDC_small_train_Multilabel.txt", [("Lumo", LAMP, "111")])
    with pytest.raises(ValueError, match="does not start with") as error:
        load_flexer(tmp_path, "wdc")
    assert "Lumo" not in str(error.value)


def test_unknown_name_and_missing_file(tmp_path: Path) -> None:
    unknown: Name = "beer"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="unknown dataset 'beer'"):
        load_flexer(tmp_path, unknown)
    with pytest.raises(FileNotFoundError):
        load_flexer(tmp_path, "wdc")
