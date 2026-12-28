"""Tests for the Billiger.de Products loader. All records are invented."""

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from langres.data.billiger import Language, Size, load_billiger

FOLDERS = {
    "training-sets/products80cc20rnd000un_train_small": 1,
    "validation-sets/products80cc20rnd000un_valid_small": 2,
    "gold-standards_adjusted/products80cc20rnd050un_gs": 3,
}


def _row(first_id: int, **changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"pair_id": f"{first_id}#99", "label": 1, "is_hard_negative": False}
    for side, offer_id in (("left", first_id), ("right", 99)):
        row |= {
            f"id_{side}": offer_id,
            f"brand_{side}": None,
            f"name_{side}": "Lumo Tischlampe",
            f"desc_{side}": "",
            f"price_{side}": 10.5,
            f"product_id_{side}": 7,
        }
    return row | changes


def _write(data_dir: Path, name: str, row: dict[str, Any], language: str = "de") -> None:
    path = data_dir / f"solute_{language}" / f"{name}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")


def _write_all(data_dir: Path, language: str = "de") -> None:
    for name, first_id in FOLDERS.items():
        _write(data_dir, name, _row(first_id), language)


def test_reads_the_recommended_files(tmp_path: Path) -> None:
    _write_all(tmp_path)
    data = load_billiger(tmp_path, "de", "small")
    assert [pair.left["id"] for pair in (*data.train, *data.valid, *data.test)] == ["1", "2", "3"]


def test_a_record_has_no_product_id(tmp_path: Path) -> None:
    _write_all(tmp_path)
    changed = _row(3, label=0, product_id_right=8, is_hard_negative=True)
    _write(tmp_path, "gold-standards_adjusted/products80cc20rnd050un_gs", changed)
    (pair,) = load_billiger(tmp_path, "de", "small").test
    assert pair.left == {
        "id": "3",
        "brand": None,
        "name": "Lumo Tischlampe",
        "desc": None,
        "price": "10.5",
    }
    assert pair.products == ("7", "8")
    assert (pair.match, pair.hard_negative) == (False, True)


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"label": 2}, "label"),
        ({"label": "1"}, "label"),
        ({"name_left": None}, "name_left"),
        ({"seller": "Lumo"}, "seller"),
    ],
)
def test_an_invalid_row_is_an_error_that_does_not_quote_data(
    tmp_path: Path, changes: dict[str, Any], field: str
) -> None:
    _write_all(tmp_path)
    _write(tmp_path, "gold-standards_adjusted/products80cc20rnd050un_gs", _row(3, **changes))
    with pytest.raises(ValueError, match=f"gs.json.gz line 1 is invalid: {field}$") as error:
        load_billiger(tmp_path, "de", "small")
    assert "Lumo" not in str(error.value)


def test_unknown_arguments_and_missing_files(tmp_path: Path) -> None:
    language: Language = "fr"  # type: ignore[assignment]
    size: Size = "huge"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="unknown language 'fr'"):
        load_billiger(tmp_path, language)
    with pytest.raises(ValueError, match="unknown size 'huge'"):
        load_billiger(tmp_path, "de", size)
    with pytest.raises(FileNotFoundError):
        load_billiger(tmp_path)
