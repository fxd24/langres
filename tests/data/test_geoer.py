"""Tests for the GeoER loader. All places are invented."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from langres.data.geoer import PlaceRecord, load_geoer, load_pairs


def _place(
    name: str, lat: str = "1.5", lon: str = "2.5", address: str = " ", code: str = " "
) -> str:
    return (
        f"COL name VAL {name} COL latitude VAL {lat} COL longitude VAL {lon} "
        f"COL address VAL {address} COL postalCode VAL {code} "
    )


def _write(path: Path, *lines: tuple[str, str, str], end: str = "\r\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join("\t".join(line) + end for line in lines).encode())
    return path


@pytest.mark.parametrize("end", ["\n", "\r\n"])
def test_load_pairs_reads_every_field(tmp_path: Path, end: str) -> None:
    left = _place("Moon Café", "-10.25", "20.5", "Crater Lane, 7", "MO1 2ON")
    path = _write(tmp_path / "train.txt", (left, _place("Moon Cafe"), "1"), end=end)
    (pair,) = load_pairs(path)
    assert pair.match is True
    assert pair.left.model_dump(exclude={"id"}) == {
        "name": "Moon Café",
        "latitude": -10.25,
        "longitude": 20.5,
        "address": "Crater Lane, 7",
        "postal_code": "MO1 2ON",
    }
    assert pair.right.address is None
    assert pair.right.postal_code is None


@pytest.mark.parametrize("missing", ["", "nan", "NaN", "null", "None"])
def test_missing_values_become_none_but_a_name_is_kept(tmp_path: Path, missing: str) -> None:
    line = (_place("Null", missing, missing, missing, missing), _place("B"), "0")
    (pair,) = load_pairs(_write(tmp_path / "test.txt", line))
    assert pair.match is False
    assert pair.left.model_dump(exclude={"id"}) == {
        "name": "Null",
        "latitude": None,
        "longitude": None,
        "address": None,
        "postal_code": None,
    }


def test_ids_depend_on_the_side_and_the_text_only(tmp_path: Path) -> None:
    a, b = _place("A"), _place("B")
    path = _write(tmp_path / "train.txt", (a, b, "1"), (a, a, "0"), (a, b, "1"))
    first, second, repeated = load_pairs(path)
    assert repeated == first  # repeated lines are kept
    assert first.left.id == second.left.id
    assert first.left.id != second.right.id
    assert first.right.id != second.right.id


def test_rare_line_separators_inside_a_name_do_not_split_the_line(tmp_path: Path) -> None:
    path = _write(tmp_path / "train.txt", (_place("Twin\u2028Peaks"), _place("B"), "0"))
    assert load_pairs(path)[0].left.name == "Twin\u2028Peaks"


@pytest.mark.parametrize(
    "bad",
    [
        (_place("Secret Place"), _place("B"), "2"),
        (_place("Secret Place"), _place("B")),
        ("name Secret Place", _place("B"), "1"),
        (_place("Secret Place", lat="north"), _place("B"), "1"),
        (_place("Secret Place", lat="95"), _place("B"), "1"),
        (_place(""), _place("Secret Place"), "1"),
    ],
)
def test_an_invalid_line_is_named_without_its_content(tmp_path: Path, bad: tuple[str, ...]) -> None:
    path = tmp_path / "valid.txt"
    path.write_text("\t".join((_place("A"), _place("B"), "1")) + "\n" + "\t".join(bad) + "\n")
    with pytest.raises(ValueError, match="valid.txt line 2 is not a valid GeoER pair") as caught:
        load_pairs(path)
    assert "Secret" not in str(caught.value)
    assert caught.value.__context__ is None


def test_a_record_needs_a_name() -> None:
    with pytest.raises(ValidationError):
        PlaceRecord(id="x", name=" ")


def test_load_geoer_keeps_the_published_splits(tmp_path: Path) -> None:
    folder = tmp_path / "osm_yelp" / "sin"
    for split, count in (("train", 3), ("valid", 1), ("test", 2)):
        rows = [(_place(f"{split} {i}"), _place("B"), str(i % 2)) for i in range(count)]
        _write(folder / f"{split}.txt", *rows)
    dataset = load_geoer(tmp_path, "osm_yelp", "sin")
    assert (dataset.source, dataset.city) == ("osm_yelp", "sin")
    assert [len(s) for s in (dataset.train, dataset.valid, dataset.test)] == [3, 1, 2]
    assert [pair.left.name for pair in dataset.train] == ["train 0", "train 1", "train 2"]
