"""Loader for the FlexER datasets: product pairs with one label per meaning of "the same".

Genossar et al., FlexER: Flexible Entity Resolution for Multiple Intents (SIGMOD 2023,
arXiv 2209.07569) label the same pair several times: is it the same product, the same brand,
the same category? The paper calls such a meaning an intent. The three datasets are AmazonMI
(product titles from Amazon), Walmart-Amazon and WDC (offers from many web shops).

Licence of the data: the repository https://github.com/BarGenossar/FlexER is Apache-2.0. That
covers what its authors own, such as the labels, but not necessarily the product texts, which
come from Amazon, Walmart and other web shops; the repository says nothing about them. The WDC
offers come from the Common Crawl, whose terms of use apply. So no data is shipped. The download and the audit live in ``examples/research/flexer_audit.py``.

Know this before using the data (counts are in the generated report):

* **The files number the meanings, they do not name them.** The names in :data:`MEANINGS`
  follow the order of the paper's Table 4. For Walmart-Amazon and WDC the share of positive
  labels agrees with that table. For AmazonMI it only comes close, and the last label is
  stricter than the paper's definition.
* **WDC repeats pairs**, also between train and test.
* **There are no record ids and no entity labels**, only pairs of texts, so
  :mod:`langres.data.registry` lists the collection as external.
"""

import re
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

__all__ = ["DATASETS", "MEANINGS", "FlexERDataset", "LabelledPair", "Name", "load_flexer"]

Name = Literal["amazon_mi", "walmart_amazon", "wdc"]
DATASETS: tuple[Name, ...] = get_args(Name)

#: Dataset -> the meanings of "the same", in the order of the label files.
MEANINGS: dict[Name, tuple[str, ...]] = {
    "amazon_mi": (
        "equivalence",
        "same_brand",
        "similar_category_set",
        "same_main_category",
        "same_main_category_and_similar_category_set",
    ),
    "walmart_amazon": (
        "equivalence",
        "same_brand",
        "same_main_category",
        "same_general_category",
    ),
    "wdc": ("equivalence", "same_category", "same_general_category"),
}

#: Dataset -> the start of its file names.
_FILES: dict[Name, str] = {
    "amazon_mi": "Amazon/Amazon-Website/Amazon-Website",
    "walmart_amazon": "er_magellan/Structured/Walmart-Amazon/Walmart-Amazon",
    "wdc": "WDC/WDC_small/WDC_small",
}
_FIELD = re.compile(r"(?:^|\s)COL (\S+) VAL(?=\s|$)")


class LabelledPair(BaseModel):
    """Two records and one label per meaning.

    ``labels`` has the keys of :data:`MEANINGS` for this dataset, in that order. The records
    have the fields of the source, empty ones as ``None``. The source has no record ids:
    ``id`` numbers the distinct texts of a dataset in file order, so equal texts have equal ids.
    """

    model_config = ConfigDict(frozen=True)

    left: dict[str, str | None]
    right: dict[str, str | None]
    labels: dict[str, bool]


class FlexERDataset(BaseModel):
    """One of the three datasets with its published split, in file order."""

    model_config = ConfigDict(frozen=True)

    name: Name
    train: tuple[LabelledPair, ...]
    valid: tuple[LabelledPair, ...]
    test: tuple[LabelledPair, ...]


def _read(path: Path, digits: int) -> list[tuple[str, str, str]]:
    """Return both texts and the ``digits`` labels of every line."""
    rows = []
    # Only "\n" ends a line here: some titles contain other characters that splitlines() cuts at.
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        columns = line.split("\t")
        if len(columns) != 3 or not re.fullmatch(f"[01]{{{digits}}}", columns[2].strip()):
            raise ValueError(f"{path.name} line {number} is not two texts and {digits} label(s)")
        rows.append((columns[0].strip(), columns[1].strip(), columns[2].strip()))
    return rows


def _read_split(data_dir: Path, name: Name, split: str) -> list[tuple[str, str, str]]:
    start, digits = f"{_FILES[name]}_{split}", len(MEANINGS[name])
    if name != "amazon_mi":
        return _read(data_dir / f"{start}_Multilabel.txt", digits)
    # AmazonMI has one file per meaning, all with the same pairs in the same order.
    files = [_read(data_dir / f"{start}{i}.txt", 1) for i in range(digits)]
    texts = [[row[:2] for row in rows] for rows in files]
    if any(other != texts[0] for other in texts[1:]):
        raise ValueError(f"the {split} files of {name} do not have the same pairs")
    return [(rows[0][0], rows[0][1], "".join(r[2] for r in rows)) for rows in zip(*files)]


def _parse_record(text: str) -> dict[str, str | None]:
    """Read ``COL title VAL some text COL price VAL 1.0``."""
    parts = _FIELD.split(text)
    if parts[0].strip() or len(parts) < 3:
        raise ValueError("a record does not start with 'COL <field> VAL'")
    return {
        name: value.strip() or None for name, value in zip(parts[1::2], parts[2::2], strict=True)
    }


def load_flexer(data_dir: Path, name: Name) -> FlexERDataset:
    """Load one dataset from files you downloaded.

    Args:
        data_dir: A copy of the folder ``data`` of the FlexER repository.
        name: One of :data:`DATASETS`.

    Raises:
        ValueError: If the name is unknown or a file is invalid. The message never quotes data.
        FileNotFoundError: If a file is missing.
    """
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, expected one of: {', '.join(DATASETS)}")
    ids: dict[str, int] = {}

    def record(text: str) -> dict[str, str | None]:
        return {"id": str(ids.setdefault(text, len(ids) + 1)), **_parse_record(text)}

    def load(split: str) -> tuple[LabelledPair, ...]:
        return tuple(
            LabelledPair(
                left=record(left),
                right=record(right),
                labels={
                    meaning: digit == "1"
                    for meaning, digit in zip(MEANINGS[name], digits, strict=True)
                },
            )
            for left, right, digits in _read_split(data_dir, name, split)
        )

    return FlexERDataset(name=name, train=load("train"), valid=load("valid"), test=load("test"))
