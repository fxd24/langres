"""Loader for the 24 "784" datasets of the Magellan Data Repository: small labelled sets.

Students of a data science course at the University of Wisconsin-Madison crawled two web
sites each and labelled 373 to 600 pairs of records (Das et al., The Magellan Data
Repository). The topics are restaurants, movies, books, e-books, music, anime, beer,
bikes, citations, cosmetics, electronics and baby products.

Licence of the data: not stated
(https://sites.google.com/site/anhaidgroup/useful-stuff/the-magellan-data-repository, nor in
the repository of the later study), so no data is shipped. The download and the audit live in
``examples/research/magellan_784_audit.py``.

Know this before using the data (counts are in the generated report):

* **Only two datasets have a published split.** A later study (Jantory/cross-dataset-em-study)
  split ``restaurants2``, which it calls ``zomato_yelp``, and ``movies1``, its ``rotten_imdb``.
  These two are read from the study's files. For the other 22, :attr:`Magellan784Dataset.split`
  is ``None``: any split is your choice, so say which one you used.
* **There are no entity labels**, only labelled pairs, so :mod:`langres.data.registry` lists
  the collection as external instead of as a loadable benchmark.
* **Fields are those of the label file.** The two source tables have more, but in some datasets
  their ids are not the ones in the labels. ``electronics`` has only ids in its label file, and
  there the ids do fit, so its fields come from the tables.
"""

import csv
import io
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

__all__ = [
    "DATASETS",
    "PUBLISHED_SPLITS",
    "Magellan784Dataset",
    "Name",
    "PublishedSplit",
    "RecordPair",
    "load_magellan_784",
]

logger = logging.getLogger(__name__)

Name = Literal[
    "anime",
    "baby_products",
    "beer",
    "bikes",
    "books1",
    "books2",
    "books3",
    "books4",
    "books5",
    "citations",
    "cosmetics",
    "ebooks1",
    "ebooks2",
    "electronics",
    "movies1",
    "movies2",
    "movies3",
    "movies4",
    "movies5",
    "music",
    "restaurants1",
    "restaurants2",
    "restaurants3",
    "restaurants4",
]
DATASETS: tuple[Name, ...] = get_args(Name)

#: Dataset -> the name the later study gave it, for the two datasets it split.
PUBLISHED_SPLITS: dict[Name, str] = {"restaurants2": "zomato_yelp", "movies1": "rotten_imdb"}

#: The name of the label column in the label files, in lower case.
_LABEL_COLUMNS = frozenset(
    {"gold", "gold_label", "label", "match_label", "class_label", "is_match", "product_is_match"}
)

#: One record: ``id`` and the fields under the names the source gave them, empty ones as ``None``.
Record = dict[str, str | None]


class RecordPair(BaseModel):
    """Two records and whether the dataset calls them the same thing.

    The records are dictionaries, which every langres model accepts. Both sides use the same
    name for the same field, but some fields exist on one side only. ``id`` is the id in the
    source with ``left:`` or ``right:`` in front. In a few datasets one id occurs with
    different values; the later variants get ``#2``, ``#3`` and so on, so that an id always
    stands for one record text.
    """

    model_config = ConfigDict(frozen=True)

    left: Record
    right: Record
    match: bool


class PublishedSplit(BaseModel):
    """The split of the later study, in file order."""

    model_config = ConfigDict(frozen=True)

    train: tuple[RecordPair, ...]
    valid: tuple[RecordPair, ...]
    test: tuple[RecordPair, ...]


class Magellan784Dataset(BaseModel):
    """One of the 24 datasets.

    Attributes:
        name: The name in the repository.
        pairs: All labelled pairs in file order; with a published split: train, valid, test.
        unlabelled: Rows left out because their label is empty.
        split: The published split, or ``None`` where nobody published one.
    """

    model_config = ConfigDict(frozen=True)

    name: Name
    pairs: tuple[RecordPair, ...]
    unlabelled: int = 0
    split: PublishedSplit | None = None


def _read_rows(path: Path) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """Return the header and the numbered rows, without leading ``#`` lines and empty lines."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        # What is not UTF-8 is Windows text, or was damaged before it was published.
        text = raw.decode("cp1252", errors="replace")
    skipped = 0
    while text.startswith("#"):
        text = text.partition("\n")[2]
        skipped += 1
    # Fields may contain line breaks, so the reader must see the original ones.
    reader = csv.reader(io.StringIO(text, newline=""))
    rows = [(skipped + reader.line_num, row) for row in reader if row]
    if not rows:
        raise ValueError(f"{path.name} is empty")
    header = rows[0][1]
    for line, row in rows[1:]:
        if len(row) != len(header):
            raise ValueError(f"{path.name} line {line} has {len(row)} columns, not {len(header)}")
    return header, rows[1:]


def _parse_label(value: str, path: Path, line: int) -> bool | None:
    try:
        return {"0": False, "1": True, "": None}[value.strip()]
    except KeyError:
        pass
    # Raised outside the handler, so the value is not attached to the error.
    raise ValueError(f"{path.name} line {line} has a label that is neither 0, 1 nor empty")


def _record(names: list[str], values: list[str]) -> Record:
    return {name: value.strip() or None for name, value in zip(names, values, strict=True)}


def _read_labelled(path: Path) -> Iterator[tuple[str, str, Record, Record, bool | None]]:
    """Yield both ids, both records without ids, and the label of every row of a label file."""
    header, rows = _read_rows(path)
    # citations has one column "table.X" that belongs to the left table.
    left = [i for i, name in enumerate(header) if name.startswith(("ltable.", "table."))]
    right = [i for i, name in enumerate(header) if name.startswith("rtable.")]
    if header[-1].lower() not in _LABEL_COLUMNS or not left or not right:
        raise ValueError(f"{path.name} is not a label file of the 784 datasets")

    def side(row: list[str], columns: list[int]) -> tuple[str, Record]:
        # The first column of each side is its id, whatever its name.
        names = [header[i].partition(".")[2] for i in columns[1:]]
        return row[columns[0]].strip(), _record(names, [row[i] for i in columns[1:]])

    for line, row in rows:
        (left_id, left_record), (right_id, right_record) = side(row, left), side(row, right)
        yield left_id, right_id, left_record, right_record, _parse_label(row[-1], path, line)


def _read_table(path: Path, rename: dict[str, str] | None = None) -> dict[str, Record]:
    """Read a table whose first column is the id."""
    header, rows = _read_rows(path)
    names = [(rename or {}).get(name, name) for name in header[1:]]
    return {row[0].strip(): _record(names, row[1:]) for _, row in rows}


def _look_up(table: dict[str, Record], record_id: str, path: Path) -> Record:
    if record_id not in table:
        raise ValueError(f"{path.name} names a record that its table does not have")
    return table[record_id]


class _Ids:
    """Gives every distinct record text of one side its own id."""

    def __init__(self, side: str) -> None:
        self._side = side
        self._variants: dict[str, list[Record]] = {}

    def add(self, source_id: str, record: Record) -> Record:
        variants = self._variants.setdefault(source_id, [])
        if record not in variants:
            variants.append(record)
        number = variants.index(record) + 1
        suffix = f"#{number}" if number > 1 else ""
        return {"id": f"{self._side}:{source_id}{suffix}", **record}


def _load_split(folder: Path) -> PublishedSplit:
    left, right = _read_table(folder / "tableA.csv"), _read_table(folder / "tableB.csv")

    def load(split: str) -> tuple[RecordPair, ...]:
        path = folder / f"{split}.csv"
        header, rows = _read_rows(path)
        if header != ["ltable_id", "rtable_id", "label"]:
            raise ValueError(f"{path.name} is not a split file")
        pairs = []
        for line, (left_id, right_id, label) in rows:
            match = _parse_label(label, path, line)
            if match is None:
                raise ValueError(f"{path.name} line {line} has no label")
            pairs.append(
                RecordPair(
                    left={"id": f"left:{left_id}", **_look_up(left, left_id, path)},
                    right={"id": f"right:{right_id}", **_look_up(right, right_id, path)},
                    match=match,
                )
            )
        return tuple(pairs)

    return PublishedSplit(train=load("train"), valid=load("valid"), test=load("test"))


def load_magellan_784(data_dir: Path, name: Name) -> Magellan784Dataset:
    """Load one dataset from files you downloaded.

    Args:
        data_dir: Folder with the files under the paths they have at their source:
            ``784_data/<name>/csv_files/labeled_data.csv``, for ``electronics`` also
            ``amazon.csv`` and ``best_buy.csv`` next to it, and for the two datasets with a
            published split only ``raw/<name in the study>/{tableA,tableB,train,valid,test}.csv``.
        name: One of :data:`DATASETS`.

    Raises:
        ValueError: If the name is unknown or a file is invalid. The message never quotes data.
        FileNotFoundError: If a file is missing.
    """
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}, expected one of: {', '.join(DATASETS)}")
    if name in PUBLISHED_SPLITS:
        split = _load_split(data_dir / "raw" / PUBLISHED_SPLITS[name])
        return Magellan784Dataset(
            name=name, pairs=(*split.train, *split.valid, *split.test), split=split
        )

    folder = data_dir / "784_data" / name / "csv_files"
    path = folder / "labeled_data.csv"
    rows = list(_read_labelled(path))
    if name == "electronics":
        amazon = _read_table(folder / "amazon.csv", rename={"Amazon_Price": "Price"})
        best_buy = _read_table(folder / "best_buy.csv")
        rows = [
            (a, b, _look_up(amazon, a, path), _look_up(best_buy, b, path), match)
            for a, b, _, _, match in rows
        ]
    left_ids, right_ids = _Ids("left"), _Ids("right")
    pairs = tuple(
        RecordPair(left=left_ids.add(a, left), right=right_ids.add(b, right), match=match)
        for a, b, left, right, match in rows
        if match is not None
    )
    unlabelled = len(rows) - len(pairs)
    if unlabelled:
        logger.warning("%s: left out %d row(s) without a label", name, unlabelled)
    return Magellan784Dataset(name=name, pairs=pairs, unlabelled=unlabelled)
