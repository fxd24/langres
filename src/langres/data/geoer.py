"""Loader for GeoER: labelled pairs of places from OpenStreetMap, Foursquare and Yelp.

Balsebre et al. (2022) published eight sub-datasets: Edinburgh, Pittsburgh, Singapore
and Toronto, each matching OpenStreetMap to Foursquare (``osm_fsq``) or to Yelp
(``osm_yelp``). Every line of the source is a pair of places and a label, already split
into train, valid and test. This module reads those lines and keeps the split as it is.

Licence of the data: not stated (https://github.com/PasqualeTurin/Geo-ER), so no data is
shipped. The download, the
audit of the data and the baselines live in ``examples/research/geoer_baselines.py``.

Know this before using the data (counts are in the generated report):

* **There are no record ids.** :attr:`PlaceRecord.id` is a hash of the side and the
  text, so two source rows with the same text count as one record.
* **There are no entity labels.** Joining the matching pairs into clusters puts some
  pairs that are labelled as non-matches inside one cluster. This module therefore
  offers pairs only, and :mod:`langres.data.registry` lists the dataset as external
  instead of as a loadable benchmark, which would need clusters.
* **The split is by pair, not by record.** Many test records also occur in train.
"""

import hashlib
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

__all__ = [
    "CITIES",
    "SOURCES",
    "SPLITS",
    "City",
    "GeoERDataset",
    "PlacePair",
    "PlaceRecord",
    "Source",
    "Split",
    "load_geoer",
    "load_pairs",
]

Source = Literal["osm_fsq", "osm_yelp"]
City = Literal["edi", "pit", "sin", "tor"]
Split = Literal["train", "valid", "test"]

SOURCES: tuple[Source, ...] = ("osm_fsq", "osm_yelp")
CITIES: tuple[City, ...] = ("edi", "pit", "sin", "tor")
SPLITS: tuple[Split, ...] = ("train", "valid", "test")

_RECORD = re.compile(
    r"\s*COL name VAL (?P<name>.*?)\s*COL latitude VAL (?P<latitude>.*?)"
    r"\s*COL longitude VAL (?P<longitude>.*?)\s*COL address VAL (?P<address>.*?)"
    r"\s*COL postalCode VAL(?P<postal_code>.*)"
)
_MISSING = frozenset({"", "nan", "null", "none"})


class PlaceRecord(BaseModel):
    """One place.

    Attributes:
        id: Hash of the side (left or right) and the text; the dataset has no ids of its own.
        name: Never empty. Kept as it is, because a place can be called "Null".
        latitude: Decimal degrees, or ``None`` if missing.
        longitude: Decimal degrees, or ``None`` if missing.
        address: Street address, or ``None`` if missing.
        postal_code: Postal code as written, or ``None`` if missing.
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True, hide_input_in_errors=True)

    id: str
    name: str = Field(min_length=1)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    address: str | None = None
    postal_code: str | None = None

    @field_validator("latitude", "longitude", "address", "postal_code", mode="before")
    @classmethod
    def _missing_to_none(cls, value: object) -> object:
        return None if str(value).strip().lower() in _MISSING else value


class PlacePair(BaseModel):
    """Two places and whether the dataset calls them the same place.

    ``left`` is from OpenStreetMap, ``right`` from Foursquare or Yelp.
    """

    model_config = ConfigDict(frozen=True)

    left: PlaceRecord
    right: PlaceRecord
    match: bool


class GeoERDataset(BaseModel):
    """One of the eight sub-datasets, with the published split in file order."""

    model_config = ConfigDict(frozen=True)

    source: Source
    city: City
    train: tuple[PlacePair, ...]
    valid: tuple[PlacePair, ...]
    test: tuple[PlacePair, ...]


def _parse_record(text: str, origin: str) -> PlaceRecord:
    found = _RECORD.fullmatch(text)
    if found is None:
        raise ValueError("unknown record format")
    digest = hashlib.sha256(text.strip().encode()).hexdigest()[:16]
    return PlaceRecord.model_validate({"id": f"{origin}:{digest}", **found.groupdict()})


def load_pairs(path: Path) -> tuple[PlacePair, ...]:
    """Read one split file, keeping every line and its order, duplicates included.

    Raises:
        ValueError: If a line is invalid. It names the line, never its content.
    """
    pairs = []
    # Only "\n" ends a line here: splitlines() would also break on rare characters
    # that may occur inside a name.
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            left, right, label = line.split("\t")
            pairs.append(
                PlacePair(
                    left=_parse_record(left, "left"),
                    right=_parse_record(right, "right"),
                    match={"0": False, "1": True}[label.strip()],
                )
            )
            continue
        except (ValidationError, ValueError, KeyError):
            pass
        # Raised outside the handler, so the original error and its input are not attached.
        raise ValueError(f"{path.name} line {number} is not a valid GeoER pair")
    return tuple(pairs)


def load_geoer(data_dir: Path, source: Source, city: City) -> GeoERDataset:
    """Load one sub-dataset from a copy of the source's ``data/train_valid_test``.

    Args:
        data_dir: Folder that holds ``<source>/<city>/{train,valid,test}.txt``.
        source: ``osm_fsq`` or ``osm_yelp``.
        city: ``edi``, ``pit``, ``sin`` or ``tor``.
    """
    train, valid, test = (load_pairs(data_dir / source / city / f"{s}.txt") for s in SPLITS)
    return GeoERDataset(source=source, city=city, train=train, valid=valid, test=test)
