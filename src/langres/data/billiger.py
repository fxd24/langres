"""Loader for Billiger.de Products: German product offers with an English translation.

Steiner et al., Billiger.de Products: A Bilingual Entity Matching Benchmark (arXiv 2609.37713),
label pairs of offers from the German price comparison site billiger.de. This loader reads the
setting the authors recommend: 80 % corner cases, tested on the Half-Seen test set, where half
of the products do not occur in training. Train and valid are the Seen sets, as in the paper.

Licence of the data: not stated
(https://github.com/wbsg-uni-mannheim/billiger-de-products). The authors release it "with the
permission of solute GmbH", the operator of billiger.de, which is not a licence for others. So
no data is shipped. The download and the audit live in ``examples/research/billiger_audit.py``.

Know this before using the data (counts are in the generated report):

* **Train and test labels follow different rules.** In train and valid a pair is a match if both
  offers have the same product id. In test the authors corrected labels by hand, where a GPT
  matcher disagreed with them.
* **There are product ids, but the test labels overrule them**, so :mod:`langres.data.registry`
  lists the dataset as external with labelled pairs, not entities.
"""

import gzip
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

__all__ = ["BilligerDataset", "Language", "OfferPair", "Size", "load_billiger"]

Language = Literal["de", "en"]
Size = Literal["small", "medium", "large"]


class OfferPair(BaseModel):
    """Two offers and whether they are the same product.

    Attributes:
        left: The offer: ``id``, ``brand``, ``name``, ``desc`` and ``price`` in euros.
        right: The other offer, with the same fields.
        match: The label.
        products: The product id of each side. It almost gives away the label, so never show
            it to a matcher.
        hard_negative: Whether the source chose the pair as a similar non-match. In test, some
            of these were relabelled as matches.
    """

    model_config = ConfigDict(frozen=True)

    left: dict[str, str | None]
    right: dict[str, str | None]
    match: bool
    products: tuple[str, str]
    hard_negative: bool


class BilligerDataset(BaseModel):
    """The recommended setting in one language, in file order."""

    model_config = ConfigDict(frozen=True)

    language: Language
    size: Size
    train: tuple[OfferPair, ...]
    valid: tuple[OfferPair, ...]
    test: tuple[OfferPair, ...]


class _Row(BaseModel):
    """One line of a source file."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id_left: int
    brand_left: str | None
    name_left: str
    desc_left: str | None
    price_left: float
    product_id_left: int
    id_right: int
    brand_right: str | None
    name_right: str
    desc_right: str | None
    price_right: float
    product_id_right: int
    pair_id: str
    label: int = Field(ge=0, le=1)
    is_hard_negative: bool

    def to_pair(self) -> OfferPair:
        return OfferPair(
            left=_offer(
                self.id_left, self.brand_left, self.name_left, self.desc_left, self.price_left
            ),
            right=_offer(
                self.id_right, self.brand_right, self.name_right, self.desc_right, self.price_right
            ),
            match=self.label == 1,
            products=(str(self.product_id_left), str(self.product_id_right)),
            hard_negative=self.is_hard_negative,
        )


def _offer(
    offer_id: int, brand: str | None, name: str, desc: str | None, price: float
) -> dict[str, str | None]:
    return {
        "id": str(offer_id),
        "brand": brand or None,
        "name": name or None,
        "desc": desc or None,
        "price": str(price),
    }


def _read(path: Path) -> tuple[OfferPair, ...]:
    pairs = []
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            try:
                row = _Row.model_validate_json(line)
            except ValidationError as error:
                fields = sorted({str(e["loc"][0]) if e["loc"] else "JSON" for e in error.errors()})
            else:
                pairs.append(row.to_pair())
                continue
            # Raised outside the handler, because the validation error quotes the data.
            raise ValueError(f"{path.name} line {number} is invalid: {', '.join(fields)}")
    return tuple(pairs)


def load_billiger(
    data_dir: Path, language: Language = "de", size: Size = "large"
) -> BilligerDataset:
    """Load the recommended setting from files you downloaded.

    Args:
        data_dir: A copy of the folder ``data`` of the repository, with the unpacked folders
            ``solute_de`` and ``solute_en``.
        language: German or its English translation. Pairs, ids and labels are the same.
        size: Which train and valid set. The test set is the same for all sizes.

    Raises:
        ValueError: If an argument is unknown or a file is invalid. The message never quotes data.
        FileNotFoundError: If a file is missing.
    """
    if language not in get_args(Language):
        raise ValueError(f"unknown language {language!r}, expected 'de' or 'en'")
    if size not in get_args(Size):
        raise ValueError(f"unknown size {size!r}, expected 'small', 'medium' or 'large'")
    folder = data_dir / f"solute_{language}"
    return BilligerDataset(
        language=language,
        size=size,
        train=_read(folder / f"training-sets/products80cc20rnd000un_train_{size}.json.gz"),
        valid=_read(folder / f"validation-sets/products80cc20rnd000un_valid_{size}.json.gz"),
        test=_read(folder / "gold-standards_adjusted/products80cc20rnd050un_gs.json.gz"),
    )
