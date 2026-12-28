"""Tests for the audit of Billiger.de Products. All records are invented."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from examples.research.billiger_audit import (
    FILES,
    aligned,
    count_labels,
    render_report,
    rule,
    shared,
)
from langres.data.billiger import BilligerDataset, Language, OfferPair


def _pair(left: str, right: str, match: bool) -> OfferPair:
    """Sides are written as "<offer id> <product id> <name>"."""

    def offer(text: str) -> tuple[dict[str, str | None], str]:
        offer_id, product, name = text.split(" ", 2)
        record = {"id": offer_id, "brand": None, "name": name, "desc": None, "price": "1.0"}
        return record, product

    (a, first), (b, second) = offer(left), offer(right)
    return OfferPair(left=a, right=b, match=match, products=(first, second), hard_negative=False)


LAMP, LAMP_AGAIN, RED = "1 p1 Lumo Tischlampe", "2 p1 Lumo Tischlampe", "3 p1 Lumo Tischlampe rot"
CHAIR = "4 p2 Sedia Stuhl"


def _dataset(test: tuple[OfferPair, ...], language: Language = "de") -> BilligerDataset:
    train = (_pair("8 p1 Lumo", "9 p2 Sedia", False),)
    valid = (_pair("5 p1 Lumo Lampe", "6 p1 Lumo Lampe", True),)
    return BilligerDataset(language=language, size="small", train=train, valid=valid, test=test)


def test_count_labels_finds_labels_that_differ_from_the_product_ids() -> None:
    found = count_labels(
        [
            _pair(LAMP, LAMP_AGAIN, False),  # same name and product id, but linked by the others
            _pair(LAMP, RED, True),
            _pair(LAMP_AGAIN, RED, True),
            _pair(RED, CHAIR, True),
        ]
    )
    assert (found["pairs"], found["offers"], found["products"], found["matches"]) == (4, 4, 2, 3)
    assert (found["same_product"], found["same_product_non_match"]) == (3, 1)
    assert found["other_product_match"] == 1
    assert found["same_name_non_match"] == 1
    assert found["unlike_names_match"] == 1
    assert found["non_match_inside_cluster"] == 1


def test_the_rule_takes_its_cutoff_from_valid() -> None:
    data = _dataset((_pair(LAMP, LAMP_AGAIN, True), _pair(LAMP, CHAIR, False)))
    found = rule(data)
    assert (found["cutoff"], found["test_f1"], found["product_id_f1"]) == (100.0, 1.0, 1.0)
    assert found["all_match_f1"] == pytest.approx(2 / 3)


def test_shared_counts_offers_and_products() -> None:
    data = _dataset((_pair("5 p1 Lumo Lampe", CHAIR, False),))
    assert shared(data) == {
        "train, valid": {"offers": 0, "products": 1},
        "train, test": {"offers": 0, "products": 2},
        "valid, test": {"offers": 1, "products": 1},
    }


def test_aligned_ignores_names_but_not_labels() -> None:
    german = _dataset((_pair(LAMP, RED, True),))
    english = _dataset((_pair("1 p1 Lumo table lamp", "3 p1 Lumo lamp red", True),), "en")
    assert aligned(german, english)
    assert not aligned(german, _dataset((_pair(LAMP, RED, False),), "en"))


def test_files_are_the_recommended_setting_in_both_languages() -> None:
    assert len(FILES) == 14
    assert all("80cc20" in path for path in FILES)


def test_the_committed_report_matches_the_results() -> None:
    folder = Path("examples/research/results/billiger")
    results = json.loads((folder / "results.json").read_text())
    assert render_report(results) == (folder / "report.md").read_text(encoding="utf-8")
