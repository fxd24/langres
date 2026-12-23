"""Tests for the GeoER baselines. All places are invented."""

from __future__ import annotations

import hashlib
import io
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from examples.research import geoer_baselines as baselines
from examples.research.geoer_baselines import (
    FEATURES,
    FILES,
    PUBLISHED_F1,
    PUBLISHED_SIZES,
    audit,
    best_cutoff,
    langres_scores,
    prepare,
    score_with_intervals,
)
from langres.architectures import FuzzyString
from langres.core.feature import FeatureSpec
from langres.data.geoer import CITIES, SOURCES, GeoERDataset, PlacePair, PlaceRecord


def _record(record_id: str, name: str = "Moon Cafe", **values: object) -> PlaceRecord:
    return PlaceRecord.model_validate(
        {"id": record_id, "name": name, "latitude": 1.0, "longitude": 1.0, **values}
    )


def _pair(left: str, right: str, match: bool) -> PlacePair:
    return PlacePair(left=_record(f"left:{left}"), right=_record(f"right:{right}"), match=match)


def test_best_cutoff_includes_ties_and_prefers_the_highest() -> None:
    match = np.array([True, True, False, True, False])
    # Cutting between the two scores of 0.5 is impossible, so both count.
    cutoff, f1 = best_cutoff(np.array([0.9, 0.5, 0.5, 0.4, 0.1]), match)
    assert cutoff == 0.4
    assert f1 == pytest.approx(6 / 7)
    assert best_cutoff(np.array([3.0, 2.0]), np.array([True, False])) == (3.0, 1.0)


def test_prepare_computes_the_columns() -> None:
    pairs = [
        PlacePair(
            left=_record("l", "Moon Cafe", address="Crater 7", postal_code="MO1 2ON"),
            right=_record("r", "MOON CAFE", address="Crater 7", postal_code="mo12on"),
            match=True,
        ),
        PlacePair(left=_record("l", "Moon"), right=_record("r", "Zoo", latitude=None), match=False),
    ]
    table = prepare(pairs)
    columns = dict(zip(FEATURES, table.features.T, strict=True))
    assert columns["name_ratio"][0] == 100
    assert columns["address_token_sort"].tolist() == [100, -1]
    assert columns["postcode_equal"].tolist() == [1, 0]
    assert columns["postcode_missing"].tolist() == [0, 1]
    assert columns["left_address_missing"].tolist() == [0, 1]
    assert table.metres.tolist() == [0, 10_000]
    assert table.match.tolist() == [True, False]


def test_the_langres_method_scores_like_fuzzy_string() -> None:
    left = _record("l", "Moon Cafe!")
    right = _record("r", "MOON CAFÉ", latitude=1.001)
    row = langres_scores(
        prepare([PlacePair(left=left, right=right, match=True)]), "token_sort_ratio", 50, [0.5, 2]
    )[:, 0]
    distance = {"name": "distance", "kind": "geo", "scale_metres": 50}
    distance |= {"latitude_field": "latitude", "longitude_field": "longitude"}
    for weight, score in zip((0.5, 2), row, strict=True):
        model = FuzzyString(
            exclude={"id", "address", "postal_code"},
            schema=PlaceRecord,
            extra_features=[FeatureSpec.model_validate({**distance, "weight": weight})],
        )
        # The method cleans names first, so give the model cleaned names.
        a, b = left.model_dump(), right.model_dump()
        assert score == model.compare({**a, "name": "moon cafe"}, {**b, "name": "moon café"}).score


def test_audit_counts_leakage_duplicates_and_inconsistent_clusters() -> None:
    dataset = GeoERDataset(
        source="osm_fsq",
        city="edi",
        train=(_pair("a", "x", True), _pair("b", "x", True), _pair("a", "x", True)),
        # a-x-b-y is one cluster, yet a and y are labelled as different places.
        valid=(_pair("b", "y", True), _pair("a", "y", False)),
        test=(_pair("a", "x", False), _pair("a", "z", False), _pair("c", "w", True)),
    )
    found = audit(dataset)
    assert found["pairs"] == {"train": [3, 3], "valid": [2, 1], "test": [3, 1]}
    assert found["records"] == 7
    assert found["duplicate_pairs"] == 2
    assert found["test_pairs_also_in_train_or_valid"] == 1
    assert found["pairs_with_conflicting_labels"] == 1
    assert found["test_pairs_with_a_seen_record"] == pytest.approx(2 / 3)
    assert found["test_pairs_with_both_records_seen"] == pytest.approx(1 / 3)
    assert found["test_matches_with_a_record_matched_before"] == 0
    assert found["test_non_matches_with_a_record_matched_before"] == 1
    assert found["clusters"] == 2
    assert found["clusters_of_three_or_more"] == 1
    assert found["largest_cluster"] == 4
    assert found["non_matches_inside_a_cluster"] == 2  # a-y, and a-x relabelled in test
    assert found["largest_test_group"] == pytest.approx(2 / 3)
    assert found["records_without_address"] == 7


def test_intervals_widen_when_pairs_share_records() -> None:
    match = np.tile([True, True, False], 100)
    predicted = np.repeat(np.arange(30) % 5 != 0, 10)  # errors come in blocks of ten
    single = [str(i) for i in range(300)]
    grouped = [str(i // 10) for i in range(300)]
    alone = score_with_intervals(predicted, match, [single])
    shared = score_with_intervals(predicted, match, [single, grouped])
    value, low, high = alone["recall"]
    assert low < value < high
    assert shared["recall"][0] == value
    assert shared["recall"][1] < low
    assert shared["recall"][2] > high


def test_no_predictions_score_zero() -> None:
    nothing = np.zeros(4, dtype=bool)
    scored = score_with_intervals(nothing, ~nothing, [list("abcd")])
    assert scored == {name: [0, 0, 0] for name in ("precision", "recall", "f1")}


def test_constants_cover_every_sub_dataset() -> None:
    names = {f"{source}/{city}" for source, city in product(SOURCES, CITIES)}
    assert PUBLISHED_F1.keys() == PUBLISHED_SIZES.keys() == names
    assert {name.rsplit("/", 1)[0] for name in FILES} == names
    assert len(FILES) == 24


def _line(name: str, metres: int, match: bool) -> str:
    sides = [
        f"COL name VAL {name} COL latitude VAL {latitude} COL longitude VAL 1.0 "
        f"COL address VAL {address} COL postalCode VAL   "
        for latitude, address in ((1.0, "Crater 7"), (1.0 + metres / 111_195, " "))
    ]
    return "\t".join([*sides, str(int(match))]) + "\r\n"


def test_the_whole_run_writes_results_and_a_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Near pairs match and far ones do not, so distance must beat the name alone."""
    content = "".join(
        _line(f"Place {i}", 10 if i % 2 else 900 + i, bool(i % 2)) for i in range(60)
    ).encode()
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(baselines, "FILES", dict.fromkeys(FILES, digest))
    monkeypatch.setattr(baselines, "RESAMPLES", 50)
    urls = []

    def serve(url: str, timeout: float) -> io.BytesIO:
        urls.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr("urllib.request.urlopen", serve)
    results_dir = tmp_path / "results"
    argv = ["--cache-dir", str(tmp_path / "cache"), "--results-dir", str(results_dir)]

    assert baselines.main([*argv, "--valid-only"]) == 0
    assert not results_dir.exists()
    assert len(urls) == 24
    assert all(f"Geo-ER/{baselines.SOURCE_COMMIT}/data/" in url for url in urls)

    assert baselines.main(argv) == 0
    assert len(urls) == 24  # the second run used the cache
    results = json.loads((results_dir / "results.json").read_text())
    f1 = {row["method"]: row["f1"][0] for row in results["datasets"]["osm_fsq/edi"]["methods"]}
    assert f1["name+distance"] == f1["langres"] == f1["logistic"] == f1["trees"] == 1
    assert f1["name"] < 0.8
    assert "Place 1" not in json.dumps(results)

    report = (results_dir / "report.md").read_text()
    assert "| osm_yelp/tor |" in report
    assert "(differs)" in report
    (results_dir / "report.md").unlink()
    assert baselines.main([*argv, "--report-only"]) == 0
    assert (results_dir / "report.md").read_text() == report


def test_a_changed_file_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: io.BytesIO(b"altered"))
    assert baselines.main(["--cache-dir", str(tmp_path), "--results-dir", str(tmp_path)]) == 1
    assert "checksum mismatch" in capsys.readouterr().err
    assert not (tmp_path / "results.json").exists()
