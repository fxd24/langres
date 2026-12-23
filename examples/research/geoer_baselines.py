"""Free baselines on GeoER, eight labelled sets of place pairs. No model is called.

The files are downloaded from one pinned commit, checked against the hashes in ``FILES``
and kept in the gitignored ``tmp/``. For each of the eight sub-datasets the script

1. audits the data: missing values, duplicates, label conflicts, records shared between
   train and test, and whether the matching pairs form consistent clusters;
2. chooses every setting of six methods on the train and valid pairs only;
3. scores the test pairs once, after all choices for all sub-datasets are made.

Methods:

* ``name``: one string similarity of the two names, matched at or above a cutoff.
* ``address``: the same for the addresses. A pair with a missing address scores -1.
* ``name+distance``: name similarity minus one point per so many metres of distance.
* ``langres``: the two features name and distance (``FeatureSpec(kind="geo")``) through
  the public ``StringComparator`` and ``WeightedAverageMatcher``, as ``FuzzyString`` uses
  them. Names are lowercased and stripped of punctuation first, as for the other methods.
  For these four, the similarity, the cutoff and the metres per point, or the weight and
  scale of the distance, are the combination with the best F1 on train and valid together.
* ``logistic``: logistic regression on ``FEATURES``, with scikit-learn's defaults.
* ``trees``: gradient-boosted trees on ``FEATURES``, with two hyperparameters chosen.
  These two are fitted on train; hyperparameters and cutoff have the best F1 on valid.

The 95% intervals are percentile bootstraps that resample records, not pairs, because
pairs that share a record are not independent. Each is computed twice, once keeping all
pairs of an OpenStreetMap record together and once all pairs of a Foursquare or Yelp
record, and the report shows the outer limits of the two. Whole connected groups would
be too coarse: in some test sets one group holds more than half of the pairs.

Usage::

    uv run --extra trained python examples/research/geoer_baselines.py
    uv run --extra trained python examples/research/geoer_baselines.py --valid-only
    uv run --extra trained python examples/research/geoer_baselines.py --report-only
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")  # before scikit-learn loads OpenMP

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from collections.abc import Callable, Iterable, Sequence  # noqa: E402
from itertools import product  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, NamedTuple  # noqa: E402

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import ArrayLike, NDArray  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402
from rapidfuzz.distance import JaroWinkler  # noqa: E402
from rapidfuzz.utils import default_process  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

from profile_accretion_replication import ReplicationError, fetch  # noqa: E402

from langres.core.comparators import StringComparator  # noqa: E402
from langres.core.comparators.string import Algorithm  # noqa: E402
from langres.core.feature import FeatureSpec  # noqa: E402
from langres.core.geo import haversine_metres  # noqa: E402
from langres.core.matchers import WeightedAverageMatcher  # noqa: E402
from langres.data.geoer import (  # noqa: E402
    CITIES,
    SOURCES,
    GeoERDataset,
    PlacePair,
    PlaceRecord,
    load_geoer,
)

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]

SOURCE_COMMIT = "83063f7095539acca6317c04251307461c93752a"
SOURCE_URL = "https://raw.githubusercontent.com/PasqualeTurin/Geo-ER"
DATA_DIR = "data/train_valid_test"

#: Path below ``DATA_DIR`` in the source repository -> SHA-256 at ``SOURCE_COMMIT``.
FILES = {
    "osm_fsq/edi/train.txt": "a5c66eea615c52aec7e2b690599b62bdd8da7f542a4c246f92640d8dd081e6cc",
    "osm_fsq/edi/valid.txt": "3a2602a2fe3adfab6ba74c997ed57563c66abee9eaa636f4f8a75f2558e60da3",
    "osm_fsq/edi/test.txt": "7977c2ce4d9849c5b24410f25f609000adbb45b082bd572a41cf7b1495407123",
    "osm_fsq/pit/train.txt": "6b13186c6212903a23dba853f48ffe156c68beac6e26e996901e5ed8d636a356",
    "osm_fsq/pit/valid.txt": "7be71d6d6114821af81bff4a3818249f3cb4d2e281738377a9e52b59c9097463",
    "osm_fsq/pit/test.txt": "db2d683bc92e495054ca8c0d5317e1c024e26b2dbdc6e7369a65f44e2c85dc3b",
    "osm_fsq/sin/train.txt": "0c304cf45246b6bfa9e5f21124fb342befd94d36be20619f7ce1ea7bc98689b5",
    "osm_fsq/sin/valid.txt": "976c0eea923a217cce1f7cee8a51d5a99bab49151a6708b172bb3b13510cbbbb",
    "osm_fsq/sin/test.txt": "0c7360c7759adbaa328ecba56ae57b1ffa65ac5c321644cb8e3cdf646979591c",
    "osm_fsq/tor/train.txt": "d991175f6377f54e3fb8b64bb2087abad6577cec575a95200da845abc38a80ee",
    "osm_fsq/tor/valid.txt": "b98e602e3cba523f4e6e8da8b91a446f24c4c8e812a4228720ffb74a3d811174",
    "osm_fsq/tor/test.txt": "9c25bb2d4a3c14566e2010238b77c61a17c2ce3cb484aae2f9bdd675e001f30b",
    "osm_yelp/edi/train.txt": "2649fe917f2f9a78c8f624e76a755c8cdfb9cbd31d35c08d87bf4b99bb7907e4",
    "osm_yelp/edi/valid.txt": "5798ab7841142e5771beb556c7d8e531960be281f07d18225a285274ce137311",
    "osm_yelp/edi/test.txt": "8b66dc795a186c088ec11267e55883ce8686243941b7ea64ff86c8d7247d14b6",
    "osm_yelp/pit/train.txt": "c44ad8008db0a27389ca34f1046963116612c40b4338ce32ba599e44ffcc794d",
    "osm_yelp/pit/valid.txt": "b77382b608839806bccdbfeccc27ee839809c5a38af8bc5dd67cb2f20c1fb99d",
    "osm_yelp/pit/test.txt": "92de9a2864c743a06f1776a265d465334a1480044258e51b7bc7a9835e58b906",
    "osm_yelp/sin/train.txt": "d4aa49cbc4c3cc09a9f5da3e6642cb6ce73958810808df07fb2eb93f79d4ee30",
    "osm_yelp/sin/valid.txt": "c669e0846c5e28c8d63615b9f0e2d8a3e9ae9d638c6c4f66aad2b69e08b96c8c",
    "osm_yelp/sin/test.txt": "ad4693e55008011c2bc39996e531ea47b39b47a9e1abc2c45f2852163f566f80",
    "osm_yelp/tor/train.txt": "3e94713e9d6a018bfbb4339a9424cd320bdc66a4c8efacc182d4c3601cec40c4",
    "osm_yelp/tor/valid.txt": "a72107f3aacdf64af84fdccbc57d3d70e37bb4008cbf58616fdeebaf31eb3cc5",
    "osm_yelp/tor/test.txt": "3ecbfdc7e2bd1426ef60448f9e2433c54f09d946f335ac8605959ce771c9db7c",
}

#: F1 in percent, arXiv 2508.06584, Table 2 ("averages of 3 tests"), read in the PDF.
PUBLISHED_F1 = {
    "osm_fsq/edi": {"GeoER": 94.90, "Omni": 95.46},
    "osm_fsq/pit": {"GeoER": 92.65, "Omni": 93.19},
    "osm_fsq/sin": {"GeoER": 88.90, "Omni": 89.40},
    "osm_fsq/tor": {"GeoER": 93.35, "Omni": 94.92},
    "osm_yelp/edi": {"GeoER": 96.64, "Omni": 97.58},
    "osm_yelp/pit": {"GeoER": 97.11, "Omni": 96.68},
    "osm_yelp/sin": {"GeoER": 92.45, "Omni": 92.36},
    "osm_yelp/tor": {"GeoER": 95.87, "Omni": 96.77},
}
#: (pairs, matching pairs) of all splits together, same paper, Table 1.
PUBLISHED_SIZES = {
    "osm_fsq/edi": (17_386, 3_350),
    "osm_fsq/pit": (5_001, 1_459),
    "osm_fsq/sin": (19_243, 2_116),
    "osm_fsq/tor": (17_858, 3_826),
    "osm_yelp/edi": (18_733, 2_310),
    "osm_yelp/pit": (5_116, 1_622),
    "osm_yelp/sin": (21_588, 2_914),
    "osm_yelp/tor": (27_969, 5_426),
}

SIMILARITIES: dict[str, Callable[[str, str], float]] = {
    "ratio": fuzz.ratio,
    "token_sort": fuzz.token_sort_ratio,
    "token_set": fuzz.token_set_ratio,
    "weighted": fuzz.WRatio,
    "jaro_winkler": lambda a, b: 100 * JaroWinkler.similarity(a, b),
}
METRES_PER_POINT = (2.5, 5.0, 10.0, 20.0, 40.0, 80.0)
#: Settings of the ``langres`` method. The weight is that of the distance; the name has 1.
ALGORITHMS: tuple[Algorithm, ...] = ("ratio", "token_sort_ratio", "token_set_ratio")
DISTANCE_WEIGHTS = (0.25, 0.5, 1.0, 2.0, 4.0)
SCALES = (25.0, 50.0, 100.0, 200.0, 400.0, 800.0)
FEATURES = (
    *(f"name_{name}" for name in SIMILARITIES),
    "log_distance",
    "address_token_sort",
    "address_token_set",
    "postcode_equal",
    "left_address_missing",
    "right_address_missing",
    "postcode_missing",
)
METHODS = ("name", "address", "name+distance", "langres", "logistic", "trees")
RESAMPLES = 2_000


# --- Audit ------------------------------------------------------------------------


def audit(dataset: GeoERDataset) -> dict[str, Any]:
    """Count what a user of the data should know. Holds no record text."""
    fitted = (*dataset.train, *dataset.valid)
    pairs = (*fitted, *dataset.test)
    labels = defaultdict(set)
    for pair in pairs:
        labels[_key(pair)].add(pair.match)
    fitted_keys = {_key(pair) for pair in fitted}
    fitted_ids = {record_id for pair in fitted for record_id in _key(pair)}
    matched_ids = {record_id for pair in fitted if pair.match for record_id in _key(pair)}

    clusters = list(nx.connected_components(nx.Graph(_key(p) for p in pairs if p.match)))
    cluster_of = {record: number for number, cluster in enumerate(clusters) for record in cluster}
    test_groups = nx.connected_components(nx.Graph(map(_key, dataset.test)))
    group_of = {record: number for number, group in enumerate(test_groups) for record in group}
    group_sizes = Counter(group_of[pair.left.id] for pair in dataset.test)
    records = {r.id: r for pair in pairs for r in (pair.left, pair.right)}

    def share(chosen: Iterable[bool]) -> float:
        return float(np.mean(list(chosen)))

    return {
        "pairs": {
            split: [len(rows), sum(pair.match for pair in rows)]
            for split, rows in (
                ("train", dataset.train),
                ("valid", dataset.valid),
                ("test", dataset.test),
            )
        },
        "records": len(records),
        "records_without_coordinates": sum(
            r.latitude is None or r.longitude is None for r in records.values()
        ),
        "records_without_address": sum(r.address is None for r in records.values()),
        "records_without_postal_code": sum(r.postal_code is None for r in records.values()),
        "pairs_with_both_addresses": share(
            pair.left.address is not None and pair.right.address is not None for pair in pairs
        ),
        "largest_distance_metres": float(np.nanmax(distances(pairs))),
        "duplicate_pairs": len(pairs) - len(labels),
        "test_pairs_also_in_train_or_valid": sum(_key(p) in fitted_keys for p in dataset.test),
        "pairs_with_conflicting_labels": sum(len(found) > 1 for found in labels.values()),
        "test_pairs_with_a_seen_record": share(
            bool(fitted_ids.intersection(_key(pair))) for pair in dataset.test
        ),
        "test_pairs_with_both_records_seen": share(
            fitted_ids.issuperset(_key(pair)) for pair in dataset.test
        ),
        "test_matches_with_a_record_matched_before": share(
            bool(matched_ids.intersection(_key(pair))) for pair in dataset.test if pair.match
        ),
        "test_non_matches_with_a_record_matched_before": share(
            bool(matched_ids.intersection(_key(pair))) for pair in dataset.test if not pair.match
        ),
        "clusters": len(clusters),
        "clusters_of_three_or_more": sum(len(cluster) > 2 for cluster in clusters),
        "largest_cluster": max(map(len, clusters)),
        "non_matches_inside_a_cluster": sum(
            not pair.match
            and pair.left.id in cluster_of
            and cluster_of[pair.left.id] == cluster_of.get(pair.right.id)
            for pair in pairs
        ),
        "largest_test_group": max(group_sizes.values()) / len(dataset.test),
    }


def _key(pair: PlacePair) -> tuple[str, str]:
    return pair.left.id, pair.right.id


# --- Features ---------------------------------------------------------------------


class Pairs(NamedTuple):
    """The pairs of one or more splits as arrays, one row per pair."""

    names: dict[str, Floats]
    addresses: dict[str, Floats]
    metres: Floats
    features: Floats
    match: Bools
    #: The two records of each pair with cleaned names, for the ``langres`` method.
    places: list[tuple[PlaceRecord, PlaceRecord]]


def distances(pairs: Sequence[PlacePair]) -> Floats:
    """Metres between the two places of each pair, NaN where a coordinate is missing."""
    columns = [
        [getattr(getattr(pair, side), field) for pair in pairs]
        for side, field in product(("left", "right"), ("latitude", "longitude"))
    ]
    return haversine_metres(*(np.array(column, dtype=np.float64) for column in columns))


def similarities(pairs: Sequence[PlacePair], field: str) -> dict[str, Floats]:
    """Every similarity of one text field from 0 to 100, or -1 where a side is missing."""
    texts = [
        [default_process(getattr(side, field) or "") for side in (pair.left, pair.right)]
        for pair in pairs
    ]
    return {
        name: np.array([score(a, b) if a and b else -1.0 for a, b in texts], dtype=np.float64)
        for name, score in SIMILARITIES.items()
    }


def prepare(pairs: Sequence[PlacePair]) -> Pairs:
    """Compute all columns the methods use."""
    names, addresses = similarities(pairs, "name"), similarities(pairs, "address")
    # A pair without coordinates counts as far apart. The data has none, see the audit.
    metres = np.nan_to_num(distances(pairs), nan=10_000.0)
    codes = [
        [(side.postal_code or "").replace(" ", "").lower() for side in (pair.left, pair.right)]
        for pair in pairs
    ]
    columns: list[ArrayLike] = [
        *names.values(),
        np.log1p(metres),
        addresses["token_sort"],
        addresses["token_set"],
        [bool(a) and a == b for a, b in codes],
        [pair.left.address is None for pair in pairs],
        [pair.right.address is None for pair in pairs],
        [not (a and b) for a, b in codes],
    ]
    return Pairs(
        names=names,
        addresses=addresses,
        metres=metres,
        features=np.column_stack(columns).astype(np.float64),
        match=np.array([pair.match for pair in pairs], dtype=bool),
        places=[(_clean(pair.left), _clean(pair.right)) for pair in pairs],
    )


def _clean(place: PlaceRecord) -> PlaceRecord:
    return place.model_copy(update={"name": default_process(place.name)})


# --- Methods ----------------------------------------------------------------------


class Method(NamedTuple):
    """A method with every choice made; a pair matches at or above ``cutoff``."""

    settings: dict[str, Any]
    cutoff: float
    chosen_f1: float
    score: Callable[[Pairs], Floats]


def best_cutoff(scores: Floats, match: Bools) -> tuple[float, float]:
    """Return the cutoff with the highest F1 and that F1; ties go to the highest cutoff."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    found = np.cumsum(match[order])
    last_of_value = np.append(ranked[1:] != ranked[:-1], True)
    f1 = np.where(last_of_value, 2 * found / (np.arange(1, len(ranked) + 1) + match.sum()), -1.0)
    best = int(np.argmax(f1))
    return float(ranked[best]), float(f1[best])


def _choose(
    options: Iterable[tuple[dict[str, Any], Callable[[Pairs], Floats]]], on: Pairs
) -> Method:
    methods = [
        Method(settings, *best_cutoff(score(on), on.match), score) for settings, score in options
    ]
    return max(methods, key=lambda method: method.chosen_f1)


def langres_scores(
    pairs: Pairs, algorithm: Algorithm, scale: float, weights: Sequence[float]
) -> Floats:
    """Score name and distance with langres itself, one row per weight of the distance."""

    def features(weight: float) -> list[FeatureSpec]:
        distance = FeatureSpec(
            name="distance",
            kind="geo",
            weight=weight,
            latitude_field="latitude",
            longitude_field="longitude",
            scale_metres=scale,
        )
        return [FeatureSpec(name="name"), distance]

    # Similarities do not depend on the weights, so compare once for all of them.
    comparator: StringComparator[Any] = StringComparator(features(1.0), algorithm)
    vectors = [comparator.compare(left, right) for left, right in pairs.places]
    matchers = [WeightedAverageMatcher[Any](features(weight)) for weight in weights]
    return np.array([[matcher.score(vector) for vector in vectors] for matcher in matchers])


def choose_langres(fitted: Pairs) -> Method:
    """Choose algorithm, scale and weight of the distance on train and valid together."""

    def rule(algorithm: Algorithm, scale: float, weight: float) -> Callable[[Pairs], Floats]:
        return lambda pairs: langres_scores(pairs, algorithm, scale, [weight])[0]

    methods = []
    for algorithm, scale in product(ALGORITHMS, SCALES):
        rows = langres_scores(fitted, algorithm, scale, DISTANCE_WEIGHTS)
        for weight, scores in zip(DISTANCE_WEIGHTS, rows, strict=True):
            settings = {"algorithm": algorithm, "scale_metres": scale, "distance_weight": weight}
            score = rule(algorithm, scale, weight)
            methods.append(Method(settings, *best_cutoff(scores, fitted.match), score))
    return max(methods, key=lambda method: method.chosen_f1)


def choose_rules(fitted: Pairs) -> dict[str, Method]:
    """Choose the four rules on train and valid pairs together."""

    def by_field(field: str, name: str) -> Callable[[Pairs], Floats]:
        return lambda pairs: getattr(pairs, field)[name]

    def near(name: str, metres: float) -> Callable[[Pairs], Floats]:
        return lambda pairs: pairs.names[name] - pairs.metres / metres

    return {
        "name": _choose((({"similarity": n}, by_field("names", n)) for n in SIMILARITIES), fitted),
        "address": _choose(
            (({"similarity": n}, by_field("addresses", n)) for n in SIMILARITIES), fitted
        ),
        "name+distance": _choose(
            (
                ({"similarity": n, "metres_per_point": m}, near(n, m))
                for n, m in product(SIMILARITIES, METRES_PER_POINT)
            ),
            fitted,
        ),
        "langres": choose_langres(fitted),
    }


def choose_learned(train: Pairs, valid: Pairs) -> dict[str, Method]:
    """Fit the two learned methods on train and choose their settings on valid."""

    def fit(model: Any) -> Callable[[Pairs], Floats]:
        model.fit(train.features, train.match)
        return lambda pairs: np.asarray(model.predict_proba(pairs.features)[:, 1])

    return {
        "logistic": _choose(
            [({}, fit(make_pipeline(StandardScaler(), LogisticRegression())))], valid
        ),
        "trees": _choose(
            (
                (
                    {"max_leaf_nodes": leaves, "learning_rate": rate},
                    fit(
                        HistGradientBoostingClassifier(
                            max_leaf_nodes=leaves,
                            learning_rate=rate,
                            max_iter=200,
                            early_stopping=False,
                            random_state=0,
                        )
                    ),
                )
                for leaves, rate in product((7, 15, 31), (0.03, 0.1))
            ),
            valid,
        ),
    }


# --- Scoring ----------------------------------------------------------------------


def precision_recall_f1(counts: Floats) -> Floats:
    """Turn (true positives, predicted, matching) into precision, recall and F1.

    ``counts`` may have leading dimensions. A ratio without a denominator is 0.
    """
    hits, predicted, matching = np.moveaxis(counts, -1, 0)
    return np.stack(
        [
            hits / np.maximum(predicted, 1),
            hits / np.maximum(matching, 1),
            2 * hits / np.maximum(predicted + matching, 1),
        ],
        axis=-1,
    )


def score_with_intervals(
    predicted: Bools, match: Bools, groupings: Sequence[Sequence[str]], seed: int = 0
) -> dict[str, list[float]]:
    """Score one method on the test pairs, with intervals from resampled records.

    Args:
        predicted: The decision per pair.
        match: The label per pair.
        groupings: One list of record ids per side, aligned with the pairs.
        seed: Seed of the resampling.

    Returns:
        ``precision``, ``recall`` and ``f1`` as value, lower and upper limit. The limits
        are the outermost of the groupings.
    """
    per_pair = np.column_stack([predicted & match, predicted, match]).astype(np.float64)
    value = precision_recall_f1(per_pair.sum(axis=0))
    rng = np.random.default_rng(seed)
    limits = []
    for ids in groupings:
        _, group = np.unique(np.array(ids), return_inverse=True)
        size = int(group.max()) + 1
        per_group = np.zeros((size, 3))
        np.add.at(per_group, group, per_pair)
        draws = rng.multinomial(size, np.full(size, 1 / size), size=RESAMPLES)
        limits.append(np.quantile(precision_recall_f1(draws @ per_group), (0.025, 0.975), axis=0))
    low = np.min([limit[0] for limit in limits], axis=0)
    high = np.max([limit[1] for limit in limits], axis=0)
    return {
        name: [round(float(part[i]), 6) for part in (value, low, high)]
        for i, name in enumerate(("precision", "recall", "f1"))
    }


# --- Run and report ---------------------------------------------------------------


def download(cache_dir: Path) -> Path:
    """Fetch the 24 files, or check the cached ones, and return their folder."""
    files = {f"{DATA_DIR}/{name}": digest for name, digest in FILES.items()}
    for name in files:
        fetch(cache_dir, name, url=SOURCE_URL, commit=SOURCE_COMMIT, files=files)
    return cache_dir / SOURCE_COMMIT / DATA_DIR


def choose(dataset: GeoERDataset) -> dict[str, Method]:
    """Make every choice for one sub-dataset. The test pairs are not looked at."""
    return {
        **choose_rules(prepare((*dataset.train, *dataset.valid))),
        **choose_learned(prepare(dataset.train), prepare(dataset.valid)),
    }


def score_test(dataset: GeoERDataset, methods: dict[str, Method]) -> list[dict[str, Any]]:
    """Score the chosen methods on the test pairs."""
    test = prepare(dataset.test)
    ids = list(zip(*map(_key, dataset.test), strict=True))
    return [
        {
            "method": name,
            "settings": method.settings,
            "cutoff": round(method.cutoff, 6),
            "chosen_f1": round(method.chosen_f1, 6),
            **score_with_intervals(method.score(test) >= method.cutoff, test.match, ids),
        }
        for name, method in methods.items()
    ]


def shared_osm_records(datasets: dict[str, GeoERDataset]) -> dict[str, int]:
    """Per city, how many OpenStreetMap records occur in both of its sub-datasets."""
    osm = {
        name: {pair.left.id for pair in (*d.train, *d.valid, *d.test)}
        for name, d in datasets.items()
    }
    return {city: len(osm[f"osm_fsq/{city}"] & osm[f"osm_yelp/{city}"]) for city in CITIES}


def percent(value: float) -> str:
    return f"{100 * value:.1f}"


def render_report(results: dict[str, Any]) -> str:
    """Render the Markdown report from the results file alone."""
    names = list(results["datasets"])
    by_method = {
        name: {row["method"]: row for row in results["datasets"][name]["methods"]} for name in names
    }
    lines = [
        "# GeoER: free baselines and data audit",
        "",
        "Generated by `examples/research/geoer_baselines.py` from `results.json`. Do not edit by",
        "hand.",
        "",
        f"Source: `PasqualeTurin/Geo-ER` at `{results['source_commit'][:7]}`, no licence, so no data",
        "is stored here. No model was called.",
        "",
        "## Test F1 (%)",
        "",
        "| Data | " + " | ".join(METHODS) + " | GeoER, published | Omni, published |",
        "|---|" + "---:|" * (len(METHODS) + 2),
    ]
    for name in names:
        ours = [
            f"{percent(value)} [{percent(low)}, {percent(high)}]"
            for value, low, high in (by_method[name][method]["f1"] for method in METHODS)
        ]
        published = [f"{value:.2f}" for value in results["published_f1"][name].values()]
        lines.append(f"| {name} | " + " | ".join([*ours, *published]) + " |")
    means = [percent(np.mean([by_method[n][m]["f1"][0] for n in names])) for m in METHODS]
    means += [
        f"{np.mean([results['published_f1'][n][m] for n in names]):.2f}" for m in ("GeoER", "Omni")
    ]
    lines += [
        "| **mean** | " + " | ".join(means) + " |",
        "",
        "In brackets: 95% bootstrap intervals that resample records, computed once per side of the",
        "pair; the outer limits are shown. They cover the choice of test pairs, not of training",
        "pairs. Every setting was chosen on train and valid, and test was scored once, after that.",
        "An earlier rough script had already scored name, address and name with distance on test.",
        "None of its settings were used, but the idea of combining name and distance was not new.",
        "",
        "Published values: arXiv 2508.06584, Table 2, averages of three runs. The paper does not",
        "say that it used the split files as published, so its test pairs may differ from ours.",
        "Totals of all splits, compared with its Table 1:",
        "",
        "| Data | Pairs, here | Pairs, paper | Matches, here | Matches, paper |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        splits = results["datasets"][name]["audit"]["pairs"].values()
        here = [sum(split[i] for split in splits) for i in (0, 1)]
        paper = results["published_sizes"][name]
        cells = [
            f"{here[i]:,} | {paper[i]:,}" + ("" if here[i] == paper[i] else " (differs)")
            for i in (0, 1)
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Precision, recall and chosen settings",
        "",
        "`Chosen F1` is on the pairs used to choose: train and valid for the first four methods,",
        "valid for the two learned ones. An address cutoff of -1 calls every pair a match: no real",
        "cutoff had a better F1.",
        "",
        "| Data | Method | Precision | Recall | Chosen F1 | Settings | Cutoff |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for name, method in product(names, METHODS):
        row = by_method[name][method]
        cells = [
            f"{percent(row[key][0])} [{percent(row[key][1])}, {percent(row[key][2])}]"
            for key in ("precision", "recall")
        ]
        settings = ", ".join(f"{key} {value}" for key, value in row["settings"].items())
        settings = settings or "defaults"
        lines.append(
            f"| {name} | {method} | " + " | ".join(cells) + f" | {percent(row['chosen_f1'])} "
            f"| {settings} | {row['cutoff']:.3g} |"
        )
    lines += [
        "",
        "## Data audit",
        "",
        "The data has no record ids. A record is identified by its side and its text.",
        "",
        "| | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    for label, cell in AUDIT_ROWS:
        cells = [cell(results["datasets"][name]["audit"]) for name in names]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    audits = [results["datasets"][name]["audit"] for name in names]
    leaking = sum(
        a["test_non_matches_with_a_record_matched_before"]
        > a["test_matches_with_a_record_matched_before"]
        for a in audits
    )
    shared = ", ".join(f"{city} {count:,}" for city, count in results["shared_osm_records"].items())
    lines += [
        "",
        "- **The split is by pair, so records leak.** Most test pairs contain a record that also",
        f"  occurs in train or valid. In {leaking} of the {len(names)} sub-datasets, a record that",
        "  already has a match there is more common in test non-matches than in test matches, which",
        "  a model that remembers records could use.",
        "  The baselines here see only similarities, not the records.",
        "- **Matches do not form consistent clusters.** Joining them puts pairs that are labelled",
        "  as non-matches inside one cluster, so use the pair labels and do not derive entities.",
        "- **The two sub-datasets of a city are not independent.** OpenStreetMap records in both:",
        f"  {shared}.",
        "  Do not train on one and test on the other without removing them.",
    ]
    return "\n".join(lines) + "\n"


def _count(key: str) -> Callable[[dict[str, Any]], str]:
    return lambda audited: f"{audited[key]:,}"


def _share(key: str) -> Callable[[dict[str, Any]], str]:
    return lambda audited: f"{100 * audited[key]:.0f}%"


def _of_records(key: str) -> Callable[[dict[str, Any]], str]:
    return lambda audited: f"{100 * audited[key] / audited['records']:.0f}%"


def _split(split: str) -> Callable[[dict[str, Any]], str]:
    return lambda audited: " / ".join(f"{n:,}" for n in audited["pairs"][split])


AUDIT_ROWS: tuple[tuple[str, Callable[[dict[str, Any]], str]], ...] = (
    ("train pairs / matches", _split("train")),
    ("valid pairs / matches", _split("valid")),
    ("test pairs / matches", _split("test")),
    ("distinct records", _count("records")),
    ("records without coordinates", _count("records_without_coordinates")),
    ("records without address", _of_records("records_without_address")),
    ("records without postal code", _of_records("records_without_postal_code")),
    ("pairs with both addresses", _share("pairs_with_both_addresses")),
    ("largest distance in a pair (m)", lambda a: f"{a['largest_distance_metres']:,.0f}"),
    ("repeated pairs", _count("duplicate_pairs")),
    ("pairs with conflicting labels", _count("pairs_with_conflicting_labels")),
    ("test pairs also in train or valid", _count("test_pairs_also_in_train_or_valid")),
    ("test pairs with a record seen before", _share("test_pairs_with_a_seen_record")),
    ("test pairs with both records seen before", _share("test_pairs_with_both_records_seen")),
    (
        "test matches with a record matched before",
        _share("test_matches_with_a_record_matched_before"),
    ),
    (
        "test non-matches with a record matched before",
        _share("test_non_matches_with_a_record_matched_before"),
    ),
    ("clusters from joining matches", _count("clusters")),
    ("of which three or more records", _count("clusters_of_three_or_more")),
    ("largest cluster", _count("largest_cluster")),
    ("labelled non-matches inside a cluster", _count("non_matches_inside_a_cluster")),
    ("test pairs in the largest connected group", _share("largest_test_group")),
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score free baselines on GeoER at $0.")
    parser.add_argument("--cache-dir", type=Path, default=Path("tmp/geoer"))
    parser.add_argument("--results-dir", type=Path, default=Path("examples/research/results/geoer"))
    parser.add_argument(
        "--valid-only", action="store_true", help="print the choices and stop before test"
    )
    parser.add_argument(
        "--report-only", action="store_true", help="rebuild the report from results.json"
    )
    args = parser.parse_args(argv)
    results_path = args.results_dir / "results.json"
    if args.report_only:
        results = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        try:
            data_dir = download(args.cache_dir)
        except ReplicationError as error:
            print(f"FAILED: {error}", file=sys.stderr)
            return 1
        datasets = {f"{s}/{c}": load_geoer(data_dir, s, c) for s, c in product(SOURCES, CITIES)}
        chosen = {}
        for name, dataset in datasets.items():
            chosen[name] = choose(dataset)
            for method, made in chosen[name].items():
                print(f"{name} {method}: F1 {made.chosen_f1:.3f} with {made.settings}")
        if args.valid_only:
            return 0
        results = {
            "source_commit": SOURCE_COMMIT,
            "published_f1": PUBLISHED_F1,
            "published_sizes": PUBLISHED_SIZES,
            "shared_osm_records": shared_osm_records(datasets),
            "datasets": {
                name: {"audit": audit(dataset), "methods": score_test(dataset, chosen[name])}
                for name, dataset in datasets.items()
            },
        }
        args.results_dir.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    report = render_report(results)
    (args.results_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
