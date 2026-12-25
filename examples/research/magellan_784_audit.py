"""Download and audit the 24 "784" datasets of the Magellan Data Repository. No model is called.

The files are downloaded once from the University of Wisconsin-Madison and, for the two
datasets with a published split, from one pinned commit of Jantory/cross-dataset-em-study.
They are checked against the hashes in ``FILES`` and kept in the gitignored ``tmp/``, where
``langres.data.magellan_784.load_magellan_784`` reads them.

For each dataset the script then counts

* repeated pairs, contradicting labels and labels that look doubtful (see ``DOUBTS``);
* how well free rules do: one string similarity of the titles or of all shared fields, and
  an equal ISBN or phone number. The cutoff for a pair is the one with the best F1 on all
  other pairs of the dataset (leave one out). With a published split, the cutoff is chosen
  on train and valid and the test pairs are scored as well;
* records and labelled pairs that also occur in another of these datasets or in one that
  langres ships.

The report holds counts only, no record text.

Usage::

    uv run python examples/research/magellan_784_audit.py
    uv run python examples/research/magellan_784_audit.py --download-only
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

sys.path.insert(0, str(Path(__file__).parent))

from profile_accretion_replication import ReplicationError, fetch  # noqa: E402

from langres.data.magellan_784 import (  # noqa: E402
    DATASETS,
    PUBLISHED_SPLITS,
    Name,
    Record,
    RecordPair,
    load_magellan_784,
)
from langres.data.registry import get_benchmark  # noqa: E402

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]

STUDY_COMMIT = "496726161e8e297f8565cff2f37d0bd74377b0fb"
#: Folder in the cache -> URL of its parent. Paths below it are the same as at the source.
SOURCES = {
    "784_data": "https://pages.cs.wisc.edu/~anhai/data",
    "raw": f"https://raw.githubusercontent.com/Jantory/cross-dataset-em-study/{STUDY_COMMIT}/data",
}
#: Path in the cache -> SHA-256 on 2026-12-25.
FILES: dict[str, str] = {
    "784_data/anime/csv_files/labeled_data.csv": (
        "f50aeedec1f6fd32affb346fd733ce0b5989a29c5b8bde832ae41eceb99e3d7f"
    ),
    "784_data/baby_products/csv_files/labeled_data.csv": (
        "5d9a8006fd4a36d0be587df9ebf1618aba4d0b4d1e175a871bdf3275983a170a"
    ),
    "784_data/beer/csv_files/labeled_data.csv": (
        "a1f4479e2cac440f1b4a80d78992cdab5786bc5893ee0df014297fa1849e21f9"
    ),
    "784_data/bikes/csv_files/labeled_data.csv": (
        "00c4a454c5fae52046afd38bae89f16d9ad32cfc844c0e2be9191211c08b0805"
    ),
    "784_data/books1/csv_files/labeled_data.csv": (
        "bce59d912c4ba98acec8d6ef8f517ee86e04a6a3226d99fad982bd9a81c374b1"
    ),
    "784_data/books2/csv_files/labeled_data.csv": (
        "5b5c7d7409e873970bd1397e9ce2409739ae71471cc3d936166e09ad60a88d44"
    ),
    "784_data/books3/csv_files/labeled_data.csv": (
        "a21cc98b5df7a31339198eddf41c52e33c5eb136d9e9cf1a5cde9c6b9a25235f"
    ),
    "784_data/books4/csv_files/labeled_data.csv": (
        "edf7de7e6481b1fd568b83ae0ba8c8b11dd039b0ae84442fbaab3b2b87a02936"
    ),
    "784_data/books5/csv_files/labeled_data.csv": (
        "a3f732c28b16920acde58982d24354468b91312b6c0b532ed201c6648784f7b0"
    ),
    "784_data/citations/csv_files/labeled_data.csv": (
        "2c0e2015fa342c3000c025e5800377b92ce21eddaaa22728dff53eaac8afb9a1"
    ),
    "784_data/cosmetics/csv_files/labeled_data.csv": (
        "564e4782f084990d03fbd5e40cdcea8acd19659612e3ae5336b0c2db2aa71614"
    ),
    "784_data/ebooks1/csv_files/labeled_data.csv": (
        "25581edc0722755d038837f5feb2bbe734f8d56683198431475ac85a4aaef3a2"
    ),
    "784_data/ebooks2/csv_files/labeled_data.csv": (
        "0864ff5eaf7289f5c2a70c77476365084070e2cef34b4a934579488ac1cdd5e2"
    ),
    "784_data/electronics/csv_files/amazon.csv": (
        "bcb5328a381a2d706e0ce000ba1b87d220b81f755a1ac3fd7732af4bea88e14f"
    ),
    "784_data/electronics/csv_files/best_buy.csv": (
        "b7b785d0482a2d23523bc53a6d6ba219a1200321b7d997ecf6d09b1d29597d50"
    ),
    "784_data/electronics/csv_files/labeled_data.csv": (
        "4f5c81e55190690f95a7cc4b675c5450d97c94be704c2485f5507604ec717549"
    ),
    "784_data/movies1/csv_files/labeled_data.csv": (
        "a5990939dd9ced8658c303c7ea5c1ecc9a880f497503bf5df8505f94cf75bab4"
    ),
    "784_data/movies2/csv_files/labeled_data.csv": (
        "aa69f3e7061232c2631d4f7f53c1251a0b21380284d2c7fa2ec961565758710f"
    ),
    "784_data/movies3/csv_files/labeled_data.csv": (
        "a295dfa93f0f27584ee239b35181e9bf71eaec96f7b9d66229b22fb7d05bc753"
    ),
    "784_data/movies4/csv_files/labeled_data.csv": (
        "74f32d512a2ca77a33f4259002d81daa28d075d0b1b5e88cb728dea0e3ea1523"
    ),
    "784_data/movies5/csv_files/labeled_data.csv": (
        "089765455353c9aa4a34e02d7bb02256608d3f48c4380711a5e261bed71134ad"
    ),
    "784_data/music/csv_files/labeled_data.csv": (
        "8b56e7fa81a9714209670efd8a4ec6362daa9025d741d4685f3e94898ff7dfc2"
    ),
    "784_data/restaurants1/csv_files/labeled_data.csv": (
        "632f1fd418e1c5d53d9e86bc434d9e67c6c5e5197627ba336e8dfe8956f472ec"
    ),
    "784_data/restaurants2/csv_files/labeled_data.csv": (
        "f4127ea5e2396712f9fc345d44aab9a478b4d558d59592b64d8151f93b770d7d"
    ),
    "784_data/restaurants3/csv_files/labeled_data.csv": (
        "855d8b77dd29a3d1e7d7e8a68ec7086feaea975e880082f44f96f23057807aa2"
    ),
    "784_data/restaurants4/csv_files/labeled_data.csv": (
        "e6b710e13f597d895bea3ae5d917e31045a6691e43842a6232fa85b070190e03"
    ),
    "raw/rotten_imdb/tableA.csv": (
        "7533190357b8e91639a8819089facb4e28a30cb60398e5213560a2b76772bd9c"
    ),
    "raw/rotten_imdb/tableB.csv": (
        "abe7e41706075a55ff532c7ba25c3c43c1a13bc19731a5c4ecf6e8200840575c"
    ),
    "raw/rotten_imdb/test.csv": (
        "3d8a8684dae949547331e7f342ac03bdae8d65094532696bcd2716dac4b1181c"
    ),
    "raw/rotten_imdb/train.csv": (
        "ecd3a1e193330af1ef5fcae8a5c16ce72f143bd35bf30467b6cc506e6e1b11eb"
    ),
    "raw/rotten_imdb/valid.csv": (
        "3bbc5a0de5d9abc6ad89c9faa5a17e1b42c530877cd1c4798515adc86721f46e"
    ),
    "raw/zomato_yelp/tableA.csv": (
        "0cc18d3367ff33a1555905e14b56d1f5c66a38ae998ca79418c84f5d99a14fa9"
    ),
    "raw/zomato_yelp/tableB.csv": (
        "2f7289bba687133e34c140310925fa2da471d1fce3ffcbf0402f555400407be4"
    ),
    "raw/zomato_yelp/test.csv": (
        "2756c0a4b3e79a529f7dea144ef3d3f913b32392f5358f9044b11a2a5866f4b7"
    ),
    "raw/zomato_yelp/train.csv": (
        "105e67db031d2a5449eb5ec7c28afe8d2b0152efae2e09975e10f04a4e8b32ea"
    ),
    "raw/zomato_yelp/valid.csv": (
        "6db56d26ced2b713fde10414e39e56e695bb2917b1fcbf47f8efbdf82a4c9c21"
    ),
}


class Fields(NamedTuple):
    """The fields the audit uses: the title, the year, and an identifier if there is one."""

    title: str
    year: str | None = None
    #: An ISBN or a phone number.
    number: str | None = None


FIELDS: dict[Name, Fields] = {
    "anime": Fields("Title", "Year"),
    "baby_products": Fields("title"),
    "beer": Fields("BeerName"),
    "bikes": Fields("bike_name"),
    "books1": Fields("title", "pubyear"),
    "books2": Fields("Title", number="ISBN13"),
    "books3": Fields("Title", number="ISBN13"),
    "books4": Fields("Title", number="ISBN_13"),
    "books5": Fields("Title", number="ISBN"),
    "citations": Fields("title", "year"),
    "cosmetics": Fields("Description"),
    "ebooks1": Fields("title"),
    "ebooks2": Fields("title"),
    "electronics": Fields("Name"),
    "movies1": Fields("name", "release date"),
    "movies2": Fields("title", "year"),
    "movies3": Fields("Title", "Year"),
    "movies4": Fields("title", "year"),
    "movies5": Fields("movie_name", "year"),
    "music": Fields("Song_Name"),
    "restaurants1": Fields("NAME", number="PHONENUMBER"),
    "restaurants2": Fields("name", number="phone"),
    "restaurants3": Fields("name"),
    "restaurants4": Fields("name", number="phone"),
}
#: The same for the datasets langres ships.
SHIPPED: dict[str, Fields] = {
    "fodors_zagat": Fields("name", number="phone"),
    "abt_buy": Fields("name"),
    "amazon_google": Fields("title"),
    "walmart_amazon": Fields("title"),
    "wdc_computers": Fields("title"),
    "dblp_acm": Fields("title", "year"),
    "dblp_scholar": Fields("title", "year"),
}
#: Only datasets on the same topic are compared with each other.
TOPICS: tuple[tuple[str, ...], ...] = (
    ("restaurants1", "restaurants2", "restaurants3", "restaurants4", "fodors_zagat"),
    ("movies1", "movies2", "movies3", "movies4", "movies5"),
    ("books1", "books2", "books3", "books4", "books5", "ebooks1", "ebooks2"),
    ("citations", "dblp_acm", "dblp_scholar"),
    (
        "electronics",
        "baby_products",
        "cosmetics",
        "abt_buy",
        "amazon_google",
        "walmart_amazon",
        "wdc_computers",
    ),
)
#: Fields that may decide whether two records with the same title are the same thing.
DECIDERS: dict[Name, str] = {
    "books2": "ISBN13",
    "books3": "ISBN13",
    "books4": "ISBN_13",
    "books5": "ISBN",
    "citations": "ENTRYTYPE",
    "cosmetics": "Color",
}
#: From this title similarity on, two titles count as the same there.
SAME_TITLE = 90.0
#: Below this title similarity (0 to 100) a match is listed as doubtful.
LOW_SIMILARITY = 50.0

DOUBTS = {
    "same_text_non_match": "non-match, all shared fields equal",
    "same_title_year_non_match": "non-match, same title and year",
    "same_number_non_match": "non-match, same ISBN or phone",
    "other_number_match": "match, different ISBN or phone",
    "unlike_titles_match": f"match, title similarity below {LOW_SIMILARITY:.0f}",
    "non_match_inside_cluster": "non-match, but linked by other matches",
}


# --- Reading values ---------------------------------------------------------------


def clean(value: str | None) -> str:
    """Lower case, letters and digits only, single spaces."""
    return " ".join(default_process(value or "").split())


def year_of(value: str | None) -> str:
    found = re.search(r"(?:18|19|20)\d\d", value or "")
    return found.group() if found else ""


def number_of(value: str | None) -> str:
    """The digits of an ISBN-13 or a phone number, or nothing if it is neither."""
    digits = re.sub(r"\.0+$", "", (value or "").strip())
    digits = re.sub(r"\D", "", digits)
    return digits if len(digits) in (10, 13) and not digits.endswith("000000") else ""


def shared_fields(pair: RecordPair) -> list[str]:
    return [name for name in pair.left if name in pair.right and name != "id"]


def _ids(pair: RecordPair) -> tuple[str, str]:
    return str(pair.left["id"]), str(pair.right["id"])


# --- Free rules -------------------------------------------------------------------


def f1_score(predicted: Bools, match: Bools) -> float:
    total = int(predicted.sum() + match.sum())
    return 2 * int((predicted & match).sum()) / total if total else 0.0


def best_cutoff(scores: Floats, match: Bools) -> float:
    """The cutoff with the highest F1; ties go to the highest cutoff."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    found = np.cumsum(match[order])
    last_of_value = np.append(ranked[1:] != ranked[:-1], True)
    f1 = np.where(last_of_value, 2 * found / (np.arange(1, len(ranked) + 1) + match.sum()), -1.0)
    return float(ranked[int(np.argmax(f1))])


def leave_one_out_f1(scores: Floats, match: Bools) -> float:
    """F1 over all pairs, each decided with the best cutoff of the others."""
    rest = ~np.eye(len(scores), dtype=bool)
    cutoffs = np.array([best_cutoff(scores[keep], match[keep]) for keep in rest])
    return f1_score(scores >= cutoffs, match)


def text_scores(pairs: Sequence[RecordPair], fields: Sequence[str] | None) -> Floats:
    """Token sort ratio of the given fields, or of all shared fields, joined in order."""

    def text(record: Record, names: Sequence[str]) -> str:
        return clean(" ".join(record[name] or "" for name in names))

    names = [fields or shared_fields(pair) for pair in pairs]
    return np.array(
        [
            fuzz.token_sort_ratio(text(p.left, n), text(p.right, n))
            for p, n in zip(pairs, names, strict=True)
        ],
        dtype=np.float64,
    )


# --- One dataset ------------------------------------------------------------------


def audit(name: Name, data_dir: Path) -> dict[str, Any]:
    data = load_magellan_784(data_dir, name)
    pairs, fields = data.pairs, FIELDS[name]
    match = np.array([pair.match for pair in pairs], dtype=bool)
    title, text = text_scores(pairs, [fields.title]), text_scores(pairs, None)

    labels: dict[tuple[str, str], list[bool]] = defaultdict(list)
    by_text: dict[tuple[str, str], set[bool]] = defaultdict(set)
    for pair in pairs:
        left, right = (record_id.split("#")[0] for record_id in _ids(pair))
        labels[left, right].append(pair.match)
        names = shared_fields(pair)
        key = tuple("|".join(clean(side[n]) for n in names) for side in (pair.left, pair.right))
        by_text[key[0], key[1]].add(pair.match)

    result: dict[str, Any] = {
        "pairs": len(pairs),
        "matches": int(match.sum()),
        "unlabelled": data.unlabelled,
        "records": len({record_id for pair in pairs for record_id in _ids(pair)}),
        "repeated_pairs": sum(len(found) - 1 for found in labels.values()),
        "contradicting_ids": sum(len(set(found)) > 1 for found in labels.values()),
        "contradicting_texts": sum(len(found) > 1 for found in by_text.values()),
        "f1": {
            "all_match": f1_score(np.ones_like(match), match),
            "title": leave_one_out_f1(title, match),
            "text": leave_one_out_f1(text, match),
        },
        "doubts": find_doubts(pairs, fields, title),
    }
    if fields.number:
        numbers = [
            (number_of(p.left[fields.number]), number_of(p.right[fields.number])) for p in pairs
        ]
        equal = np.array([bool(a) and a == b for a, b in numbers], dtype=bool)
        result["f1"]["number"] = f1_score(equal, match)
    if name in DECIDERS:
        result["same_title"] = same_title_labels(pairs, DECIDERS[name], title)
    if data.split:
        fitted = len(data.split.train) + len(data.split.valid)
        result["split"] = {
            split: [len(rows), sum(pair.match for pair in rows)]
            for split, rows in (
                ("train", data.split.train),
                ("valid", data.split.valid),
                ("test", data.split.test),
            )
        }
        result["test_f1"] = {
            rule: f1_score(
                scores[fitted:] >= best_cutoff(scores[:fitted], match[:fitted]), match[fitted:]
            )
            for rule, scores in (("title", title), ("text", text))
        }
    return result


def same_title_labels(
    pairs: Sequence[RecordPair], decider: str, title: Floats
) -> dict[str, dict[str, int]]:
    """Labels of the pairs with the same title, by whether the deciding field is equal."""
    counts = {side: {"match": 0, "non_match": 0} for side in ("equal", "different")}
    for pair, similarity in zip(pairs, title, strict=True):
        a, b = clean(pair.left[decider]), clean(pair.right[decider])
        if similarity >= SAME_TITLE and a and b:
            side = "equal" if a == b else "different"
            counts[side]["match" if pair.match else "non_match"] += 1
    return counts


def find_doubts(pairs: Sequence[RecordPair], fields: Fields, title: Floats) -> dict[str, list[int]]:
    """Per reason in ``DOUBTS``, the positions of the pairs whose label looks doubtful."""
    groups = nx.connected_components(nx.Graph(_ids(pair) for pair in pairs if pair.match))
    group_of = {record: number for number, group in enumerate(groups) for record in group}
    doubts: dict[str, list[int]] = {reason: [] for reason in DOUBTS}
    for position, pair in enumerate(pairs):
        left, right = pair.left, pair.right
        years = [year_of(side[fields.year]) if fields.year else "" for side in (left, right)]
        numbers = [
            number_of(side[fields.number]) if fields.number else "" for side in (left, right)
        ]
        a, b = _ids(pair)
        if pair.match:
            found = {
                "other_number_match": all(numbers) and numbers[0] != numbers[1],
                "unlike_titles_match": title[position] < LOW_SIMILARITY,
            }
        else:
            same_title = bool(clean(left[fields.title])) and title[position] == 100
            found = {
                "same_text_non_match": all(
                    clean(left[name]) == clean(right[name]) for name in shared_fields(pair)
                ),
                "same_title_year_non_match": same_title and all(years) and years[0] == years[1],
                "same_number_non_match": all(numbers) and numbers[0] == numbers[1],
                "non_match_inside_cluster": a in group_of and group_of[a] == group_of.get(b),
            }
        for reason, applies in found.items():
            if applies:
                doubts[reason].append(position)
    return doubts


# --- Between datasets -------------------------------------------------------------


def keys(record: dict[str, Any], fields: Fields) -> set[str]:
    """What identifies a record across datasets.

    The title together with the year where there is one, otherwise the title alone, and the
    ISBN or phone number.
    """
    title = clean(record[fields.title])
    year = year_of(str(record[fields.year] or "")) if fields.year else ""
    number = number_of(str(record[fields.number] or "")) if fields.number else ""
    found = {f"title:{title}"} if title else set()
    if title and year:
        found.add(f"title+year:{title}|{year}")
    if number:
        found.add(f"number:{number}")
    return found


def strongest(left: Fields, right: Fields) -> str:
    """The strictest key that both datasets have."""
    if left.number and right.number:
        return "number"
    return "title+year" if left.year and right.year else "title"


def overlaps(data_dir: Path) -> list[dict[str, Any]]:
    """Records and labelled pairs that occur in two datasets, for datasets that share any."""
    records: dict[str, list[dict[str, Any]]] = {}
    pairs = {name: load_magellan_784(data_dir, name).pairs for name in DATASETS}
    for name, rows in pairs.items():
        records[name] = list({r["id"]: r for p in rows for r in (p.left, p.right)}.values())
    for shipped in SHIPPED:
        corpus = get_benchmark(shipped).load()[0]
        records[shipped] = [record.model_dump() for record in corpus]
    fields: dict[str, Fields] = {**dict(FIELDS.items()), **SHIPPED}

    def key_sets(name: str, kind: str) -> list[set[str]]:
        prefix = kind + ":"
        return [
            {key for key in keys(record, fields[name]) if key.startswith(prefix)}
            for record in records[name]
        ]

    def pair_labels(name: str, kind: str) -> dict[frozenset[str], set[bool]]:
        found: dict[frozenset[str], set[bool]] = defaultdict(set)
        for pair in pairs.get(name, ()):  # type: ignore[call-overload]
            sides = [
                [key for key in keys(side, fields[name]) if key.startswith(kind + ":")]
                for side in (pair.left, pair.right)
            ]
            if all(sides):
                found[frozenset((sides[0][0], sides[1][0]))].add(pair.match)
        return found

    result = []
    for a, b in ((a, b) for topic in TOPICS for a, b in combinations(topic, 2)):
        if a in SHIPPED and b in SHIPPED:
            continue
        kind = strongest(fields[a], fields[b])
        left, right = key_sets(a, kind), key_sets(b, kind)
        common = set().union(*left) & set().union(*right)
        left_pairs, right_pairs = pair_labels(a, kind), pair_labels(b, kind)
        both = left_pairs.keys() & right_pairs.keys()
        if common:
            result.append(
                {
                    "a": a,
                    "b": b,
                    "key": kind,
                    "records_a": sum(bool(found & common) for found in left),
                    "records_b": sum(bool(found & common) for found in right),
                    "of_a": len(left),
                    "of_b": len(right),
                    "same_pairs": len(both),
                    "same_pairs_other_label": sum(left_pairs[k] != right_pairs[k] for k in both),
                }
            )
    return result


# --- Download and report ----------------------------------------------------------


def download(data_dir: Path) -> None:
    """Fetch what is missing and check every file."""
    for path in FILES:
        root, _, name = path.partition("/")
        files = {name: FILES[path]}
        # fetch() builds <url>/<commit>/<name> and stores <cache>/<commit>/<name>. The folder
        # takes the place of the commit, which is part of the URL here.
        fetch(data_dir, name, url=SOURCES[root], commit=root, files=files)


def percent(value: float | None) -> str:
    return "" if value is None else f"{100 * value:.1f}"


def markdown_table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|---|" + "---:|" * (len(head) - 1),
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def render_report(results: dict[str, Any]) -> str:
    """Render the Markdown report from the results alone."""
    sets: dict[str, dict[str, Any]] = results["datasets"]
    split = {name: found for name, found in sets.items() if "split" in found}
    total = Counter[str]()
    for found in sets.values():
        total.update({key: found[key] for key in ("pairs", "matches", "unlabelled")})
    flagged = {
        name: len({p for places in found["doubts"].values() for p in places})
        for name, found in sets.items()
    }
    lines = [
        '# The 24 Magellan "784" datasets: audit',
        "",
        "Generated by `examples/research/magellan_784_audit.py`. Do not edit by hand. The source",
        "states no licence, so this page has counts only. No model was called.",
        "",
        f"Together {total['pairs']:,} labelled pairs, {total['matches']:,} of them matches. Rows",
        f"without a label: {total['unlabelled']}.",
        "",
        "## Size and free rules",
        "",
        "F1 in percent. `All match` calls every pair a match. `Title` and `all fields` compare",
        "text (token sort ratio) with a cutoff chosen by leaving out one pair at a time.",
        "`Number` matches pairs with an equal ISBN or phone number and has no cutoff.",
        "The cutoffs see every pair of the dataset but one, so these values are for comparing",
        "datasets and not for reporting quality.",
        "",
        *markdown_table(
            (
                "Dataset",
                "Pairs",
                "Matches",
                "Records",
                "All match",
                "Title",
                "All fields",
                "Number",
            ),
            (
                (
                    name,
                    found["pairs"],
                    found["matches"],
                    found["records"],
                    *(
                        percent(found["f1"].get(k))
                        for k in ("all_match", "title", "text", "number")
                    ),
                )
                for name, found in sets.items()
            ),
        ),
        "",
        "Test F1 where a split is published, with the cutoff chosen on train and valid:",
        "",
        *markdown_table(
            ("Dataset", "Train", "Valid", "Test", "Title", "All fields"),
            (
                (
                    f"{name} ({PUBLISHED_SPLITS[name]})",  # type: ignore[index]
                    *("{} / {}".format(*found["split"][s]) for s in ("train", "valid", "test")),
                    percent(found["test_f1"]["title"]),
                    percent(found["test_f1"]["text"]),
                )
                for name, found in split.items()
            ),
        ),
        "",
        "The three splits are given as pairs / matches.",
        "",
        "## Labels",
        "",
        "`Repeated` pairs have the same two ids as an earlier row. `Contradicting` pairs have",
        "the same text on both sides but two different labels.",
        "",
        *markdown_table(
            ("Dataset", "No label", "Repeated", "Contradicting"),
            (
                (n, f["unlabelled"], f["repeated_pairs"], f["contradicting_texts"])
                for n, f in sets.items()
                if f["unlabelled"] or f["repeated_pairs"] or f["contradicting_texts"]
            ),
        ),
        "",
        "All other datasets have none of these.",
        "",
        "## Labels that look doubtful",
        "",
        "Found by rule, so a hint and not a verdict. A pair can count in several columns; `any`",
        "counts it once.",
        "",
        *markdown_table(
            ("Dataset", *DOUBTS.values(), "any"),
            (
                (name, *(len(found["doubts"][r]) or "" for r in DOUBTS), flagged[name] or "")
                for name, found in sets.items()
            ),
        ),
        "",
        "## What decides when the titles are the same",
        "",
        f"Pairs with a title similarity of {SAME_TITLE:.0f} or more, where both records have the",
        "named field, as matches / non-matches. If the two columns differ clearly, the field is",
        "part of what the labels mean by `the same`.",
        "",
        *markdown_table(
            ("Dataset", "Field", "Field equal", "Field different"),
            (
                (
                    name,
                    DECIDERS[name],  # type: ignore[index]
                    *(
                        "{match} / {non_match}".format(**found["same_title"][side])
                        for side in ("equal", "different")
                    ),
                )
                for name, found in sets.items()
                if "same_title" in found
            ),
        ),
        "",
        "## Records in more than one dataset",
        "",
        "Records count as the same if they have an equal ISBN or phone number, or else an equal",
        "title and year, or else an equal title. An equal title alone is weak evidence: different",
        "books share titles, and chains share names. `Same pairs` are labelled in both, compared",
        "by the same key.",
        "Combinations that share nothing are left out, and so are those of two shipped datasets.",
        "",
        *markdown_table(
            ("Datasets", "Compared by", "Records of the first", "Records of the second")
            + ("Same pairs", "With other label"),
            (
                (
                    f"{row['a']}, {row['b']}",
                    row["key"],
                    f"{row['records_a']} of {row['of_a']:,}",
                    f"{row['records_b']} of {row['of_b']:,}",
                    row["same_pairs"] or "",
                    row["same_pairs_other_label"] or "",
                )
                for row in results["overlaps"]
            ),
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and audit the Magellan 784 datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("tmp/magellan_784"))
    parser.add_argument(
        "--results-dir", type=Path, default=Path("examples/research/results/magellan_784")
    )
    parser.add_argument("--download-only", action="store_true", help="fetch the files and stop")
    args = parser.parse_args(argv)
    try:
        download(args.data_dir)
    except ReplicationError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    print(f"files are in {args.data_dir}")
    if args.download_only:
        return 0
    results = {
        "datasets": {name: audit(name, args.data_dir) for name in DATASETS},
        "overlaps": overlaps(args.data_dir),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (args.results_dir / "report.md").write_text(render_report(results), encoding="utf-8")
    print(f"report is in {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
