"""Download and audit the FlexER datasets: one label per meaning of "the same". No model is called.

The files are downloaded once from one pinned commit of BarGenossar/FlexER, checked against
the hashes in ``FILES`` and kept in the gitignored ``tmp/``, where
``langres.data.flexer.load_flexer`` reads them.

For each dataset the script then counts

* pairs, records and positive labels, next to the numbers in the paper;
* labels that contradict each other: across meanings (the same product, but not the same
  brand), across repeated pairs, and matches that link a non-match;
* test pairs and test records that also occur in train or valid;
* how well one title similarity does for each meaning, with the cutoff that has the best F1
  on train and valid.

The report holds counts only, no record text.

Usage::

    uv run python examples/research/flexer_audit.py
    uv run python examples/research/flexer_audit.py --download-only
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).parent))

from magellan_784_audit import (  # noqa: E402
    LOW_SIMILARITY,
    best_cutoff,
    clean,
    f1_score,
    markdown_table,
    percent,
)
from profile_accretion_replication import ReplicationError, fetch  # noqa: E402

from langres.data.flexer import (  # noqa: E402
    DATASETS,
    MEANINGS,
    FlexERDataset,
    LabelledPair,
    Name,
    load_flexer,
)
from langres.data.registry import get_benchmark  # noqa: E402

COMMIT = "f3c51e270cf5aeb095061078f6bc03684462b3fe"
SOURCE = f"https://raw.githubusercontent.com/BarGenossar/FlexER/{COMMIT}"
#: Path in the cache and in the repository -> SHA-256 on 2026-12-26.
FILES: dict[str, str] = {
    "data/Amazon/Amazon-Website/Amazon-Website_test0.txt": (
        "24ddd9233c5068fe5068339c7ca81bd9809f89ee8b28c3f2c2350cdcd4c804f6"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_test1.txt": (
        "ea34772d5b976e5198c911b0a6973d59f346fbd21400dcc9d8683a9bd3907003"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_test2.txt": (
        "d1c681f6bf57c77dcc5b76f19f5cbc52657857bff6465f2f777ea84f4ca638ba"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_test3.txt": (
        "a3fb32de30bc5648e56ec3b488f7d5d0a4655f1a2158914f68f2216332eec1fe"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_test4.txt": (
        "bd4539cfff1adafb3cb24c8de274ef2cfb83b69bcd4b1ae38dacc3104a66c9da"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_train0.txt": (
        "e3f59b7f9864a1aae2d3e9b92bd24d22e8343492634afb837cf3aea115bd04b2"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_train1.txt": (
        "4f5e4dc72e0e0859704769f2b7a3ee30cc479d92c89815a0fcdbf790e565eb0f"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_train2.txt": (
        "bce6510b60be762a94ec05b7db92e9f938534922b27c198b976b09f9c6193973"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_train3.txt": (
        "7561966c80bce89434681ac0b375f0169562b4da5879307ba38b024acbabe18e"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_train4.txt": (
        "213b12a26103ce6a74253863e63d2769ed209a5d09f375c6d378ad6e2f4814e1"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_valid0.txt": (
        "c698d8ac37b33933c5b03de0bd1ce186b2d6979eda7b73b66100cacd2a77942d"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_valid1.txt": (
        "9eff8d3e043bba3f69a2b4f969967f9abcb238f44352ccbe8b9e29c176d54ae5"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_valid2.txt": (
        "9c7ab6830b69ce97e86b3b038fbdb02b40a9b2ad811c279c557907db3b466236"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_valid3.txt": (
        "ea0eb17525dea52411bd527e230d61af9342628f0af180a5cc24d5b6dc5a33d9"
    ),
    "data/Amazon/Amazon-Website/Amazon-Website_valid4.txt": (
        "2beeba19e0af4890eea0de2713b9442a646bcec915b8c3bbb4953ec9103e2057"
    ),
    "data/WDC/WDC_small/WDC_small_test_Multilabel.txt": (
        "f044785edbc2dc7eb4b7c483547172b08ccd4c38f7bd11769827f1a6d9a3db0f"
    ),
    "data/WDC/WDC_small/WDC_small_train_Multilabel.txt": (
        "1e6591b09175742fb827a1564f2cbecd8ba82bb3d59be3251899d2cc3bba4839"
    ),
    "data/WDC/WDC_small/WDC_small_valid_Multilabel.txt": (
        "f9fb5d9880a539a31911f63fb0960872c5a52085f7ff9eece64fdf35e65cfb9e"
    ),
    "data/er_magellan/Structured/Walmart-Amazon/Walmart-Amazon_test_Multilabel.txt": (
        "4504c5167ba91a94e8e6377d1c4bba5d2c980b79bb1b2dea1e2023c0215eaabe"
    ),
    "data/er_magellan/Structured/Walmart-Amazon/Walmart-Amazon_train_Multilabel.txt": (
        "08e4fbb3056d6a3a29fb12940253eb204c07cbdc5efcc752a28034c7f1bae823"
    ),
    "data/er_magellan/Structured/Walmart-Amazon/Walmart-Amazon_valid_Multilabel.txt": (
        "c618561d49af1e02aeb1d25c322ea2b4d3aeff9402ce7ca0fff41a63179f746c"
    ),
}

#: Records and pairs in Table 3 of the paper (arXiv 2209.07569).
PAPER_SIZE: dict[Name, tuple[int, int]] = {
    "amazon_mi": (3835, 15404),
    "walmart_amazon": (24628, 10242),
    "wdc": (10935, 30673),
}
#: Positive labels in percent in Table 4 of the paper: train, valid, test for each meaning.
PAPER_POSITIVE: dict[Name, tuple[tuple[float, float, float], ...]] = {
    "amazon_mi": (
        (15.1, 16.2, 15.4),
        (20.0, 21.3, 21.4),
        (49.7, 50.7, 49.0),
        (66.8, 67.3, 67.2),
        (49.7, 50.7, 49.0),
    ),
    "walmart_amazon": ((9.4, 9.4, 9.4), (75.7, 75.7, 76.4), (79.9, 79.0, 80.0), (89.7, 90.2, 90.5)),
    "wdc": ((11.6, 11.4, 11.3), (43.8, 43.8, 43.8), (67.0, 66.6, 67.2)),
}
#: Pairs of meanings where the first should imply the second.
IMPLIES: dict[Name, tuple[tuple[str, str], ...]] = {
    "amazon_mi": (
        ("equivalence", "same_brand"),
        ("equivalence", "similar_category_set"),
        ("equivalence", "same_main_category"),
        ("same_main_category_and_similar_category_set", "similar_category_set"),
        ("same_main_category_and_similar_category_set", "same_main_category"),
    ),
    "walmart_amazon": (
        ("equivalence", "same_brand"),
        ("equivalence", "same_main_category"),
        ("same_main_category", "same_general_category"),
    ),
    "wdc": (("equivalence", "same_category"), ("same_category", "same_general_category")),
}
#: The dataset langres ships that has the same origin.
SHIPPED: dict[Name, str] = {"walmart_amazon": "walmart_amazon", "wdc": "wdc_computers"}
SPLITS = ("train", "valid", "test")


def _ids(pair: LabelledPair) -> frozenset[str]:
    return frozenset((str(pair.left["id"]), str(pair.right["id"])))


def audit(data: FlexERDataset) -> dict[str, Any]:
    splits = {split: getattr(data, split) for split in SPLITS}
    pairs: list[LabelledPair] = [pair for rows in splits.values() for pair in rows]
    fitted = len(data.train) + len(data.valid)
    title = np.array(
        [fuzz.token_sort_ratio(clean(p.left["title"]), clean(p.right["title"])) for p in pairs]
    )

    repeated: dict[frozenset[str], list[LabelledPair]] = defaultdict(list)
    for pair in pairs:
        repeated[_ids(pair)].append(pair)
    known_pairs = {_ids(pair) for pair in pairs[:fitted]}
    known_records = set().union(*known_pairs)

    meanings: dict[str, Any] = {}
    for meaning in MEANINGS[data.name]:
        label = np.array([pair.labels[meaning] for pair in pairs])
        cutoff = best_cutoff(title[:fitted], label[:fitted])
        meanings[meaning] = {
            "positive": {s: sum(p.labels[meaning] for p in rows) for s, rows in splits.items()},
            "contradicting": sum(
                len({p.labels[meaning] for p in g}) > 1 for g in repeated.values()
            ),
            "cutoff": cutoff,
            "test_f1": f1_score(title[fitted:] >= cutoff, label[fitted:]),
            "test_f1_all_match": f1_score(np.ones(len(data.test), dtype=bool), label[fitted:]),
        }

    match = np.array([pair.labels["equivalence"] for pair in pairs])
    groups = nx.connected_components(
        nx.Graph(
            (p.left["id"], p.right["id"]) for p, same in zip(pairs, match, strict=True) if same
        )
    )
    group_of = {record: number for number, group in enumerate(groups) for record in group}
    return {
        "pairs": {split: len(rows) for split, rows in splits.items()},
        "records": len({record for ids in repeated for record in ids}),
        "distinct_pairs": len(repeated),
        "meanings": meanings,
        "combinations": dict(
            Counter("".join(str(int(v)) for v in p.labels.values()) for p in pairs).most_common()
        ),
        "broken_implications": [
            [
                a,
                b,
                sum(p.labels[a] and not p.labels[b] for p in pairs),
                sum(p.labels[a] for p in pairs),
            ]
            for a, b in IMPLIES[data.name]
        ],
        "both_parts_without_the_whole": sum(
            p.labels["similar_category_set"]
            and p.labels["same_main_category"]
            and not p.labels["same_main_category_and_similar_category_set"]
            for p in pairs
        )
        if data.name == "amazon_mi"
        else None,
        "record_with_itself": {
            "pairs": sum(len(_ids(pair)) == 1 for pair in pairs),
            "not_equivalent": sum(
                len(_ids(pair)) == 1 and not pair.labels["equivalence"] for pair in pairs
            ),
        },
        "unlike_titles_equivalent": int(((title < LOW_SIMILARITY) & match).sum()),
        "non_match_inside_cluster": sum(
            not same
            and p.left["id"] in group_of
            and group_of[p.left["id"]] == group_of.get(p.right["id"])
            for p, same in zip(pairs, match, strict=True)
        ),
        "test_seen_before": {
            "pairs": sum(_ids(pair) in known_pairs for pair in data.test),
            "one_record": sum(bool(_ids(pair) & known_records) for pair in data.test),
            "both_records": sum(_ids(pair) <= known_records for pair in data.test),
        },
    }


def overlap(data: FlexERDataset) -> dict[str, Any] | None:
    """Titles and matches that also occur in the dataset langres ships, by equal title."""
    if data.name not in SHIPPED:
        return None
    corpus, _, gold = get_benchmark(SHIPPED[data.name]).load()
    title_of = {record.id: clean(record.title) for record in corpus}
    gold_titles = {frozenset(title_of[record] for record in pair) for pair in gold}
    shipped = set(title_of.values())
    pairs = (*data.train, *data.valid, *data.test)
    titles = {clean(side["title"]) for pair in pairs for side in (pair.left, pair.right)}
    matches = {
        frozenset((clean(pair.left["title"]), clean(pair.right["title"])))
        for pair in pairs
        if pair.labels["equivalence"]
    }
    return {
        "shipped": SHIPPED[data.name],
        "titles": len(titles),
        "titles_shared": len(titles & shipped),
        "matches": len(matches),
        "matches_shared": len(matches & gold_titles),
    }


def download(data_dir: Path) -> None:
    """Fetch what is missing and check every file."""
    for path in FILES:
        root, _, name = path.partition("/")
        # fetch() builds <url>/<commit>/<name> and stores <cache>/<commit>/<name>. The folder
        # "data" takes the place of the commit, which is part of the URL here.
        fetch(data_dir, name, url=SOURCE, commit=root, files={name: FILES[path]})


def _words(meaning: str) -> str:
    return meaning.replace("_", " ")


def render_report(results: dict[Name, dict[str, Any]]) -> str:
    """Render the Markdown report from the results alone."""
    lines = [
        '# FlexER: one label per meaning of "the same". Audit',
        "",
        "Generated by `examples/research/flexer_audit.py`. Do not edit by hand. The repository is",
        "Apache-2.0 but says nothing about the data itself, so this page has counts only. No model",
        "was called.",
        "",
        "## Size",
        "",
        "Records are distinct texts, because the files have no record ids. `Paper` is Table 3 of",
        "the paper.",
        "",
        *markdown_table(
            ("Dataset", "Train", "Valid", "Test", "Pairs", "Paper", "Records", "Paper")
            + ("Distinct pairs",),
            (
                (
                    name,
                    *found["pairs"].values(),
                    sum(found["pairs"].values()),
                    PAPER_SIZE[name][1],
                    found["records"],
                    PAPER_SIZE[name][0],
                    found["distinct_pairs"],
                )
                for name, found in results.items()
            ),
        ),
        "",
        "## Labels and one free rule per meaning",
        "",
        "Positive labels in percent as train / valid / test, next to Table 4 of the paper. The",
        "files only number the meanings; the names follow the order of that table. The rule calls",
        "a pair positive if the token sort ratio of the titles reaches a cutoff, chosen on train",
        "and valid. F1 on the test pairs, in percent.",
        "",
        *markdown_table(
            ("Dataset", "Meaning", "Positive", "Paper", "Cutoff", "Rule F1", "All positive F1"),
            (
                (
                    name,
                    _words(meaning),
                    " / ".join(percent(m["positive"][s] / found["pairs"][s]) for s in SPLITS),
                    " / ".join(map(str, PAPER_POSITIVE[name][number])),
                    f"{m['cutoff']:.0f}",
                    percent(m["test_f1"]),
                    percent(m["test_f1_all_match"]),
                )
                for name, found in results.items()
                for number, (meaning, m) in enumerate(found["meanings"].items())
            ),
        ),
        "",
        "## Labels that contradict another meaning",
        "",
        "Pairs that have the first label but not the second, although the first should imply it.",
        "",
        *markdown_table(
            ("Dataset", "First label", "Second label", "Pairs", "Of"),
            (
                (name, _words(a), _words(b), count, total)
                for name, found in results.items()
                for a, b, count, total in found["broken_implications"]
            ),
        ),
        "",
        "In AmazonMI, the pairs with the same main category and a similar category set, but",
        "without the label for both together:",
        f"{results['amazon_mi']['both_parts_without_the_whole']:,}.",
        "By the paper's definition there should be none.",
        "",
        "## Labels that look doubtful",
        "",
        "`Same text twice` counts pairs whose two records are the same text; if such a pair is not",
        "equivalent, its label is wrong or its two records differ in something the files leave out.",
        "The other columns are found by rule, so they are hints and not verdicts. `Unlike` is a",
        f"title similarity below {LOW_SIMILARITY:.0f}.",
        "",
        *markdown_table(
            ("Dataset", "Same text twice", "of these not equivalent", "Equivalent, titles unlike")
            + ("Not equivalent, but linked by others",),
            (
                (
                    name,
                    found["record_with_itself"]["pairs"],
                    found["record_with_itself"]["not_equivalent"],
                    found["unlike_titles_equivalent"],
                    found["non_match_inside_cluster"],
                )
                for name, found in results.items()
            ),
        ),
        "",
        "Distinct pairs that occur more than once with different labels:",
        "",
        *markdown_table(
            ("Dataset", "Meaning", "Pairs"),
            (
                (name, _words(meaning), m["contradicting"])
                for name, found in results.items()
                for meaning, m in found["meanings"].items()
                if m["contradicting"]
            ),
        ),
        "",
        "## Test pairs seen before",
        "",
        "Test pairs that also occur in train or valid, in either order, and test pairs with one or",
        "both records in train or valid.",
        "",
        *markdown_table(
            ("Dataset", "Test pairs", "Same pair", "At least one record", "Both records"),
            (
                (name, found["pairs"]["test"], *(found["test_seen_before"][k] for k in keys))
                for name, found in results.items()
                for keys in (("pairs", "one_record", "both_records"),)
            ),
        ),
        "",
        "## Shared with datasets langres ships",
        "",
        "Compared by equal title. `Matches` are distinct title pairs labelled equivalent.",
        "",
        *markdown_table(
            ("Dataset", "Shipped dataset", "Titles shared", "Matches shared"),
            (
                (
                    name,
                    found["overlap"]["shipped"],
                    f"{found['overlap']['titles_shared']:,} of {found['overlap']['titles']:,}",
                    f"{found['overlap']['matches_shared']:,} of {found['overlap']['matches']:,}",
                )
                for name, found in results.items()
                if found["overlap"]
            ),
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and audit the FlexER datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("tmp/flexer"))
    parser.add_argument(
        "--results-dir", type=Path, default=Path("examples/research/results/flexer")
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
    results: dict[Name, dict[str, Any]] = {}
    for name in DATASETS:
        data = load_flexer(args.data_dir / "data", name)
        results[name] = {**audit(data), "overlap": overlap(data)}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (args.results_dir / "report.md").write_text(render_report(results), encoding="utf-8")
    print(f"report is in {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
