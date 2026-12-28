"""Download and audit Billiger.de Products in its recommended setting. No model is called.

The files are downloaded once from one pinned commit of wbsg-uni-mannheim/billiger-de-products,
checked against the hashes in ``FILES`` and kept in the gitignored ``tmp/``, where
``langres.data.billiger.load_billiger`` reads them.

The script then counts

* pairs, offers, products and matches, and compares them with the source's own statistics;
* labels that differ from the product ids, which only the test set has, and other labels that
  look doubtful;
* offers and products that occur in two splits, and whether German and English agree;
* how well one name similarity does, with the cutoff that has the best F1 on valid.

The report holds counts only, no record text.

Usage::

    uv run python examples/research/billiger_audit.py
    uv run python examples/research/billiger_audit.py --download-only
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any, get_args

import networkx as nx
import numpy as np
from numpy.typing import NDArray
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

from langres.data.billiger import (  # noqa: E402
    BilligerDataset,
    Language,
    OfferPair,
    Size,
    load_billiger,
)

COMMIT = "3874e2b2b01b2403a331009f0966382f92f643fa"
SOURCE = f"https://raw.githubusercontent.com/wbsg-uni-mannheim/billiger-de-products/{COMMIT}"
#: Path in the cache and in the repository -> SHA-256 on 2026-12-26.
FILES: dict[str, str] = {
    "data/solute_de/gold-standards_adjusted/products80cc20rnd050un_gs.json.gz": (
        "a6f703bf3e454587316eb00e509700723a563230e195be18cb4c823176f7b5f3"
    ),
    "data/solute_de/training-sets/products80cc20rnd000un_train_large.json.gz": (
        "bd8ee214df1a19290e3559cffbd4ce7276f8becc1ce03f8a8a8c109bdb5ab5a6"
    ),
    "data/solute_de/training-sets/products80cc20rnd000un_train_medium.json.gz": (
        "9c246146388f6c169b461566cd93800f9b3625652a786c19e2fbb66ad7fb88bd"
    ),
    "data/solute_de/training-sets/products80cc20rnd000un_train_small.json.gz": (
        "6bc5369947834a919a27db437d51a03f71b20d65ddd953d245c8be695a67eaf5"
    ),
    "data/solute_de/validation-sets/products80cc20rnd000un_valid_large.json.gz": (
        "951f3efca6d3f10b6052c146a9444c447e4e7239f801f4aa9cecf9f4b7903ac9"
    ),
    "data/solute_de/validation-sets/products80cc20rnd000un_valid_medium.json.gz": (
        "4a4931b1b3ba1724c8c1815c386e255cbe4f7412f41bed3166a35300fb323e20"
    ),
    "data/solute_de/validation-sets/products80cc20rnd000un_valid_small.json.gz": (
        "52cbf9e1590b507f45847ac46818ec97c68f4723465cfcfc8785740f506a9d83"
    ),
    "data/solute_en/gold-standards_adjusted/products80cc20rnd050un_gs.json.gz": (
        "c78823fe04961dc31e7889af4a402be6b61866626f0a16b070082c5dc6c91048"
    ),
    "data/solute_en/training-sets/products80cc20rnd000un_train_large.json.gz": (
        "4c0cee773b9efd0eb4327b2652adb885b5caa980a043dd0fc11b73dbaf068fad"
    ),
    "data/solute_en/training-sets/products80cc20rnd000un_train_medium.json.gz": (
        "5edf0c84dfd436998bab6efa024ff9a47b0d9dffb3d3df8cae33a4e51194394e"
    ),
    "data/solute_en/training-sets/products80cc20rnd000un_train_small.json.gz": (
        "541ea3ff0fec9c117c66911a53a0ac8eab0034ec08fde9723ffd4c91633776c2"
    ),
    "data/solute_en/validation-sets/products80cc20rnd000un_valid_large.json.gz": (
        "3b446c535f8495852e5ddcdcabf5dba31556f90ff04db58ac9b5e9795a8c6481"
    ),
    "data/solute_en/validation-sets/products80cc20rnd000un_valid_medium.json.gz": (
        "3288472e5f1dc10f7870241fcb2203dfae344e4071a21ca4f6c18d0e92734c01"
    ),
    "data/solute_en/validation-sets/products80cc20rnd000un_valid_small.json.gz": (
        "ab430df3c7e7e35f64e67aef43421ceffa0aa81ed10c86888a850542a9a4f00a"
    ),
}

#: Pairs, offers, products and matches in ``docs/version-1.1/file_statistics.csv`` of the source.
SOURCE_COUNTS: dict[str, tuple[int, int, int, int]] = {
    "train_small": (2475, 1000, 500, 492),
    "train_medium": (5897, 1500, 500, 1462),
    "train_large": (26571, 3498, 500, 12747),
    "valid_small": (2470, 1000, 500, 485),
    "valid_medium": (3455, 1000, 500, 485),
    "valid_large": (4452, 1000, 500, 485),
    "test": (4427, 999, 500, 339),
}
#: F1 on this test set in ``reports/final_results/summary.csv`` of the source: German, English.
#: The first five were trained on the large set and are means over 2 or 3 seeds.
PUBLISHED: dict[str, tuple[float, float]] = {
    "Ditto": (57.24, 61.62),
    "XLM-R": (58.01, 56.90),
    "RoBERTa": (54.47, 59.83),
    "HierGAT": (51.69, 59.50),
    "R-SupCon": (47.24, 43.91),
    "GPT-5.2, simple prompt": (67.11, 69.09),
    "GPT-5.2, prompt with rules": (77.99, 80.54),
}
SIZES: tuple[Size, ...] = get_args(Size)


def _ids(pair: OfferPair) -> tuple[str, str]:
    return str(pair.left["id"]), str(pair.right["id"])


def name_scores(pairs: Sequence[OfferPair]) -> NDArray[np.float64]:
    return np.array(
        [fuzz.token_sort_ratio(clean(p.left["name"]), clean(p.right["name"])) for p in pairs],
        dtype=np.float64,
    )


def _matches(pairs: Sequence[OfferPair]) -> NDArray[np.bool_]:
    return np.array([pair.match for pair in pairs], dtype=bool)


def count_labels(pairs: Sequence[OfferPair]) -> dict[str, int]:
    """Sizes and doubtful labels of one split."""
    title, match = name_scores(pairs), _matches(pairs)
    same_product = np.array([pair.products[0] == pair.products[1] for pair in pairs])
    groups = nx.connected_components(nx.Graph(_ids(pair) for pair in pairs if pair.match))
    group_of = {offer: number for number, group in enumerate(groups) for offer in group}
    return {
        "pairs": len(pairs),
        "offers": len({offer for pair in pairs for offer in _ids(pair)}),
        "products": len({product for pair in pairs for product in pair.products}),
        "matches": int(match.sum()),
        "repeated_pairs": len(pairs) - len({frozenset(_ids(pair)) for pair in pairs}),
        "same_product": int(same_product.sum()),
        "same_product_non_match": int((same_product & ~match).sum()),
        "other_product_match": int((~same_product & match).sum()),
        "same_name_non_match": int(((title == 100) & ~match).sum()),
        "unlike_names_match": int(((title < LOW_SIMILARITY) & match).sum()),
        "non_match_inside_cluster": sum(
            not pair.match
            and _ids(pair)[0] in group_of
            and group_of[_ids(pair)[0]] == group_of.get(_ids(pair)[1])
            for pair in pairs
        ),
    }


def shared(data: BilligerDataset) -> dict[str, dict[str, int]]:
    """Offers and products that two splits have in common."""
    splits = {"train": data.train, "valid": data.valid, "test": data.test}
    offers = {s: {offer for pair in rows for offer in _ids(pair)} for s, rows in splits.items()}
    products = {s: {p for pair in rows for p in pair.products} for s, rows in splits.items()}
    return {
        f"{a}, {b}": {
            "offers": len(offers[a] & offers[b]),
            "products": len(products[a] & products[b]),
        }
        for a, b in combinations(splits, 2)
    }


def rule(data: BilligerDataset) -> dict[str, float]:
    """The name similarity with the cutoff that is best on valid, scored on test."""
    cutoff = best_cutoff(name_scores(data.valid), _matches(data.valid))
    predicted, match = name_scores(data.test) >= cutoff, _matches(data.test)
    same_product = np.array([pair.products[0] == pair.products[1] for pair in data.test])
    return {
        "cutoff": cutoff,
        "test_f1": f1_score(predicted, match),
        "all_match_f1": f1_score(np.ones_like(match), match),
        "product_id_f1": f1_score(same_product, match),
    }


def aligned(german: BilligerDataset, english: BilligerDataset) -> bool:
    """Whether both have the same pairs, labels, brands and prices in the same order."""

    def facts(data: BilligerDataset) -> list[tuple[Any, ...]]:
        return [
            (
                *_ids(pair),
                pair.match,
                pair.products,
                pair.hard_negative,
                *(side[field] for side in (pair.left, pair.right) for field in ("brand", "price")),
            )
            for pair in (*data.train, *data.valid, *data.test)
        ]

    return facts(german) == facts(english)


def audit(data_dir: Path) -> dict[str, Any]:
    german: dict[Size, BilligerDataset] = {s: load_billiger(data_dir, "de", s) for s in SIZES}
    english: dict[Size, BilligerDataset] = {s: load_billiger(data_dir, "en", s) for s in SIZES}
    languages: dict[Language, BilligerDataset] = {"de": german["large"], "en": english["large"]}
    return {
        "splits": {
            **{f"train_{size}": count_labels(german[size].train) for size in SIZES},
            **{f"valid_{size}": count_labels(german[size].valid) for size in SIZES},
            "test": count_labels(german["large"].test),
        },
        "shared": shared(german["large"]),
        "aligned": all(aligned(german[size], english[size]) for size in SIZES),
        "rule": {language: rule(data) for language, data in languages.items()},
    }


def download(data_dir: Path) -> None:
    """Fetch what is missing and check every file."""
    for path in FILES:
        root, _, name = path.partition("/")
        # fetch() builds <url>/<commit>/<name> and stores <cache>/<commit>/<name>. The folder
        # "data" takes the place of the commit, which is part of the URL here.
        fetch(data_dir, name, url=SOURCE, commit=root, files={name: FILES[path]})


def render_report(results: dict[str, Any]) -> str:
    """Render the Markdown report from the results alone."""
    splits, rules = results["splits"], results["rule"]
    test = splits["test"]
    different = [
        name
        for name, found in splits.items()
        if tuple(found[k] for k in ("pairs", "offers", "products", "matches"))
        != SOURCE_COUNTS[name]
    ]
    lines = [
        "# Billiger.de Products, recommended setting: audit",
        "",
        "Generated by `examples/research/billiger_audit.py`. Do not edit by hand. The source",
        "states no licence, so this page has counts only. No model was called.",
        "",
        "80 % corner cases, Half-Seen test set, version 1.1. Counts are for the German files.",
        "German and English have the same pairs, labels, brands and prices in the same order: "
        f"{'yes' if results['aligned'] else 'NO'}.",
        "",
        "## Size",
        "",
        "Counts that differ from the statistics file of the source: "
        f"{', '.join(different) or 'none'}.",
        "",
        *markdown_table(
            ("Split", "Pairs", "Offers", "Products", "Matches", "Repeated pairs"),
            (
                (
                    name.replace("_", " "),
                    *(found[k] for k in ("pairs", "offers", "products", "matches")),
                    found["repeated_pairs"],
                )
                for name, found in splits.items()
            ),
        ),
        "",
        "Offers and products that two splits share, with the large sets:",
        "",
        *markdown_table(
            ("Splits", "Offers", "Products"),
            ((pair, n["offers"], n["products"]) for pair, n in results["shared"].items()),
        ),
        "",
        "## Train and test labels follow different rules",
        "",
        "In train and valid, a pair is a match exactly if both offers have the same product id. In",
        "test, labels were corrected by hand, for pairs where a GPT matcher disagreed with the",
        "label (`construction/README.md` of the source, step 4). So errors that this matcher",
        "shared with the labels were not looked for.",
        "",
        *markdown_table(
            ("Split", "Same product id", "of these non-match", "Match, other product id"),
            (
                (
                    name.replace("_", " "),
                    found["same_product"],
                    found["same_product_non_match"],
                    found["other_product_match"],
                )
                for name, found in splits.items()
            ),
        ),
        "",
        "Share of the test pairs with the same product id that are labelled as a non-match: "
        f"{percent(test['same_product_non_match'] / test['same_product'])} %. Test F1 of",
        f"the product ids themselves: {percent(rules['de']['product_id_f1'])}.",
        "",
        "## Labels that look doubtful",
        "",
        "Found by rule, so a hint and not a verdict. `Same name` compares lower case letters and",
        f"digits in any word order. `Unlike` is a name similarity below {LOW_SIMILARITY:.0f}.",
        "",
        *markdown_table(
            ("Split", "Same name, non-match", "Match, names unlike")
            + ("Non-match, but linked by other matches",),
            (
                (
                    name.replace("_", " "),
                    found["same_name_non_match"],
                    found["unlike_names_match"],
                    found["non_match_inside_cluster"],
                )
                for name, found in splits.items()
            ),
        ),
        "",
        "## One free rule and the published values",
        "",
        "Test F1 in percent. The rule calls a pair a match if the token sort ratio of the names",
        "reaches a cutoff, chosen on the large valid set. The published values are from",
        "`reports/final_results/summary.csv` of the source; the first five are trained on the",
        "large train set.",
        "",
        *markdown_table(
            ("Method", "German", "English"),
            (
                ("All pairs a match", *(percent(rules[x]["all_match_f1"]) for x in ("de", "en"))),
                ("Name similarity", *(percent(rules[x]["test_f1"]) for x in ("de", "en"))),
                *(
                    (f"{method} (published)", f"{german:.1f}", f"{english:.1f}")
                    for method, (german, english) in PUBLISHED.items()
                ),
            ),
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and audit Billiger.de Products.")
    parser.add_argument("--data-dir", type=Path, default=Path("tmp/billiger"))
    parser.add_argument(
        "--results-dir", type=Path, default=Path("examples/research/results/billiger")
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
    results = audit(args.data_dir / "data")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (args.results_dir / "report.md").write_text(render_report(results), encoding="utf-8")
    print(f"report is in {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
