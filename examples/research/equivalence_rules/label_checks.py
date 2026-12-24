"""What do the labels of the bundled datasets say about some details? Counts only.

For labelled pairs in which both records state a detail and the values differ, how often is the
pair labelled as a match? A high share means that the labels let this detail differ.

* Only train and validation pairs are read, never a test split. For the FEBRL people the
  held-out part of ``failure_map.py`` is left out.
* Details are found with simple word lists and patterns, so the counts are approximate. Nobody
  read the pairs. Pairs in the files were pre-selected by a filter of the dataset's authors.
* No record is printed or stored.

Usage: ``python examples/research/equivalence_rules/label_checks.py`` writes ``label_checks.json``.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable
from pathlib import Path

from rapidfuzz import fuzz

HERE = Path(__file__).parent
DATA = HERE.parents[2] / "src" / "langres" / "data" / "datasets"
SPLITS = HERE.parent / "results" / "failure_map" / "dev_splits.json"
Record = dict[str, str]
Detail = Callable[[Record], str]

COLOURS = "black white silver red blue green pink gray grey purple yellow orange brown gold beige"


def read(path: str) -> list[Record]:
    if "test" in path:
        raise RuntimeError(f"{path}: test pairs stay unread")
    with (DATA / path).open(encoding="utf-8", errors="replace", newline="") as fh:
        return [{k: (v or "").strip().lower() for k, v in r.items()} for r in csv.DictReader(fh)]


def venue_type(r: Record) -> str:
    """Conference or journal, only for venues whose name says so.

    SIGMOD Record counts as neither. In DBLP-Scholar, 19 papers of the SIGMOD conference carry
    it with the same year, so there it seems to name the conference and not a second version.
    """
    v = r["venue"]
    if "record" in v:
        return ""
    if re.search(r"\bconf|\bproc|symposium|management of data|^vldb\W*$|^sigmod\W*$", v):
        return "conference"
    if re.search(r"trans(actions)?\b|\bj\b|journal|\btods\b", v):
        return "journal"
    return "conference" if "very large data" in v else ""


def year(r: Record) -> str:
    found = re.search(r"\b(19|20)\d\d\b", r["year"])
    return found[0] if found else ""


def words(pattern: str, field: str) -> Detail:
    """All matches of a pattern in a field, as one sorted value; empty if there are none."""
    regex = re.compile(pattern)
    return lambda r: " ".join(
        sorted({m.group(0).replace(" ", "") for m in regex.finditer(r[field])})
    )


def one_year_apart(a: Record, b: Record) -> bool:
    x, y = year(a), year(b)
    return same_title(a, b) and bool(x and y) and abs(int(x) - int(y)) == 1


def same_title(a: Record, b: Record) -> bool:
    return fuzz.ratio(a["title"], b["title"]) >= 95


COLOUR = r"\b(" + "|".join(COLOURS.split()) + r")\b"
CAPACITY = r"\b\d+(\.\d+)? ?(gb|tb|mb)\b"
VERSION = r"\b\d+\.\d+\b"
#: name -> (dataset, detail, condition on the pair)
CHECKS: dict[str, tuple[str, Detail, Callable[[Record, Record], bool]]] = {
    "DBLP-ACM: conference against journal": ("dblp_acm", venue_type, same_title),
    "DBLP-ACM: another year": ("dblp_acm", year, same_title),
    "DBLP-Scholar: conference against journal": ("dblp_scholar", venue_type, same_title),
    "DBLP-Scholar: another year": ("dblp_scholar", year, same_title),
    "DBLP-ACM: exactly one year apart": ("dblp_acm", year, one_year_apart),
    "DBLP-Scholar: exactly one year apart": ("dblp_scholar", year, one_year_apart),
    "Abt-Buy: another colour": ("abt_buy", words(COLOUR, "name"), lambda a, b: True),
    "Walmart-Amazon: another colour": ("walmart_amazon", words(COLOUR, "title"), lambda a, b: True),
    "Walmart-Amazon: another capacity": (
        "walmart_amazon",
        words(CAPACITY, "title"),
        lambda a, b: True,
    ),
    "Amazon-Google: another version number": (
        "amazon_google",
        words(VERSION, "title"),
        lambda a, b: True,
    ),
}
PRODUCTS = {"abt_buy", "walmart_amazon", "amazon_google"}
PEOPLE = {
    "given_name": "first name",
    "surname": "surname",
    "address_1": "street",
    "suburb": "suburb",
    "date_of_birth": "date of birth",
    "soc_sec_id": "identity number",
}


def main() -> None:
    out: dict[str, dict[str, int | str]] = {}
    for name, (dataset, detail, condition) in CHECKS.items():
        a = {r["id"]: r for r in read(f"{dataset}/tableA.csv")}
        b = {r["id"]: r for r in read(f"{dataset}/tableB.csv")}
        pairs = [
            (a[p["ltable_id"]], b[p["rtable_id"]], p["label"] == "1")
            for part in ("train", "valid")
            for p in read(f"{dataset}/{part}.csv")
        ]
        pairs = [p for p in pairs if condition(p[0], p[1]) and detail(p[0]) and detail(p[1])]
        # Titles can name several values, so "differ" means that no value is shared.
        differ = [p for p in pairs if not set(detail(p[0]).split()) & set(detail(p[1]).split())]
        out[name] = {
            "condition": "none" if dataset in PRODUCTS else "titles at least 95% alike",
            "both_state_it": len(pairs),
            "differ": len(differ),
            "differ_and_labelled_match": sum(p[2] for p in differ),
            "matches_that_state_it": sum(p[2] for p in pairs),
        }
    held_out = set(json.loads(SPLITS.read_text())["febrl_person"]["ids"]["held_out"])
    left = {r["rec_id"]: r for r in read("febrl_person/person_a.csv")}
    right = {r["rec_id"]: r for r in read("febrl_person/person_b.csv")}
    links = [(p["id_a"], p["id_b"]) for p in read("febrl_person/person_perfectMapping.csv")]
    kept = [(left[i], right[j]) for i, j in links if i not in held_out and f"a{i}" not in held_out]
    for field, label in PEOPLE.items():
        stated = [(x[field], y[field]) for x, y in kept if x[field] and y[field]]
        out[f"FEBRL people: {label}"] = {
            "condition": "true matches only; differ = less than 50% alike",
            "both_state_it": len(stated),
            "differ": sum(fuzz.ratio(x, y) < 50 for x, y in stated),
        }
    (HERE / "label_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, row in out.items():
        print(name, row)


if __name__ == "__main__":
    main()
