"""Reproduce *Growing Clusters Lower the Bar* (arXiv 2611.22485) from its archive, at $0.

No model is called. The authors' files are downloaded from one pinned commit, checked
against the hashes in ``FILES`` and kept in a gitignored cache. Then:

1. the paper's online linker runs on langres' stream, taking the matcher's scores from
   the archive, and every decision is compared with the archived one;
2. the paper's prompts are rebuilt and compared with the archived ones;
3. the false-match rate, recall, AUC and online-linking tables are recomputed with
   ``langres.metrics``;
4. two $0 baselines are scored on the same stream, and the cost of a follow-up run is
   estimated.

Every compared value is ``verified``, ``ambiguous``, ``mismatch`` or ``skipped``. The
number in each status is fixed in ``EXPECTED``; any other outcome exits with status 1.
``ambiguous`` is a join between entities whose archived scores are equal after the
authors' rounding to four decimals: the archive cannot say which scored higher, so the
replay follows the archived choice. A mismatch is reported by row number and hashes,
never by record text.

Usage::

    uv run python examples/research/profile_accretion_replication.py
    uv run python examples/research/profile_accretion_replication.py --report-only

The $0 baselines below were fixed before any of them was run on this data:

* ``always-new``: every record starts a new entity.
* ``string``: ``StringComparator.from_schema`` with its defaults over the two parts the
  record format declares (name, location), scored by ``WeightedAverageMatcher``. A
  record joins the best-scoring entity at or above 0.7, ties to the earliest entity,
  otherwise it starts a new one. Every entity of the block is a candidate.
* It runs once per entity view and once per set of searchable records. ``anchor``
  compares with the first member, ``pairmax`` takes the best member, ``profile`` takes
  the best value per field over the members. With only founding records searchable, each
  entity has one record, so the three views are the same by construction.
* Development and held-out blocks come from ``langres.data.profile_accretion.block_split``.
"""

from __future__ import annotations

import argparse
import ast
import csv
import functools
import hashlib
import http.client
import json
import math
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from langres.clients.openrouter import PRICES_PER_1M
from langres.core.comparators import StringComparator
from langres.core.feature import ComparisonLevel, ComparisonVector
from langres.core.matchers.weighted_average import WeightedAverageMatcher
from langres.core.models import PairwiseJudgement
from langres.data.profile_accretion import (
    MAX_SHOWN_MEMBERS,
    SYSTEM_PROMPT,
    StreamBlock,
    StreamScore,
    block_split,
    load_blocks,
    render_user_prompt,
    run_stream,
    score_stream,
)
from langres.metrics.metrics import classify_pairs, roc_auc_score

View = Literal["anchor", "pairmax", "profile"]
Searchable = Literal["founders", "all"]

SOURCE_COMMIT = "55c4fcd890cb1c5f5d3d4dd6d90d9007edf7727d"
SOURCE_URL = "https://raw.githubusercontent.com/xuemian168/profile-accretion"
DOWNLOAD_ATTEMPTS = 3

#: Archive name -> name printed in the paper, in the order of its tables.
MODELS = {
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
    "Qwen2.5-14B-Instruct": "Qwen2.5-14B",
    "Qwen2.5-32B-Instruct": "Qwen2.5-32B",
    "Qwen3-32B": "Qwen3-32B",
    "OLMo-2-0325-32B-Instruct": "OLMo-2-32B",
    "Mistral-Small-24B-Instruct-2501": "Mistral-24B",
}
VIEWS: tuple[View, ...] = ("anchor", "pairmax", "profile")
SEARCHABLE: tuple[Searchable, ...] = ("founders", "all")
MEMBER_COUNTS = (1, 2, 4, 8, 16)

#: Path in the source repository -> SHA-256 at ``SOURCE_COMMIT``.
FILES = {
    "data/raw/blocks_e2e.json": "1f007995f12dfef3ab018d77d435bb097c93308a3ca6eb1bffe90a8712811ac2",
    "data/raw/items_all.json": "38cdaf67e8848adbcb264dc4a7455377f030dc0d0c56934976aa81ac03eb6c96",
    "data/raw/closed/prompts.jsonl": "88cb1c1cf24e66de0d0bcd283261833a5b0206d9539d918b0592a86c6b7f261d",
    "data/derived/e2e.csv": "1220678a9bb04aa43bbe1ad9e4277927a61fc2081ef00b19e32ee98fe09d46a4",
    "data/derived/accretion_curves.csv": "7526c88d7bf56b6438215c2f2c1e74a6c7073c8ae3945a8dcb87c2ee7a26cc39",
    "experiments/e2e_link.py": "8c44565eb8a41e36e9c149d088fe76540c07812bcd8a71a390fc0b9c1836d6df",
    "generated/tab_main.tex": "e948c26a55dc82407d07822b16b92067f5524c00f0eeb47dc1c5b0baaae919aa",
    "generated/tab_snow_e2e.tex": "916140ed68193f47223c492963b3a19debbbc1a614daef614ed7b142039544d1",
    "generated/supp_bcubed.tex": "3ad1a6fa1b8aba9f1d8122866c7993fc443ab003271c1b1869bb21beca150cfd",
    "data/raw/e2e_Qwen2.5-7B-Instruct.jsonl": "41e73f3a6eaf077a25c507dee24a58295b1d26c0034bf5c92d525aee825f1679",
    "data/raw/e2e_Qwen2.5-14B-Instruct.jsonl": "4e3d4fa409e55451f6cbef390aabdf723bb98a0a8c689c98183d87548ee0ee41",
    "data/raw/e2e_Qwen2.5-32B-Instruct.jsonl": "c60f68d331fa07b6d354c61700d69b7c3f91b211ec00d168d49241aee99fc875",
    "data/raw/e2e_Qwen3-32B.jsonl": "0d4be1bebe9dd6fba1126839122a6bd7b4530cadd9ae800ab50d1b1fa0ac2483",
    "data/raw/e2e_OLMo-2-0325-32B-Instruct.jsonl": "64306e312af14339b434fb3bacaacfaa780079c0d5b63518c8a294c9cbdade3f",
    "data/raw/e2e_Mistral-Small-24B-Instruct-2501.jsonl": "6e1723234ef2b2d4d3eb228ad9adf074181ee4ebbbf712bfb854f1eb168bc4b6",
    "data/raw/scores_Qwen2.5-7B-Instruct.jsonl": "c6c5b3597cbd47cb215b0ec83e2682155c47b622068fbada984ff775776011e9",
    "data/raw/scores_Qwen2.5-14B-Instruct.jsonl": "b39fffbb176f846b4a5d81735448a6de8e24d45ac6893fdd1fc1039fd11dedba",
    "data/raw/scores_Qwen2.5-32B-Instruct.jsonl": "cd68a30bb73a784999df8a0d234bdc879d28c13d46e9084446f3fee8daacb623",
    "data/raw/scores_Qwen3-32B.jsonl": "19d1326d258e558b5a2585b20868772b8cb467802580e5e3b85f5ab867cb3186",
    "data/raw/scores_OLMo-2-0325-32B-Instruct.jsonl": "9391881ce3d404248a202ec93721bc31028ac704cf31f70d3fc706e239c8e8ec",
    "data/raw/scores_Mistral-Small-24B-Instruct-2501.jsonl": "e37f59bbecc634476fb7cb6f5e568a1b0037a97cfbf739b81aff728e3578d83e",
}

#: Check -> how many values must end in each status. Any difference fails the run.
EXPECTED = {
    "online decisions": {"verified": 45_944, "ambiguous": 352},
    "online tables (e2e.csv)": {"verified": 90},
    "online P/R/F1 as printed (tab_snow_e2e)": {"verified": 54, "skipped": 24},
    "online BCubed as printed (supp_bcubed)": {"verified": 54, "skipped": 18},
    "user prompts": {"verified": 1_112},
    "system prompt and member cap": {"verified": 2},
    "FMR, recall, AUC (accretion_curves.csv)": {"verified": 90},
    "FMR, recall, AUC as printed (tab_main)": {"verified": 36, "skipped": 42},
}

SKIP_REASONS = {
    "online P/R/F1 as printed (tab_snow_e2e)": "contamination columns, not in scope",
    "online BCubed as printed (supp_bcubed)": "cross-validated operating point, not in scope",
    "FMR, recall, AUC as printed (tab_main)": (
        "pairwise-OR, distinct-name, P(YES) > 0.99 and cross-validated columns, not in scope"
    ),
}


class ReplicationError(RuntimeError):
    """The archive is unavailable, altered or incomplete."""


# --- Download ---------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(
    cache_dir: Path,
    name: str,
    *,
    url: str = SOURCE_URL,
    commit: str = SOURCE_COMMIT,
    files: Mapping[str, str] = FILES,
) -> Path:
    """Return the cached copy of one source file, downloading it if needed.

    Files are fetched one by one to paths fixed in ``files`` (path -> SHA-256), so there
    is no archive to unpack. The hash is checked on every use and before anything is
    written. The defaults are this paper's; other scripts pass their own source.
    """
    target = cache_dir / commit / name
    if target.exists():
        data = target.read_bytes()
        source = f"{target} (delete it to download it again)"
    else:
        source = f"{url}/{commit}/{name}"
        data = _download(source)
    if _sha256(data) != files[name]:
        raise ReplicationError(
            f"checksum mismatch for {source}: expected {files[name]}, got {_sha256(data)}"
        )
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        partial.write_bytes(data)
        partial.replace(target)
    return target


def _download(url: str) -> bytes:
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
                return bytes(response.read())
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            if attempt == DOWNLOAD_ATTEMPTS:
                raise ReplicationError(
                    f"could not download {url} in {attempt} attempts: {error}"
                ) from error
    raise AssertionError("unreachable")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


# --- Status bookkeeping -----------------------------------------------------------


class Check:
    """Counts the outcome of one group of comparisons and where it went wrong."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.counts: Counter[str] = Counter()
        self.mismatches: list[str] = []

    def compare(self, where: str, expected: object, actual: object) -> None:
        """Record ``verified`` or ``mismatch``, describing values only by hash."""
        if expected == actual:
            self.counts["verified"] += 1
        else:
            self.mismatch(f"{where}: {_digest(expected)} != {_digest(actual)}")

    def mismatch(self, where: str) -> None:
        self.counts["mismatch"] += 1
        self.mismatches.append(where)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            **{s: self.counts[s] for s in ("verified", "ambiguous", "mismatch", "skipped")},
            "mismatches": self.mismatches,
        }


def _digest(value: object) -> str:
    return _sha256(repr(value).encode())[:12]


def unexpected(checks: Sequence[dict[str, Any]]) -> list[str]:
    """Describe every check whose counts differ from ``EXPECTED``."""
    found = {
        check["name"]: {k: v for k, v in check.items() if v and k in STATUSES} for check in checks
    }
    return [
        f"{name}: expected {EXPECTED.get(name)}, got {found.get(name)}"
        for name in sorted(EXPECTED.keys() | found.keys())
        if EXPECTED.get(name) != found.get(name)
    ]


STATUSES = ("verified", "ambiguous", "mismatch", "skipped")


# --- 1. Online linking replayed from archived scores --------------------------------


@functools.lru_cache(maxsize=None)
def _trigrams(text: str) -> tuple[Counter[str], float]:
    padded = f" {text.split(' | ')[0]} "
    grams = Counter(padded[i : i + 3] for i in range(len(padded) - 2))
    return grams, math.sqrt(sum(n * n for n in grams.values()))


@functools.lru_cache(maxsize=None)
def name_similarity(left: str, right: str) -> float:
    """Cosine similarity of the character trigrams of two record names."""
    (left_grams, left_norm), (right_grams, right_norm) = _trigrams(left), _trigrams(right)
    shared = sum(n * right_grams.get(gram, 0) for gram, n in left_grams.items())
    return shared / (left_norm * right_norm + 1e-9)


class ReplayLinker:
    """The paper's online linker, with the matcher's scores read from the archive.

    Candidates are the three entities with the most similar member name, at cosine 0.3
    or more. The record joins the best-scoring one if its score is strictly above 0.5.
    """

    def __init__(self, rows: Sequence[dict[str, Any]], where: str, check: Check) -> None:
        self.rows = iter(rows)
        self.where = where
        self.check = check
        self.clusters: list[list[str]] = []
        self.candidate_sizes: list[int] = []

    def __call__(self, text: str) -> int:
        row = next(self.rows)
        ranked = sorted(
            (
                (max(name_similarity(text, member) for member in members), number)
                for number, members in enumerate(self.clusters)
            ),
            reverse=True,
        )
        candidates = [number for similarity, number in ranked[:3] if similarity >= 0.3]
        self.candidate_sizes += [len(self.clusters[number]) for number in candidates]
        scores = {int(number): score for number, score in row["cand_scores"].items()}

        chosen, status, reason = len(self.clusters), "verified", ""
        if set(candidates) != set(scores):
            reason = "candidates without an archived score, or the reverse"
        elif round(row["p_best"], 4) != max(scores.values(), default=0.0):
            reason = "best score differs from the candidate scores"
        elif row["p_best"] > 0.5:
            tied = [n for n in candidates if scores[n] == max(scores.values())]
            chosen = tied[0]
            if len(tied) > 1 and row["cluster"] in tied:
                chosen, status = row["cluster"], "ambiguous"
        if not reason and chosen != row["cluster"]:
            reason = f"chose cluster {chosen}, archive has {row['cluster']}"
        joined = chosen < len(self.clusters)
        state = (joined, len(self.clusters[chosen]) if joined else 0, len(candidates))
        archived_state = (row["joined"], row["size_before"], row["n_cand"])
        if not reason and state != archived_state:
            reason = f"joined, size_before, n_cand are {state}, archive has {archived_state}"

        if reason:
            self.check.mismatch(f"{self.where} record {row['i']}: {reason}")
        else:
            self.check.counts[status] += 1
        if chosen == len(self.clusters):
            self.clusters.append([])
        self.clusters[chosen].append(text)
        return chosen


def replay_view(
    blocks: Sequence[StreamBlock], rows: Sequence[dict[str, Any]], where: str, check: Check
) -> tuple[StreamScore, list[int]]:
    """Replay one model and entity view.

    Returns:
        The stream score, and the size of every entity the matcher was asked about.
    """
    by_block: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_block[row["block"]].append(row)
    for number, block in enumerate(blocks):
        found = [(row["i"], row["siren"]) for row in by_block[block.name]]
        if found != [(i, record.entity) for i, record in enumerate(block.records)]:
            raise ReplicationError(f"{where} block {number}: archived rows do not match the block")
    if len(rows) != sum(len(block.records) for block in blocks):
        raise ReplicationError(f"{where}: archived rows for unknown blocks")

    linkers: list[ReplayLinker] = []

    def make_linker() -> ReplayLinker:
        number = len(linkers)
        linkers.append(
            ReplayLinker(by_block[blocks[number].name], f"{where} block {number}", check)
        )
        return linkers[-1]

    score = score_stream(blocks, run_stream(blocks, make_linker))
    return score, [size for linker in linkers for size in linker.candidate_sizes]


# --- 2. Prompts -------------------------------------------------------------------


def check_prompts(
    items: Sequence[dict[str, Any]], archived: Sequence[dict[str, Any]], check: Check
) -> None:
    """Rebuild every archived user prompt; profile prompts start from the source items."""
    by_entity = {item["siren"]: item for item in items}
    for number, row in enumerate(archived):
        members, record = row["members"], row["query"]
        if row["kind"] == "set":
            item = by_entity[row["siren"]]
            members, record = item["members"][: row["k"]], item["queries"][row["q"]]["text"]
        check.compare(f"prompt row {number}", row["prompt"], render_user_prompt(members, record))


def source_constants(source: str) -> dict[str, Any]:
    """Read the literal module constants of a Python file without running it."""
    constants = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return constants


# --- 3. Controlled profiles: 1 to 16 members ----------------------------------------


def accretion_metrics(rows: Sequence[dict[str, Any]], members: int) -> dict[str, float]:
    """False-match rate, recall and AUC of one model at one profile size.

    Each trial is one entity and one query. Trials are keyed by both, so two trials that
    show the same text stay two trials.
    """
    kind, position = ("single", 0) if members == 1 else ("set", members)
    trials = [row for row in rows if (row["kind"], row["x"]) == (kind, position)]
    judgements = [
        PairwiseJudgement(
            left_id=row["siren"],
            right_id=f"{row['siren']}|{row['q']}",
            decision=row["p_yes"] > 0.5,
            score=row["p_yes"],
            score_type="prob_llm",
            decision_step="archived",
            provenance={},
        )
        for row in trials
    ]
    is_match = [row["q"] == "pos" for row in trials]
    gold = {
        frozenset({j.left_id, j.right_id})
        for j, match in zip(judgements, is_match, strict=True)
        if match
    }
    if (len(gold), len({j.right_id for j in judgements}), len(trials)) != (266, 798, 798):
        raise ReplicationError(f"expected 798 distinct trials at {members} members")
    counts = classify_pairs(judgements, gold, threshold=0.5)
    return {
        "fmr": counts.fp / (len(trials) - len(gold)),
        "recall": counts.recall,
        "auc": roc_auc_score(is_match, [row["p_yes"] for row in trials]),
    }


# --- Published tables ---------------------------------------------------------------


def read_csv(path: Path, *keys: str) -> dict[tuple[str, ...], dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as lines:
        return {tuple(row[key] for key in keys): row for row in csv.DictReader(lines)}


def read_tex(path: Path) -> list[list[str]]:
    """Cells of a generated LaTeX table body, one list per row."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [[cell.strip() for cell in line.removesuffix(r"\\").split("&")] for line in lines]


def check_exact(check: Check, where: str, published: dict[str, str], ours: dict[str, Any]) -> None:
    """Compare with an unrounded published row; 1e-9 allows for summation order."""
    for column, value in ours.items():
        if math.isclose(float(published[column]), value, rel_tol=1e-9):
            check.counts["verified"] += 1
        else:
            check.mismatch(f"{where} {column}: published {published[column]}, got {value}")


def check_printed(check: Check, where: str, published: Sequence[str], ours: Sequence[str]) -> None:
    for column, (theirs, value) in enumerate(zip(published, ours, strict=True)):
        if theirs == value:
            check.counts["verified"] += 1
        else:
            check.mismatch(f"{where} value {column}: printed {theirs}, got {value}")


def percent(value: float) -> str:
    return f"{100 * value:.1f}"


def prf(metrics: dict[str, float]) -> list[float]:
    return [metrics["precision"], metrics["recall"], metrics["f1"]]


# --- 4. The $0 baselines -------------------------------------------------------------

BASELINE_THRESHOLD = 0.7


class SupplierText(BaseModel):
    """A ``NAME | LOCATION`` record split into its two declared parts."""

    model_config = ConfigDict(hide_input_in_errors=True)

    name: str = Field(repr=False)
    location: str = Field(repr=False)


COMPARATOR: StringComparator[SupplierText] = StringComparator.from_schema(SupplierText)
MATCHER: WeightedAverageMatcher[SupplierText] = WeightedAverageMatcher(COMPARATOR.feature_specs)


class AlwaysNew:
    """Every record starts a new entity."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, text: str) -> int:
        self.count += 1
        return self.count - 1


class StringLinker:
    """Link one block with the free string scorer, under the fixed rule above."""

    def __init__(self, view: View, searchable: Searchable) -> None:
        self.view = view
        self.searchable = searchable
        self.clusters: list[list[SupplierText]] = []

    def __call__(self, text: str) -> int:
        name, _, location = text.partition(" | ")
        record = SupplierText(name=name, location=location)
        scores = [self._score(members, record) for members in self.clusters]
        best = max(scores, default=0.0)
        if best >= BASELINE_THRESHOLD:
            chosen = scores.index(best)  # the earliest of equal scores
            if self.searchable == "all":
                self.clusters[chosen].append(record)
            return chosen
        self.clusters.append([record])
        return len(self.clusters) - 1

    def _score(self, members: list[SupplierText], record: SupplierText) -> float:
        if self.view == "anchor":
            return MATCHER.score(COMPARATOR.compare(members[0], record))
        vectors = [COMPARATOR.compare(member, record) for member in members]
        if self.view == "pairmax":
            return max(MATCHER.score(vector) for vector in vectors)
        best: dict[str, float] = {}
        for vector in vectors:
            for field, similarity in vector.similarities.items():
                best[field] = max(best.get(field, 0.0), similarity)
        levels = {
            spec.name: ComparisonLevel.PRESENT if spec.name in best else ComparisonLevel.MISSING
            for spec in COMPARATOR.feature_specs
        }
        return MATCHER.score(ComparisonVector(levels=levels, similarities=best))


def baseline_rows(blocks: Sequence[StreamBlock]) -> list[dict[str, Any]]:
    """Score every baseline on the development and the held-out blocks."""
    linkers: list[tuple[str, str, Any]] = [("always-new", "-", AlwaysNew)]
    for searchable in SEARCHABLE:
        for view in VIEWS:
            linkers.append(
                (f"string/{view}", searchable, functools.partial(StringLinker, view, searchable))
            )
    rows = []
    for split in ("dev", "heldout"):
        part = [block for block in blocks if block_split(block) == split]
        for name, scope, make_linker in linkers:
            score = score_stream(part, run_stream(part, make_linker))
            rows.append(
                {
                    "split": split,
                    "blocks": len(part),
                    "linker": name,
                    "searchable": scope,
                    "false_merges": score.false_merges,
                    "missed_links": score.missed_links,
                    **score.model_dump(exclude={"bcubed", "pairwise"}),
                    # Set order changes the last digits of a sum; keep the file stable.
                    "bcubed": {k: round(v, 6) for k, v in score.bcubed.items()},
                    "pairwise": {k: round(v, 6) for k, v in score.pairwise.items()},
                }
            )
    return rows


# --- 5. What the next step would cost -------------------------------------------------


def estimate_cost(
    candidate_sizes: dict[str, list[list[int]]], tokens: dict[int, float]
) -> list[dict[str, Any]]:
    """Estimate one pass of each entity view, without calling a model.

    Args:
        candidate_sizes: For each view, one list per model with the size of every entity
            the matcher was asked about in the replay.
        tokens: Mean prompt tokens by number of members shown, from the archive.

    Returns:
        Calls and input tokens per view, averaged over the models. A merged golden record
        is priced like ``anchor``: one record shown per candidate.
    """
    rows = []
    for view in (*VIEWS, "golden record"):
        runs = candidate_sizes["anchor" if view == "golden record" else view]
        shown = [min(size, MAX_SHOWN_MEMBERS) for run in runs for size in run]
        if view == "pairmax":
            calls = sum(shown)
            total = calls * tokens[1]
        else:
            calls = len(shown)
            total = sum(_interpolate(tokens, size if view == "profile" else 1) for size in shown)
        rows.append(
            {
                "view": view,
                "calls": round(calls / len(runs)),
                "input_tokens": round(total / len(runs)),
            }
        )
    return rows


def _interpolate(tokens: dict[int, float], size: int) -> float:
    low = max(k for k in tokens if k <= size)
    if low == size:
        return tokens[low]
    high = min(k for k in tokens if k > size)
    return tokens[low] + (tokens[high] - tokens[low]) * (size - low) / (high - low)


# --- Run and report --------------------------------------------------------------------


def run(cache_dir: Path) -> dict[str, Any]:
    """Run every check and baseline; the result holds no record text."""
    paths = {name: fetch(cache_dir, name) for name in FILES}
    checks = {name: Check(name) for name in EXPECTED}
    blocks = load_blocks(paths["data/raw/blocks_e2e.json"])

    online_csv = read_csv(paths["data/derived/e2e.csv"], "model", "rep")
    online_tex = read_tex(paths["generated/tab_snow_e2e.tex"])
    bcubed_tex = read_tex(paths["generated/supp_bcubed.tex"])
    curves_csv = read_csv(paths["data/derived/accretion_curves.csv"], "model", "k")
    main_tex = read_tex(paths["generated/tab_main.tex"])
    if [row[0] for row in online_tex] != list(MODELS.values()) or [
        row[0] for row in main_tex
    ] != list(MODELS.values()):
        raise ReplicationError("the published tables list other models than expected")

    candidate_sizes: dict[str, list[list[int]]] = {view: [] for view in VIEWS}
    token_sums: dict[int, list[int]] = {k: [] for k in MEMBER_COUNTS}
    for number, model in enumerate(MODELS):
        archived = read_jsonl(paths[f"data/raw/e2e_{model}.jsonl"])
        printed = [value.strip() for cell in online_tex[number][5:] for value in cell.split("/")]
        checks["online P/R/F1 as printed (tab_snow_e2e)"].counts["skipped"] += 4
        ours: list[str] = []
        for position, view in enumerate(VIEWS):
            where = f"{model} {view}"
            rows = [row for row in archived if row["rep"] == view]
            score, sizes = replay_view(blocks, rows, where, checks["online decisions"])
            candidate_sizes[view].append(sizes)
            pairwise = prf(score.pairwise)
            ours += [f"{value:.2f}" for value in pairwise]
            check_exact(
                checks["online tables (e2e.csv)"],
                where,
                online_csv[model, view],
                {
                    **dict(zip(("precision", "recall", "f1"), pairwise, strict=True)),
                    "clusters": score.clusters,
                    "mixed": score.mixed_clusters,
                },
            )
            check_printed(
                checks["online BCubed as printed (supp_bcubed)"],
                where,
                bcubed_tex[4 * number + position][2:],
                [percent(value) for value in prf(score.bcubed)],
            )
        check_printed(checks["online P/R/F1 as printed (tab_snow_e2e)"], model, printed, ours)
        checks["online BCubed as printed (supp_bcubed)"].counts["skipped"] += 3

        scored = read_jsonl(paths[f"data/raw/scores_{model}.jsonl"])
        curve = {k: accretion_metrics(scored, k) for k in MEMBER_COUNTS}
        for k, metrics in curve.items():
            check_exact(
                checks["FMR, recall, AUC (accretion_curves.csv)"],
                f"{model} {k} members",
                curves_csv[model, str(k)],
                metrics,
            )
            kind = "single" if k == 1 else "set"
            token_sums[k] += [
                row["ntok"] for row in scored if row["kind"] == kind and (k == 1 or row["x"] == k)
            ]
        cells = main_tex[number]
        checks["FMR, recall, AUC as printed (tab_main)"].counts["skipped"] += 7
        check_printed(
            checks["FMR, recall, AUC as printed (tab_main)"],
            model,
            [cells[1], cells[2], cells[5], cells[6], cells[7], cells[8]],
            [
                *(percent(curve[k]["fmr"]) for k in (1, 16)),
                *(percent(curve[k]["recall"]) for k in (1, 16)),
                *(f"{curve[k]['auc']:.2f}" for k in (1, 16)),
            ],
        )

    check_prompts(
        json.loads(paths["data/raw/items_all.json"].read_text(encoding="utf-8")),
        read_jsonl(paths["data/raw/closed/prompts.jsonl"]),
        checks["user prompts"],
    )
    constants = source_constants(paths["experiments/e2e_link.py"].read_text(encoding="utf-8"))
    fixed = checks["system prompt and member cap"]
    fixed.compare("system prompt", constants["SYS"], SYSTEM_PROMPT)
    fixed.compare("member cap", constants["MAXM"], MAX_SHOWN_MEMBERS)

    tokens = {k: sum(values) / len(values) for k, values in token_sums.items()}
    return {
        "source_commit": SOURCE_COMMIT,
        "blocks": len(blocks),
        "records": sum(len(block.records) for block in blocks),
        "checks": [check.as_dict() for check in checks.values()],
        "baselines": baseline_rows(blocks),
        "cost_estimate": estimate_cost(candidate_sizes, tokens),
        "prices_per_1m_input": {model: PRICES_PER_1M[model][0] for model in PRICED_MODELS},
    }


PRICED_MODELS = (
    "openrouter/openai/gpt-4o-mini-2024-07-18",
    "openrouter/openai/gpt-4o-2024-08-06",
)


def render_report(results: dict[str, Any]) -> str:
    """Render the Markdown report from the results file alone."""
    lines = [
        "# Profile accretion: reproduction and $0 baselines",
        "",
        "Generated by `examples/research/profile_accretion_replication.py` from `results.json`.",
        "Do not edit by hand.",
        "",
        "Source: Han, Xu & Tian, arXiv 2611.22485, `xuemian168/profile-accretion` at",
        f"`{results['source_commit'][:7]}` (code MIT, model outputs CC BY 4.0). No model was called.",
        "",
        "## Published values",
        "",
        "| Check | Verified | Ambiguous | Mismatch | Skipped | Why skipped |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for check in results["checks"]:
        counts = " | ".join(f"{check[status]:,}" for status in STATUSES)
        lines.append(f"| {check['name']} | {counts} | {SKIP_REASONS.get(check['name'], '')} |")
    problems = [problem for check in results["checks"] for problem in check["mismatches"]]
    if problems:
        lines += ["", *(f"- Mismatch: {problem}" for problem in problems[:50])]
    lines += [
        "",
        "Ambiguous: the archive rounds candidate scores to four decimals. Where the best two are",
        "equal after rounding, the replay follows the archived choice, so these decisions are not",
        "independent evidence.",
        "",
        "What this does not show: the matcher's scores are the authors', so nothing here tests a",
        "model. Only the controlled prompts sent to the closed models were archived; the online",
        "prompts were not, so their wording is checked through those and the shared constants.",
        "",
        "## $0 baselines",
        "",
        f"{results['blocks']} blocks, {results['records']:,} records, each block starting empty. The",
        "block split and the rule (threshold 0.7) were committed before the first run.",
        "",
        "`founders`: only the first record of each entity can be found again. `all`: every linked",
        "record can. With `founders` the three views are the same by construction. Today's",
        "`ERModel.assign` searches only records known beforehand, so from an empty start it equals",
        "`always-new` and is not run.",
        "",
        "| Blocks | Linker | Searchable | False merges | of which first records | Missed links "
        "| BCubed P / R / F1 | Pairwise P / R / F1 |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for row in results["baselines"]:
        scores = " | ".join(
            " / ".join(percent(value) for value in prf(row[key])) for key in ("bcubed", "pairwise")
        )
        lines.append(
            f"| {row['split']} ({row['blocks']}) | {row['linker']} | {row['searchable']} "
            f"| {row['false_merges']} of {row['first']['arrivals'] + row['repeat']['arrivals']} "
            f"| {row['first']['false_merges']} of {row['first']['arrivals']} "
            f"| {row['missed_links']} of {row['repeat']['arrivals']} | {scores} |"
        )
    prices = results["prices_per_1m_input"]
    names = [model.rsplit("/", 1)[1] for model in prices]
    lines += [
        "",
        "## Estimated cost of comparing a merged golden record (not run)",
        "",
        "One pass over all blocks per view. Calls are the average of the six replayed models;",
        "tokens are the archive's own prompt lengths under those models' tokenizers. Input tokens",
        "only: the answer is one word. A new model would make other decisions and so other calls.",
        "",
        "| View | Calls | Input tokens | " + " | ".join(names) + " |",
        "|---|---:|---:|" + "---:|" * len(names),
    ]
    estimate = results["cost_estimate"]
    total = {
        "view": "**all four**",
        "calls": sum(row["calls"] for row in estimate),
        "input_tokens": sum(row["input_tokens"] for row in estimate),
    }
    for row in [*estimate, total]:
        costs = " | ".join(f"${row['input_tokens'] * p / 1e6:.2f}" for p in prices.values())
        lines.append(f"| {row['view']} | {row['calls']:,} | {row['input_tokens']:,} | {costs} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce arXiv 2611.22485 at $0.")
    parser.add_argument("--cache-dir", type=Path, default=Path("tmp/profile_accretion"))
    parser.add_argument(
        "--results-dir", type=Path, default=Path("examples/research/results/profile_accretion")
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
            results = run(args.cache_dir)
        except ReplicationError as error:
            print(f"FAILED: {error}", file=sys.stderr)
            return 1
        args.results_dir.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    report = render_report(results)
    (args.results_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    failures = unexpected(results["checks"])
    for failure in failures:
        print(f"FAILED: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
