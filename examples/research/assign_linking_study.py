"""Which one-at-a-time linking rule should ``assign`` use? Development blocks only, $0.

Uses the incremental-linking stream of ``langres.data.profile_accretion``. No model is
called: string scores are computed here, LLM scores come from the paper's archive.
Held-out blocks are dropped when the data is loaded. The only way to score them is
``--confirm-heldout``, which runs the settings and the success rule frozen in
``CANDIDATE``, ``CANDIDATE_WITH_REVIEW`` and ``confirm``. It is meant to be run once.

Four parts:

1. ``diagnosis``: every development arrival is judged against the *true* clusters of the
   records before it, so one mistake cannot cause the next. Each error is put down to the
   record view, the threshold or the score.
2. ``linkers``: scorers and linking rules run on the real stream, where mistakes do
   compound. Settings are chosen by cross-validation over blocks: for each fold, the
   setting with the fewest missed links among those within a false-merge limit on the
   other folds.
3. ``review``: the same with a third outcome, "unsure".
4. ``crossed``: string and archived LLM scores under the same rules, from the same
   archived cluster states and candidates. One decision at a time: the archive has no
   scores for the clusters another rule would have built.

Usage::

    python examples/research/assign_linking_study.py --cache-dir tmp/profile_accretion
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).parent))

from profile_accretion_replication import (  # noqa: E402
    MODELS,
    VIEWS,
    fetch,
    read_jsonl,
)

from langres.data.profile_accretion import (  # noqa: E402
    StreamBlock,
    block_split,
    load_blocks,
    score_stream,
)

FOLDS = 5
#: False merges allowed per arrival. The last one is the rate of the best-member baseline.
FALSE_MERGE_LIMITS = (0.02, 0.05, 0.095)
REVIEW_LIMITS = (0.05, 0.10, 0.20)
THRESHOLDS = tuple(round(0.40 + 0.02 * step, 2) for step in range(31))  # 0.40 to 1.00
LLM_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999)
NAME_SCORES = ("sort", "set", "rare")
LOCATION_WEIGHTS = (1.0, 0.5, 0.25, 0.0)


class Setting(NamedTuple):
    """One linker: a scorer (name score, location weight) and a rule."""

    name_score: str = "sort"
    location_weight: float = 1.0
    threshold: float = 0.7
    margin: float = 0.0  # lead needed over the runner-up cluster
    tighten: float = 0.0  # added to the threshold per doubling of the cluster
    agree: int = 1  # members whose scores are averaged, best first
    pick: str = "best"  # "best" score or "oldest" cluster above the threshold
    members: str = "all"  # "all" linked records or only the "founder"
    unsure_from: float | None = None  # below the threshold but at least this: ask


class Counts(NamedTuple):
    """Additive per-block outcome. BCubed is kept as sums over records."""

    arrivals: int
    false_merges: int
    missed: int
    reviewed: int
    precision_sum: float
    recall_sum: float


#: Frozen on development data, before any held-out run. The supplier data counts branches
#: of one company as the same entity, so the location gets no weight.
CANDIDATE = Setting(location_weight=0.0, threshold=0.88)
CANDIDATE_WITH_REVIEW = CANDIDATE._replace(unsure_from=0.68)
BASELINE = Setting()
#: Success needs both: at most this many extra false merges per arrival, and at least
#: this share fewer missed links with the whole 95% interval below zero.
MAX_EXTRA_FALSE_MERGES = 0.01
MIN_MISSED_REDUCTION = 0.15


# --- Scores ------------------------------------------------------------------------------


def parts(text: str) -> tuple[str, str]:
    name, _, location = text.partition(" | ")
    return name, location


def rare_token_similarity(left: str, right: str, seen: Counter[str], total: int) -> float:
    """Weighted Jaccard of name tokens; a token common among records so far counts less."""
    a, b = set(left.split()), set(right.split())
    weight = {t: math.log((1 + total) / (1 + seen[t])) + 0.1 for t in a | b}
    union = sum(weight.values())
    return sum(weight[t] for t in a & b) / union if union else 0.0


class BlockScores:
    """All scores of one block. Entry ``[i, j]`` uses only records up to ``i``."""

    def __init__(self, block: StreamBlock) -> None:
        self.entities = [record.entity for record in block.records]
        size = len(self.entities)
        fields = [parts(record.text) for record in block.records]
        self.name = {kind: np.zeros((size, size)) for kind in NAME_SCORES}
        self.location = np.zeros((size, size))
        seen: Counter[str] = Counter()
        for i, (name, location) in enumerate(fields):
            seen.update(set(name.split()))
            for j in range(i):
                other, other_location = fields[j]
                self.name["sort"][i, j] = fuzz.token_sort_ratio(name, other) / 100
                self.name["set"][i, j] = fuzz.token_set_ratio(name, other) / 100
                self.name["rare"][i, j] = rare_token_similarity(name, other, seen, i + 1)
                self.location[i, j] = fuzz.token_sort_ratio(location, other_location) / 100

    def pairs(self, name_score: str, location_weight: float) -> np.ndarray:
        combined: np.ndarray = (self.name[name_score] + location_weight * self.location) / (
            1 + location_weight
        )
        return combined


# --- Linking -----------------------------------------------------------------------------


def cluster_score(scores: np.ndarray, setting: Setting) -> float:
    """Score of one cluster from the scores of its members, in arrival order."""
    if setting.members == "founder":
        return float(scores[0])
    if setting.agree == 1:
        return float(scores.max())
    return float(np.sort(scores)[-setting.agree :].mean())


def choose(scores: Sequence[float], sizes: Sequence[int], setting: Setting) -> int | None:
    """Index of the chosen cluster, -1 for a new one, ``None`` for "unsure"."""
    if not scores:
        return -1
    bars = [setting.threshold + setting.tighten * math.log2(size) for size in sizes]
    if setting.tighten:  # a tightened bar may pass 1; an exact match must stay possible
        bars = [min(bar, 1.0) for bar in bars]
    clear = [k for k, s in enumerate(scores) if s >= bars[k] - 1e-9]
    if clear:
        if setting.pick == "oldest":
            return clear[0]
        best = max(clear, key=lambda k: (scores[k], -k))
        others = [s for k, s in enumerate(scores) if k != best]
        if not others or scores[best] - max(others) >= setting.margin - 1e-9:
            return best
        return None if setting.unsure_from is not None else -1
    if setting.unsure_from is not None and max(scores) >= setting.unsure_from - 1e-9:
        return None
    return -1


def link_block(block: BlockScores, setting: Setting, answer: bool = True) -> Counts:
    """Run one block. ``answer`` says whether a person settles the "unsure" records.

    Unanswered records stay out of every cluster and are not searchable. They are scored
    as a cluster of their own, so an unanswered repeat counts as missed.
    """
    return tally(block.entities, *_assignments(block, setting, answer))


def _assignments(
    block: BlockScores, setting: Setting, answer: bool
) -> tuple[list[int], list[bool]]:
    pairs = block.pairs(setting.name_score, setting.location_weight)
    clusters: list[list[int]] = []
    chosen: list[int] = []
    asked: list[bool] = []
    parked: set[int] = set()
    for i, entity in enumerate(block.entities):
        open_ids = [c for c in range(len(clusters)) if c not in parked]
        pick = choose(
            [cluster_score(pairs[i, clusters[c]], setting) for c in open_ids],
            [len(clusters[c]) for c in open_ids],
            setting,
        )
        asked.append(pick is None)
        target = len(clusters)
        if pick is None and answer:
            target = next((c for c in open_ids if block.entities[clusters[c][0]] == entity), target)
        elif pick is None:
            parked.add(target)
        elif pick >= 0:
            target = open_ids[pick]
        if target == len(clusters):
            clusters.append([])
        clusters[target].append(i)
        chosen.append(target)
    return chosen, asked


def tally(entities: Sequence[str], chosen: Sequence[int], asked: Sequence[bool]) -> Counts:
    founder: dict[int, str] = {}
    false_merges = missed = 0
    seen: set[str] = set()
    for entity, cluster in zip(entities, chosen, strict=True):
        if cluster not in founder:
            founder[cluster] = entity
            missed += entity in seen
        else:
            false_merges += founder[cluster] != entity
        seen.add(entity)
    both = Counter(zip(entities, chosen, strict=True))
    by_entity, by_cluster = Counter(entities), Counter(chosen)
    return Counts(
        len(entities),
        false_merges,
        missed,
        sum(asked),
        sum(n * n / by_cluster[c] for (_, c), n in both.items()),
        sum(n * n / by_entity[e] for (e, _), n in both.items()),
    )


# --- Summaries and cross-validation ---------------------------------------------------------


def total(rows: Sequence[Counts]) -> dict[str, Any]:
    arrivals, false_merges, missed, reviewed, p, r = (sum(c) for c in zip(*rows, strict=True))
    p, r = p / arrivals, r / arrivals
    return {
        "arrivals": arrivals,
        "false_merges": false_merges,
        "missed": missed,
        "reviewed": reviewed,
        "bcubed_precision": round(p, 4),
        "bcubed_recall": round(r, 4),
        "bcubed_f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
    }


Table = dict[Any, list[Counts]]


def pick_setting(
    table: Table, blocks: Sequence[int], limit: float, review_limit: float | None = None
) -> Any | None:
    """Fewest missed links within the limits; ties go to fewer false merges, then order."""
    best = None
    for order, (setting, rows) in enumerate(table.items()):
        arrivals = sum(rows[b].arrivals for b in blocks)
        false_merges = sum(rows[b].false_merges for b in blocks)
        reviewed = sum(rows[b].reviewed for b in blocks)
        if false_merges > limit * arrivals:
            continue
        if review_limit is not None and reviewed > review_limit * arrivals:
            continue
        key = (sum(rows[b].missed for b in blocks), false_merges, order)
        if best is None or key < best[0]:
            best = (key, setting)
    return best[1] if best else None


def cross_validate(
    table: Table, folds: Sequence[int], limit: float, review_limit: float | None = None
) -> tuple[dict[str, Any], list[Counts]] | None:
    """Pool the left-out folds, each run with the setting chosen on the others."""
    everything = range(len(folds))
    out: dict[int, Counts] = {}
    for fold in range(FOLDS):
        setting = pick_setting(
            table, [b for b in everything if folds[b] != fold], limit, review_limit
        )
        if setting is None:
            return None
        out |= {b: table[setting][b] for b in everything if folds[b] == fold}
    final = pick_setting(table, everything, limit, review_limit)
    rows = [out[b] for b in everything]
    described = final._asdict() if isinstance(final, Setting) else final
    return {**total(rows), "setting_on_all": described}, rows


def paired_interval(ours: Sequence[Counts], base: Sequence[Counts], field: str) -> list[int]:
    """95% interval of the change in a count, resampling whole blocks."""
    changes = [getattr(a, field) - getattr(b, field) for a, b in zip(ours, base, strict=True)]
    draw = random.Random(0)
    sums = sorted(sum(draw.choices(changes, k=len(changes))) for _ in range(5000))
    return [sums[125], sums[4874]]


# --- Part 1: diagnosis ----------------------------------------------------------------------


def diagnose(
    blocks: Sequence[StreamBlock], scores: Sequence[BlockScores], setting: Setting
) -> dict[str, Any]:
    """Put every error of a best-member linker down to one cause, given true clusters."""
    counts: dict[str, Counter[str]] = {"repeat": Counter(), "first": Counter()}
    text = Counter[str]()
    threshold = setting.threshold
    for block, table in zip(blocks, scores, strict=True):
        pairs = table.pairs(setting.name_score, setting.location_weight)
        for i, entity in enumerate(table.entities):
            own = [j for j in range(i) if table.entities[j] == entity]
            other = [j for j in range(i) if table.entities[j] != entity]
            wrong = max((pairs[i, j] for j in other), default=-1.0)
            same_text = any(block.records[j].text == block.records[i].text for j in other)
            if not own:
                text["first"] += 1
                text["first, same text as another entity"] += same_text
                if wrong < threshold:
                    counts["first"]["correct"] += 1
                else:
                    counts["first"][
                        "false merge, identical text" if same_text else "false merge"
                    ] += 1
                continue
            text["repeat"] += 1
            text["repeat, same text as another entity"] += same_text
            tokens = set(parts(block.records[i].text)[0].split())
            text["repeat, no name token shared with its entity"] += not any(
                tokens & set(parts(block.records[j].text)[0].split()) for j in own
            )
            founder, best = pairs[i, own[0]], max(pairs[i, j] for j in own)
            founders = [
                min(j for j in other if table.entities[j] == e)
                for e in {table.entities[j] for j in other}
            ]
            wrong_founder = max((pairs[i, j] for j in founders), default=-1.0)
            founder_ok = founder >= threshold and founder > wrong_founder
            best_ok = best >= threshold and best > wrong
            if best_ok:
                outcome = "correct" if founder_ok else "record view: only a later member matches"
            elif best > wrong:
                outcome = "threshold: right entity ranked first, score too low"
            elif wrong < threshold:
                outcome = "score: wrong entity ranked first, missed link"
            else:
                outcome = "score: wrong entity ranked first, false merge"
            if founder_ok and not best_ok:
                counts["repeat"]["(of the errors, correct with the founder only)"] += 1
            counts["repeat"][outcome] += 1
    return {**{k: dict(sorted(v.items())) for k, v in counts.items()}, "text": dict(text)}


# --- Part 2 and 3: linkers --------------------------------------------------------------------


def families() -> dict[str, list[Setting]]:
    """Each family changes one thing about the scorer or the rule and sweeps the threshold."""
    default = Setting()
    scorers = {
        "default score": [default],
        "field weights": [Setting(location_weight=w) for w in LOCATION_WEIGHTS],
        "field weights + name score": [
            Setting(name_score=n, location_weight=w) for n in NAME_SCORES for w in LOCATION_WEIGHTS
        ],
    }
    rules: dict[str, dict[str, Sequence[Any]]] = {
        "": {},
        " + margin": {"margin": (0.0, 0.02, 0.05, 0.1, 0.2)},
        " + tighten with size": {"tighten": (0.0, 0.01, 0.02, 0.04, 0.08)},
        " + agreement": {"agree": (1, 2, 3)},
    }
    grid = {}
    for name, bases in scorers.items():
        for suffix, options in rules.items():
            grid[name + suffix] = [
                base._replace(threshold=t, **dict(zip(options, values, strict=True)))
                for base in bases
                for values in itertools.product(*options.values())
                for t in THRESHOLDS
            ]
    grid["founder only, default score"] = [
        default._replace(members="founder", threshold=t) for t in THRESHOLDS
    ]
    grid["oldest above threshold, default score"] = [
        default._replace(pick="oldest", threshold=t) for t in THRESHOLDS
    ]
    return grid


FIXED = {
    "always new": Setting(threshold=2.0),
    "founder only, 0.7": Setting(members="founder"),
    "oldest above 0.7": Setting(pick="oldest"),
    "best member, 0.7": BASELINE,
    "candidate": CANDIDATE,
}


# --- Part 4: string and LLM scores under the same rules -----------------------------------------


def crossed(
    blocks: Sequence[StreamBlock],
    scores: Sequence[BlockScores],
    folds: Sequence[int],
    cache_dir: Path,
) -> list[dict[str, Any]]:
    """Decide every archived step again, with either score and each rule."""
    names = {block.name: number for number, block in enumerate(blocks)}
    out = []
    for model, view in itertools.product(MODELS, VIEWS):
        steps: dict[int, list[Any]] = defaultdict(list)
        rows = read_jsonl(fetch(cache_dir, f"data/raw/e2e_{model}.jsonl"))
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if row["rep"] == view and row["block"] in names:
                grouped[names[row["block"]]].append(row)
        archived = []
        no_candidate = 0
        for number, block in enumerate(blocks):
            clusters: list[list[int]] = []
            for i, row in enumerate(grouped[number]):
                entity = block.records[i].entity
                founders = [block.records[c[0]].entity for c in clusters]
                shown = sorted(int(c) for c in row["cand_scores"])
                no_candidate += entity in founders and entity not in [founders[c] for c in shown]
                steps[number].append(
                    (
                        i,
                        [clusters[c][:] for c in shown],
                        [row["cand_scores"][str(c)] for c in shown],
                        [founders[c] == entity for c in shown],
                        entity in founders,
                    )
                )
                if row["cluster"] == len(clusters):
                    clusters.append([])
                clusters[row["cluster"]].append(i)
            archived.append([row["cluster"] for row in grouped[number]])
        real = score_stream(blocks, archived)

        def decide(setting: Setting, llm: bool) -> list[Counts]:
            result = []
            for number in range(len(blocks)):
                pairs = scores[number].pairs(setting.name_score, setting.location_weight)
                false_merges = missed = 0
                for i, members, p_yes, right, exists in steps[number]:
                    values = (
                        p_yes if llm else [cluster_score(pairs[i, m], setting) for m in members]
                    )
                    pick = choose(values, [len(m) for m in members], setting)
                    assert pick is not None
                    false_merges += pick >= 0 and not right[pick]
                    missed += pick < 0 and exists
                result.append(Counts(len(steps[number]), false_merges, missed, 0, 0.0, 0.0))
            return result

        rules: dict[str, list[dict[str, Any]]] = {
            "threshold": [{}],
            "margin": [{"margin": m} for m in (0.0, 0.05, 0.2)],
            "tighten": [{"tighten": c} for c in (0.0, 0.02, 0.08)],
        }
        for scorer, rule in itertools.product(("string", "llm"), rules):
            llm = scorer == "llm"
            grid = LLM_THRESHOLDS if llm else THRESHOLDS
            weights = (1.0,) if llm else LOCATION_WEIGHTS
            table: Table = {}
            for weight, extra, t in itertools.product(weights, rules[rule], grid):
                setting = Setting(threshold=t, location_weight=weight, **extra)
                table[setting] = decide(setting, llm)
            entry: dict[str, Any] = {
                "model": model,
                "view": view,
                "scorer": scorer,
                "rule": rule,
                "right_entity_not_a_candidate": no_candidate,
                "archived_run": {
                    "false_merges": real.false_merges,
                    "missed": real.missed_links,
                    "bcubed_f1": round(real.bcubed["f1"], 4),
                },
            }
            for limit in FALSE_MERGE_LIMITS:
                result = cross_validate(table, folds, limit)
                entry[f"limit_{limit}"] = result and {
                    k: result[0][k] for k in ("false_merges", "missed")
                }
            out.append(entry)
    return out


# --- Run -------------------------------------------------------------------------------------------


def fold_of(block: StreamBlock) -> int:
    digest = hashlib.sha256(f"langres/assign-study/v1/{block.name}".encode()).digest()
    return digest[0] % FOLDS


def run(cache_dir: Path) -> dict[str, Any]:
    blocks = [
        block
        for block in load_blocks(fetch(cache_dir, "data/raw/blocks_e2e.json"))
        if block_split(block) == "dev"
    ]
    scores = [BlockScores(block) for block in blocks]
    folds = [fold_of(block) for block in blocks]

    fixed = {
        name: [link_block(block, setting) for block in scores] for name, setting in FIXED.items()
    }
    fixed["one cluster per block"] = [
        tally(b.entities, [0] * len(b.entities), [False] * len(b.entities)) for b in scores
    ]
    baseline = fixed["best member, 0.7"]

    done: dict[Setting, list[Counts]] = {}

    def table_for(settings: Sequence[Setting], answer: bool = True) -> Table:
        for setting in settings:
            if setting not in done:
                done[setting] = [link_block(block, setting, answer) for block in scores]
        return {setting: done[setting] for setting in settings}

    linkers = []
    without_rule: dict[tuple[str, float], list[Counts]] = {}
    for name, settings in families().items():
        table = table_for(settings)
        for limit in FALSE_MERGE_LIMITS:
            result = cross_validate(table, folds, limit)
            row: dict[str, Any] = {"family": name, "limit": limit}
            if result:
                summary, per_block = result
                row |= summary
                row["change_vs_baseline"] = {
                    field: paired_interval(per_block, baseline, field)
                    for field in ("false_merges", "missed")
                }
                scorer = name.rsplit(" + ", 1)[0]
                if scorer == name or name.endswith("name score"):
                    without_rule[name, limit] = per_block
                else:
                    row["change_vs_no_rule"] = {
                        field: paired_interval(per_block, without_rule[scorer, limit], field)
                        for field in ("false_merges", "missed")
                    }
            linkers.append(row)

    review = []
    review_table = table_for(
        [
            Setting(name_score=n, location_weight=w, threshold=t, margin=m, unsure_from=u)
            for n in NAME_SCORES
            for w in LOCATION_WEIGHTS
            for t in THRESHOLDS[::2]
            for u in THRESHOLDS[::2]
            for m in (0.0, 0.05)
            if u <= t
        ]
    )
    for limit, asked in itertools.product(FALSE_MERGE_LIMITS, REVIEW_LIMITS):
        result = cross_validate(review_table, folds, limit, asked)
        if result:
            summary = result[0]
            setting = Setting(**summary["setting_on_all"])
            parked = total([link_block(block, setting, answer=False) for block in scores])
            review.append(
                {"limit": limit, "review_limit": asked, "answered": summary, "unanswered": parked}
            )
    return {
        "split": "dev",
        "blocks": len(blocks),
        "records": sum(len(b.records) for b in blocks),
        "blocks_per_fold": [folds.count(f) for f in range(FOLDS)],
        "diagnosis": {
            "baseline": diagnose(blocks, scores, BASELINE),
            "candidate": diagnose(blocks, scores, CANDIDATE),
        },
        "fixed": {name: total(rows) for name, rows in fixed.items()},
        "false_merges_in_worst_5_blocks": {
            name: sum(sorted(row.false_merges for row in rows)[-5:]) for name, rows in fixed.items()
        },
        "candidate_with_review": {
            "answered": total([link_block(b, CANDIDATE_WITH_REVIEW) for b in scores]),
            "unanswered": total(
                [link_block(b, CANDIDATE_WITH_REVIEW, answer=False) for b in scores]
            ),
        },
        "linkers": linkers,
        "review": review,
        "crossed": crossed(blocks, scores, folds, cache_dir),
    }


def confirm(scores: Sequence[BlockScores]) -> dict[str, Any]:
    """Apply the frozen success rule to the frozen candidate."""
    baseline = [link_block(block, BASELINE) for block in scores]
    candidate = [link_block(block, CANDIDATE) for block in scores]
    ours, base = total(candidate), total(baseline)
    interval = paired_interval(candidate, baseline, "missed")
    allowed = base["false_merges"] + MAX_EXTRA_FALSE_MERGES * base["arrivals"]
    return {
        "baseline": base,
        "candidate": ours,
        "candidate_with_review": total([link_block(b, CANDIDATE_WITH_REVIEW) for b in scores]),
        "missed_change_interval": interval,
        "false_merges_allowed": allowed,
        "success": ours["false_merges"] <= allowed
        and ours["missed"] <= (1 - MIN_MISSED_REDUCTION) * base["missed"]
        and interval[1] < 0,
    }


def render(results: dict[str, Any]) -> str:
    """Render the Markdown report from the results file alone."""

    def cells(row: dict[str, Any]) -> str:
        bcubed = " / ".join(
            f"{100 * row[f'bcubed_{k}']:.1f}" for k in ("precision", "recall", "f1")
        )
        return f"{row['false_merges']} | {row['missed']} | {row['reviewed']} | {bcubed}"

    def span(pair: Sequence[int]) -> str:
        return f"{pair[0]:+d} to {pair[1]:+d}"

    head = "False merges | Missed links | Asked | BCubed P / R / F1 |"
    lines = [
        "# Linking one record at a time: development blocks",
        "",
        "Generated by `examples/research/assign_linking_study.py` from `dev.json`. Do not edit.",
        f"{results['blocks']} development blocks, {results['records']:,} records. No held-out block",
        "was scored. No model was called.",
        "",
        "## Where errors come from",
        "",
        "Each arrival is judged against the true clusters of the records before it.",
        "",
        "| Arrival | Outcome | Baseline | Candidate |",
        "|---|---|---:|---:|",
    ]
    old, new = results["diagnosis"]["baseline"], results["diagnosis"]["candidate"]
    for kind in ("repeat", "first", "text"):
        for outcome in sorted(old[kind].keys() | new[kind].keys()):
            lines.append(
                f"| {kind} | {outcome} | {old[kind].get(outcome, 0)} "
                f"| {new[kind].get(outcome, 0)} |"
            )
    lines += [
        "",
        "## Fixed settings on the real stream",
        "",
        "`candidate` was chosen on these same blocks, so its row flatters it.",
        "",
        f"| Linker | {head} False merges in the worst 5 blocks |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for name, row in results["fixed"].items():
        worst = results["false_merges_in_worst_5_blocks"][name]
        lines.append(f"| {name} | {cells(row)} | {worst} |")
    for name, row in results["candidate_with_review"].items():
        lines.append(f"| candidate with review, {name} | {cells(row)} | |")
    lines += [
        "",
        "## Rules with cross-validated settings",
        "",
        "Limit: false merges allowed per arrival when choosing on the other folds; the left-out",
        "folds can exceed it. The last two columns are 95% intervals of the change against the same",
        "scorer without the rule. They are not corrected for the number of comparisons.",
        "",
        f"| Scorer and rule | Limit | {head} False merges, change | Missed, change |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for row in results["linkers"]:
        change = row.get("change_vs_no_rule")
        spans = [span(change[k]) for k in ("false_merges", "missed")] if change else ["", ""]
        body = cells(row) if "missed" in row else "none within the limit | | | "
        lines.append(f"| {row['family']} | {row['limit']} | {body} | {' | '.join(spans)} |")
    lines += [
        "",
        "## With an unsure outcome, cross-validated",
        "",
        "Assumes that the person asked always answers correctly.",
        "",
        f"| Limit | Asked, limit | {head}",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in results["review"]:
        lines.append(f"| {row['limit']} | {row['review_limit']} | {cells(row['answered'])} |")
    lines += [
        "",
        "## String and archived LLM scores under the same rules",
        "",
        "Same archived cluster states and candidates, one decision at a time, cross-validated.",
        "Cells are false merges / missed links; `-` means no threshold met the limit. The string",
        "scorer may also choose its location weight.",
        "",
        "| Model | View | Archived run at 0.5 | Right entity not a candidate | Rule | Limit "
        "| String | LLM |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    rows = {(r["model"], r["view"], r["rule"], r["scorer"]): r for r in results["crossed"]}
    for (model, view, rule, scorer), row in rows.items():
        if scorer == "llm":
            continue
        other = rows[model, view, rule, "llm"]
        run_ = row["archived_run"]
        for limit in FALSE_MERGE_LIMITS:
            pair = [
                f"{r['false_merges']} / {r['missed']}" if r else "-"
                for r in (row[f"limit_{limit}"], other[f"limit_{limit}"])
            ]
            lines.append(
                f"| {model} | {view} | {run_['false_merges']} / {run_['missed']} "
                f"| {row['right_entity_not_a_candidate']} | {rule} | {limit} | {' | '.join(pair)} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare assign rules on development blocks.")
    parser.add_argument("--cache-dir", type=Path, default=Path("tmp/profile_accretion"))
    parser.add_argument(
        "--results-dir", type=Path, default=Path("examples/research/results/assign_linking")
    )
    parser.add_argument("--report-only", action="store_true", help="rebuild the report only")
    parser.add_argument(
        "--confirm-heldout",
        action="store_true",
        help="score the frozen candidate on the held-out blocks; meant to be run once",
    )
    args = parser.parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    if args.confirm_heldout:
        blocks = load_blocks(fetch(args.cache_dir, "data/raw/blocks_e2e.json"))
        outcome = confirm([BlockScores(b) for b in blocks if block_split(b) == "heldout"])
        path = args.results_dir / "heldout.json"
        path.write_text(json.dumps(outcome, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(outcome, indent=1))
        return 0 if outcome["success"] else 1
    path = args.results_dir / "dev.json"
    if not args.report_only:
        path.write_text(json.dumps(run(args.cache_dir), indent=1) + "\n", encoding="utf-8")
    report = render(json.loads(path.read_text(encoding="utf-8")))
    (args.results_dir / "dev.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
