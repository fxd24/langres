"""How often does the acceptance rule of the design reject a correct library, and catch a wrong one?

Simulated decisions, no real ones. The real spread between seeds is unknown here, so three
levels are tried. Each pair has a difficulty shared by all runs; each run adds its own noise per
pair and per target. A correct library is, in the worst case, just another seed.
The wrong library shifts four targets towards "match" and four towards "no match" by the same
amount, so that part of the error cancels in the mean. Writes ``results/tolerance_check.json``.
"""

import json
from pathlib import Path

import numpy as np

RUNS = 2000
MEAN_LIMIT = 2.0
RESULTS = Path(__file__).with_name("results")
#: noise per pair, noise per target and run
LEVELS = {"small": (0.3, 0.1), "medium": (0.6, 0.25), "large": (1.0, 0.5)}
SHIFT = np.array([1, -1, 1, -1, 1, -1, 1, -1, 0]) * 0.8


def f1(guess: np.ndarray, label: np.ndarray) -> np.ndarray:
    hits = (guess & label).sum(-1)
    return 200 * hits / np.maximum(guess.sum(-1) + label.sum(), 1)


def accept(scores: np.ndarray, wrong: np.ndarray, pairs: np.ndarray) -> dict[str, bool]:
    """The rule as written. ``scores[run, target]``: three research seeds, three library seeds.

    ``wrong[target]``: decisions of the library's seed 1 that differ from research seed 1.
    ``pairs[k, target]``: the same between two research seeds, for the three pairs of seeds.
    """
    research, library = scores[:3], scores[3:]
    s = np.sqrt(research.var(0, ddof=1).sum()) / scores.shape[1]
    limit, seeds = 2 * np.sqrt(2) * s, 1
    if limit > MEAN_LIMIT:
        limit, seeds = 2 * np.sqrt(2 / 3) * s, 3
    mean = abs(library[:seeds].mean() - research[:seeds].mean()) <= limit
    each = wrong <= 2 * pairs.max(0) + 3
    outside = (library[0] < research.min(0)) | (library[0] > research.max(0))
    return {
        "three seeds needed": seeds == 3,
        "mean F1 passes": bool(mean),
        "decisions pass on every target": bool(each.all()),
        "accepted": bool(mean and each.all()),
        "first check (ABT, AMGO) passes": bool(each[:2].all()),
        "a given target is outside the lowest and highest seed": bool(outside[0]),
    }


def simulate(pair_noise: float, run_noise: float, shift: np.ndarray, seed: int) -> dict[str, float]:
    random = np.random.default_rng(seed)
    sizes = [
        d["sizes"]["paper_test"]
        for d in json.loads((RESULTS / "checks.json").read_text())["datasets"].values()
    ]
    total: dict[str, float] = {}
    for _ in range(RUNS):
        scores, wrong, pairs = [], [], []
        for (matches, n), move in zip(sizes, shift, strict=True):
            label = np.arange(n) < matches
            logit = np.where(label, 1.8, -2.2) + random.normal(size=n)
            logit = logit + pair_noise * random.normal(size=(6, n))
            logit += run_noise * random.normal(size=(6, 1))
            logit[3:] += move
            guess = logit >= 0
            scores.append(f1(guess, label))
            wrong.append((guess[3] != guess[0]).sum())
            pairs.append([(guess[a] != guess[b]).sum() for a, b in ((0, 1), (0, 2), (1, 2))])
        result = accept(np.array(scores).T, np.array(wrong), np.array(pairs).T)
        for k, v in result.items():
            total[k] = total.get(k, 0) + v / RUNS
    return {k: round(v, 3) for k, v in total.items()}


def main() -> None:
    out = {
        level: {
            "correct library": simulate(*noise, np.zeros(9), 1),
            "wrong library": simulate(*noise, SHIFT, 2),
        }
        for level, noise in LEVELS.items()
    }
    (RESULTS / "tolerance_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
