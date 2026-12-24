"""Where does an ordinary model decide, and does it match better if some layers run twice?

Written and committed before any answer existed. No training. Model: Saif 2B, 24 layers.

**Part 1, trace.** Description only. Each changed pair of ``rule_swap.py`` is judged under "this
detail matters" and "this detail may differ". For every layer, the state of the last word is
copied from the first run into the second one. ``moved`` is the share of the difference between
the two answers (log-odds) that comes along: near 0, the layer comes before the decision; near 1,
the decision is already in that state. It shows at which layers the last word gets the decision,
not which single weights hold the rule.

**Part 2, repeat.** Blocks of 1, 2, 4 or 8 neighbouring layers run twice, at every position: 85
variants.

* **Choosing.** At most 200 pairs per dataset, half of them matches, from the analyst half. The
  variant with the best mean AUC over the eight datasets wins. The best of 85 looks good by
  chance, so its score there is not a result.
* **What counts.** Only the winner is run on all pairs. Mean weighted F1 on the check half, winner
  minus unchanged model, each with its own cutoffs from the analyst half. Repeating helps if the
  95% interval is above 0 (bootstrap over left records within datasets, 2,000 resamples, seed 0).
* **Follow-up, planned after the gain on the datasets was known:** the swapped-rule pairs with the
  same winner, ``winner 0 8 SWAP_DIR OUT swap``. Description only, no success criterion.
* **Cost.** A gain has to be read against the extra layers, which also cost time.

On the GPU machine, next to ``failure_map_gpu.py``: ``trace SWAP_DIR OUT``,
``screen SCREEN_DIR OUT``, ``winner START LENGTH DATASETS_DIR OUT``. Here: ``build DATASETS_DIR
SCREEN_DIR``, ``pick OUT``, ``score PLAIN_ANSWERS WINNER_ANSWERS``.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "failure_map")]
MAP = HERE.parent / "results" / "failure_map"
RESULTS = HERE.parent / "results" / "looped"
LAYERS = 24
BLOCKS = [(s, n) for n in (1, 2, 4, 8) for s in range(LAYERS - n + 1)]


def halves(dataset: str) -> list[dict[str, str]]:
    return list(csv.DictReader((MAP / f"{dataset}.halves.csv").open()))


DATASETS = sorted(f.name.split(".")[0] for f in MAP.glob("*.halves.csv"))


def write(name: str, rows: list[dict[str, Any]]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / f"{name}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        rng = random.Random(0)
        keep: set[str] = set()
        for label in ("1", "0"):
            ids = [
                f"{r['left']}|{r['right']}"
                for r in halves(dataset)
                if r["half"] == "analyst" and r["label"] == label
            ]
            keep |= set(rng.sample(ids, min(100, len(ids))))
        lines = (source / f"{dataset}.jsonl").read_text(encoding="utf-8").splitlines()
        chosen = [line for line in lines if json.loads(line)["id"] in keep]
        (target / f"{dataset}.jsonl").write_text("\n".join(chosen) + "\n", encoding="utf-8")


def load() -> Any:
    import failure_map_gpu as gpu
    from huggingface_hub import snapshot_download

    repo, revision = gpu.MODELS["saif"]
    gpu._model = gpu.load_saif(snapshot_download(repo, revision=revision))
    return gpu


def repeat(gpu: Any, original: tuple[Any, list[str]], start: int, length: int) -> None:
    import torch

    layers, types = original
    order = [*range(start + length), *range(start, LAYERS)]
    model = gpu._model.model.model
    model.layers = torch.nn.ModuleList([layers[i] for i in order])
    model.config.layer_types = [types[i] for i in order]
    model.config.num_hidden_layers = len(order)


def rows_of(file: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def screen(source: Path, target: Path) -> None:
    gpu = load()
    model = gpu._model.model.model
    original = (list(model.layers), list(model.config.layer_types))
    data = {f.stem: rows_of(f) for f in sorted(source.glob("*.jsonl"))}
    target.mkdir(parents=True, exist_ok=True)
    for start, length in [(0, 0), *BLOCKS]:
        out = target / f"{start}_{length}.json"
        if out.exists():
            continue
        repeat(gpu, original, start, length)
        out.write_text(json.dumps({d: dict(gpu.saif("", rows)) for d, rows in data.items()}))
        print("block", start, length, flush=True)
    print("DONE screen", flush=True)


def winner(start: int, length: int, source: str, target: str, mode: str = "plain") -> None:
    gpu = load()
    if mode == "swap":
        from rule_swap import question

        gpu.question = question
    model = gpu._model.model.model
    repeat(gpu, (list(model.layers), list(model.config.layer_types)), start, length)
    sys.argv = [sys.argv[0], "saif", source, target]
    gpu.main()


def trace(source: Path, target: Path) -> None:
    from rule_swap import DETAILS, question

    gpu = load()
    engine = gpu._model
    layers = engine.model.model.layers
    moved: dict[str, list[list[float]]] = {}
    for detail in DETAILS:
        runs = {}
        for rule in ("matters", "ignored"):
            q = question(f"{detail}|{rule}")
            _, keys, labels, shown, ids = engine._item(q)
            yes = keys.index("true")
            rows = rows_of(source / f"{detail}_{rule}.jsonl")
            runs[rule] = [
                engine._prompt_ids(r["state"], q, labels, shown)
                for r in rows
                if r["id"].startswith("changed")
            ]

        def odds(prompt: list[int], ids: Any = ids, yes: int = yes) -> float:
            two = engine._readout([prompt])[0, ids]
            return float(two[yes] - two[1 - yes])

        moved[detail] = []
        for strict, loose in zip(runs["matters"], runs["ignored"], strict=True):
            states: list[Any] = []

            def keep(_m: Any, _i: Any, out: Any, states: list[Any] = states) -> None:
                states.append((out[0] if isinstance(out, tuple) else out)[:, -1].clone())

            hooks = [layer.register_forward_hook(keep) for layer in layers]
            a = odds(strict)
            for h in hooks:
                h.remove()
            b = odds(loose)
            shares = []
            for layer, state in zip(layers, states, strict=True):

                def put(_m: Any, _i: Any, out: Any, state: Any = state) -> Any:
                    hidden = (out[0] if isinstance(out, tuple) else out).clone()
                    hidden[:, -1] = state
                    return (hidden, *out[1:]) if isinstance(out, tuple) else hidden

                hook = layer.register_forward_hook(put)
                shares.append((b - odds(loose)) / (b - a) if abs(b - a) > 0.5 else float("nan"))
                hook.remove()
            moved[detail].append(shares)
        print("trace", detail, flush=True)
    target.mkdir(parents=True, exist_ok=True)
    (target / "trace.json").write_text(json.dumps(moved))
    print("DONE trace", flush=True)


def auc(high: Any, low: Any) -> float:
    import numpy as np
    from scipy.stats import rankdata

    ranks, n = rankdata(np.concatenate([high, low])), len(high)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(low)))


def pick(answers: Path) -> None:
    import numpy as np

    label = {
        d: {f"{r['left']}|{r['right']}": r["label"] == "1" for r in halves(d)} for d in DATASETS
    }
    table = []
    for start, length in [(0, 0), *BLOCKS]:
        p = json.loads((answers / f"{start}_{length}.json").read_text())
        row: dict[str, Any] = {"start": start, "length": length}
        for d in DATASETS:
            y = np.array([label[d][k] for k in p[d]])
            s = np.array(list(p[d].values()))
            row[d] = round(auc(s[y], s[~y]), 4)
        row["mean"] = round(float(np.mean([row[d] for d in DATASETS])), 4)
        table.append(row)
    write("repeat_screen", table)
    print("unchanged", table[0]["mean"], "winner", max(table[1:], key=lambda r: r["mean"]))
    if (answers / "trace.json").exists():
        moved = json.loads((answers / "trace.json").read_text())
        write(
            "trace",
            [
                {"layer": i + 1}
                | {d: round(float(np.nanmedian(np.array(v)[:, i])), 3) for d, v in moved.items()}
                for i in range(LAYERS)
            ],
        )


def score(plain: Path, repeated: Path) -> None:
    import numpy as np

    def f1(c: Any) -> Any:
        return 200 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1e-9)

    weights = json.loads((MAP / "sampling.json").read_text())
    rng, table, draws = np.random.default_rng(0), [], []
    for d in DATASETS:
        rows = halves(d)
        part = np.array([r["half"] for r in rows])
        y = np.array([r["label"] == "1" for r in rows])
        w = np.where(y, 1.0, weights[d]["non_match_weight"])
        tuned = []
        for folder in (plain, repeated):
            p = json.loads((folder / f"saif__{d}.json").read_text())["p"]
            s = np.array([p[f"{r['left']}|{r['right']}"] for r in rows])

            def counts(cut: float, m: str, s: Any = s, y: Any = y, w: Any = w) -> Any:
                yes = s >= cut
                return np.stack([w * (yes & y), w * yes, w * y], 1)[part == m]  # noqa: B023

            cut = max(
                np.unique(s[part == "analyst"]), key=lambda t: f1(counts(t, "analyst").sum(0))
            )
            tuned.append(counts(cut, "check"))
        lefts = [r["left"] for r in rows if r["half"] == "check"]
        _, group = np.unique(lefts, return_inverse=True)
        both = np.zeros((group.max() + 1, 2, 3))
        np.add.at(both, group, np.stack(tuned, 1))
        n = len(both)
        f = f1(np.einsum("bg,gmk->bmk", rng.multinomial(n, np.full(n, 1 / n), 2000), both))
        draws.append(f[:, 1] - f[:, 0])
        a, b = f1(both.sum(0))
        table.append({"dataset": d, "unchanged": a, "repeated": b, "gain": b - a})
    low, high = np.percentile(np.mean(draws, 0), [2.5, 97.5])
    mean = {k: float(np.mean([r[k] for r in table])) for k in ("unchanged", "repeated", "gain")}
    table = [r | {"low": "", "high": ""} for r in table]
    table.append({"dataset": "mean"} | mean | {"low": float(low), "high": float(high)})
    rounded = [
        {k: round(float(v), 1) if isinstance(v, float) else v for k, v in r.items()} for r in table
    ]
    write("repeat_f1", rounded)


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "winner":
        winner(int(rest[0]), int(rest[1]), *rest[2:])
    else:
        {"build": build, "trace": trace, "screen": screen, "pick": pick, "score": score}[command](
            *map(Path, rest)
        )
