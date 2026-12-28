"""Is a 9B model in 4 bits better than a 2B in full precision, and what does 4 bits cost?

Written and committed before any of these answers existed. Both fit on a GPU with 8 GB, so this
is the choice a user has. Models: Saif 2B full (answers of the failure map), 2B 4-bit and 9B
4-bit in the lean mode of ``worker.py``.

* **Data.** The eight datasets of the failure map with the plain question. Each model gets its
  own cutoff per dataset, the one with the best weighted F1 on the analyst half. Everything
  reported comes from the check half.
* **Question 1, size.** Mean weighted F1 over the eight datasets, 9B 4-bit minus 2B full. The 9B
  is better if the 95% interval is above 0.
* **Question 2, quantization.** The same number for 2B 4-bit minus 2B full. We say that 4 bits
  cost nothing that matters if the interval is above -1.
* **Question 3, rules.** The pairs of ``rule_swap.py``: the share of changed pairs answered
  "different" when the detail matters and "same" when it may differ, at 0.5. 80% counts as
  reading the rule, as before.
* **Interval.** Bootstrap over left records within each dataset, 2,000 resamples, seed 0.
  Per-dataset numbers are for understanding only.
* **Limits.** 400 Abt-Buy pairs were used in the first trial, where the 9B looked better, so
  question 1 is also reported without Abt-Buy. The 9B is not compared with its own full version
  here. One model family.

``python full_test.py run SIZE PRECISION IN_DIR OUT_DIR [swap|split|rule]`` on the GPU machine;
``python examples/research/size_quantization/full_test.py score ANSWERS_DIR`` here, with one
folder per model: ``2b_full``, ``2b_4bit``, ``9b_4bit-lean``, and ``swap_`` before each name.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "failure_map")]
MAP = HERE.parent / "results" / "failure_map"
MODELS = ("2b_full", "2b_4bit", "9b_4bit-lean")


def run() -> None:
    import failure_map_gpu as gpu
    import torch
    import worker
    from huggingface_hub import snapshot_download

    size, precision, source, target = sys.argv[2:6]
    mode = sys.argv[6] if len(sys.argv) > 6 else "plain"
    if mode == "swap":
        from rule_swap import question

        gpu.question = question
    elif mode == "split":
        from split_questions import question as split

        gpu.question = split
    elif mode == "rule":
        from failure_map_rules import RULES

        plain = gpu.question
        gpu.question = lambda noun: {
            **plain(noun),
            "criteria": dict(zip(("true", "false"), RULES[noun], strict=True)),
        }
    repo, revision = f"GyrTech/saif-{size}-r3", worker.REVISIONS[size]
    path = snapshot_download(repo, revision=revision)
    kind, _, lean = precision.partition("-")
    engine = worker.load(path, kind, bool(lean))
    if lean:
        first = json.loads(next(iter(sorted(Path(source).glob("*.jsonl")))).open().readline())
        ids = engine._item(gpu.question(first["noun"]))[4]
        worker.slim(engine.model, path, ids)
        short = engine._readout

        def readout(batch: Any) -> Any:
            """Back to token ids. Any other id gives nan, which failure_map_gpu refuses."""
            some = short(batch)
            full = torch.full((len(some), max(ids) + 1), float("nan"), device=some.device)
            full[:, ids] = some
            return full

        engine._readout = readout
    gpu._model, gpu.MODELS["saif"] = engine, (repo, revision)
    sys.argv = [sys.argv[0], "saif", source, target]
    gpu.main()


def score(answers: Path) -> None:
    import numpy as np

    def f1(c: Any) -> Any:
        return 200 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1e-9)

    weights = json.loads((MAP / "sampling.json").read_text())
    table, draws, points = [], [], []
    rng = np.random.default_rng(0)
    for file in sorted(MAP.glob("*.halves.csv")):
        name = file.name.split(".")[0]
        rows = list(csv.DictReader(file.open()))
        part = np.array([r["half"] for r in rows])
        y = np.array([r["label"] == "1" for r in rows])
        w = np.where(y, 1.0, weights[name]["non_match_weight"])
        a, c = part == "analyst", part == "check"
        row: dict[str, Any] = {"dataset": name}
        tuned = []
        for model in MODELS:
            p = json.loads((answers / model / f"saif__{name}.json").read_text())["p"]
            s = np.array([p[f"{r['left']}|{r['right']}"] for r in rows])

            def counts(cut: float, s: Any = s, y: Any = y, w: Any = w) -> Any:
                return np.stack([w * ((s >= cut) & y), w * (s >= cut), w * y], 1)

            cut = max(np.unique(s[a]), key=lambda t: f1(counts(t)[a].sum(0)))
            tuned.append(counts(cut)[c])
            row[f"{model}_cutoff"] = round(float(cut), 3)
            row[f"{model}_f1"] = round(float(f1(tuned[-1].sum(0))), 1)
            row[f"{model}_f1_at_half"] = round(float(f1(counts(0.5)[c].sum(0))), 1)
        lefts = [r["left"] for r, k in zip(rows, c, strict=True) if k]
        _, group = np.unique(lefts, return_inverse=True)
        both = np.zeros((group.max() + 1, len(MODELS), 3))
        np.add.at(both, group, np.stack(tuned, 1))
        n = len(both)
        f = f1(np.einsum("bg,gmk->bmk", rng.multinomial(n, np.full(n, 1 / n), 2000), both))
        draws.append(f)
        points.append(f1(both.sum(0)))
        table.append(row)
    d, q = np.array(draws), np.array(points)
    others = np.array([r["dataset"] != "abt_buy" for r in table])
    summary = [
        {"what": f"mean F1 {m}", "value": round(float(q[:, i].mean()), 1)}
        for i, m in enumerate(MODELS)
    ]
    for what, i, keep in (
        ("9b 4bit minus 2b full", 2, others | True),
        ("9b 4bit minus 2b full, without abt_buy", 2, others),
        ("2b 4bit minus 2b full", 1, others | True),
    ):
        low, high = np.percentile((d[keep, :, i] - d[keep, :, 0]).mean(0), [2.5, 97.5])
        gain = (q[keep, i] - q[keep, 0]).mean()
        summary.append(
            {"what": what, "value": round(float(gain), 1), "low": round(float(low), 1)}
            | {"high": round(float(high), 1)}
        )
    from rule_swap import DETAILS

    for model in MODELS:
        for detail in DETAILS:
            yes = {}
            for rule in ("matters", "ignored"):
                file = answers / f"swap_{model}" / f"saif__{detail}_{rule}.json"
                p = json.loads(file.read_text())["p"]
                yes[rule] = np.array([p[f"changed{i}"] >= 0.5 for i in range(100)])
            followed = 100 * float((yes["ignored"] & ~yes["matters"]).mean())
            summary.append({"what": f"rule followed {model} {detail}", "value": round(followed, 1)})
        last = [float(r["value"]) for r in summary[-len(DETAILS) :]]
        summary.append({"what": f"rule followed {model} all", "value": round(sum(last) / 6, 1)})
    for name, content in (("full_test_datasets", table), ("full_test_summary", summary)):
        with (HERE / "results" / f"{name}.csv").open("w", newline="") as out:
            keys = list(dict.fromkeys(k for r in content for k in r))
            writer = csv.DictWriter(out, keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(content)


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else score(Path(sys.argv[2]))
