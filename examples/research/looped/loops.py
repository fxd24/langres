"""Does a looped transformer follow a matching rule better when it runs more loops?

Written and committed before any answer existed. No training, free, on the GPU with 8 GB.

* **Model.** Ouro-1.4B (arXiv 2510.25741) runs its 24 layers four times. One pass gives the
  answer after every loop. Loops 5 and 6 are more than it was trained with. Qwen3.5-2B-Base
  is an ordinary model for orientation: more weights, other training data, so not a fair race.
* **Prompt.** Base models have no question format. They get four fixed examples about books, two
  answered yes and two no, two with a rule that matters. Then the pair, its rule and "Answer:".
  The score is the probability of " Yes" against " No". One prompt, not tuned.
* **Test pairs.** The 600 changed pairs of ``rule_swap.py``, equal except for one detail.
* **What counts.** ``follows``: how often a score under "this detail may differ" is above a score
  under "this detail makes a different thing" (AUC, mean of six details, 0.5 = no effect). No
  cutoff is needed, because the scores of an untrained model are not calibrated.
* **Success.** Four loops minus one loop: the 95% interval is above 0 for ``follows`` and also for
  ``not_tone``, the same with an equally strict rule about a detail that is equal in both
  records. If only ``follows`` rises, the model reacts to strict wording.
* **Not decided** instead of failed: if at four loops the AUC of unchanged copies against other
  records under the plain question is below 0.9, the model cannot do the task with this prompt.
* **Interval.** Bootstrap over pairs within each detail, 2,000 resamples, seed 0.
* **Second question, description only.** AUC per loop on the analyst half of the eight datasets,
  for easy and hard pairs. Hard: matches below, and non-matches above, the median string
  similarity of their dataset.

``python loops.py run ouro|qwen SWAP_DIR DATASETS_DIR OUT`` on the GPU machine;
``python examples/research/looped/loops.py score OUT_DIR`` here.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "failure_map")]
MODELS = {
    "ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
    "qwen": ("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"),
}
LOOPS = 6
MAX_BATCH, MAX_TOKENS = 32, 12_000

_SAME, _OTHER = (
    "The two records describe the same real-world book.",
    ("The two records describe different real-world books."),
)
EXAMPLES = (
    ("title: the old harbour; cover: hardcover", "title: the old harbour; cover: paperback")
    + (_SAME + " They have the same cover.",)
    + (_OTHER + " A different cover always makes a different book.", "No"),
    ("title: winter birds; cover: paperback", "title: winter birds; cover: hardcover")
    + (_SAME + " A different cover is fine and still makes the same book.",)
    + (_OTHER + " They differ in more than the cover.", "Yes"),
    ("title: a short history of salt", "title: salt, a short history", _SAME, _OTHER, "Yes"),
    ("title: cooking for two", "title: gardens of the north", _SAME, _OTHER, "No"),
)


def block(state: str, true: str, false: str, answer: str) -> str:
    return f"{state}\nYes: {true}\nNo: {false}\nAnswer:{answer}"


def prompt(state: str, question: dict[str, Any]) -> str:
    shots = [
        block(f"Book 1: {a}\nBook 2: {b}", true, false, f" {answer}")
        for a, b, true, false, answer in EXAMPLES
    ]
    last = block(state, question["criteria"]["true"], question["criteria"]["false"], "")
    return "\n\n".join(["Compare two records and choose the answer that fits.", *shots, last])


def run() -> None:
    import torch
    from failure_map_gpu import question as plain
    from huggingface_hub import snapshot_download
    from rule_swap import question as swapped
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    name, swap, datasets, out = sys.argv[2], *map(Path, sys.argv[3:6])
    out.mkdir(parents=True, exist_ok=True)
    repo, revision = MODELS[name]
    path = snapshot_download(repo, revision=revision)
    own_code = name == "ouro"  # read before it was run; the revision is fixed
    config = AutoConfig.from_pretrained(path, trust_remote_code=own_code)
    precision = "dtype"
    if own_code:  # runs with transformers 4.54, which has the older name
        config.total_ut_steps, precision = LOOPS, "torch_dtype"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, config=config, trust_remote_code=own_code, **{precision: torch.bfloat16}
        )
        .to("cuda")
        .eval()
    )
    words = [tokenizer(w, add_special_tokens=False)["input_ids"] for w in (" Yes", " No")]
    if any(len(w) != 1 for w in words):
        raise RuntimeError("the answers are not single tokens")
    index = torch.tensor([w[0] for w in words], device="cuda")

    @torch.inference_mode()
    def answer(batch: list[list[int]]) -> list[list[float]]:
        """The probability of yes after every loop, for prompts of equal length."""
        ids = torch.tensor(batch, device="cuda")
        if own_code:
            _, states, _ = model.model(input_ids=ids, use_cache=False)
            logits = torch.stack([model.lm_head(s[:, -1]) for s in states], 1)
        else:
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        p: list[list[float]] = logits[..., index].float().softmax(-1)[..., 0].tolist()
        return p

    for file in [*sorted(swap.glob("*.jsonl")), *sorted(datasets.glob("*.jsonl"))]:
        target = out / f"{name}__{file.stem}.json"
        if target.exists():
            continue
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        if any("label" in r for r in rows):
            raise RuntimeError(f"{file} contains labels")
        ask = swapped if file.parent == swap else plain
        start, groups = time.perf_counter(), {}  # type: ignore[var-annotated]
        for r in rows:
            ids = tokenizer(prompt(r["state"], ask(r["noun"])))["input_ids"]
            groups.setdefault(len(ids), []).append((r["id"], ids))
        p = {}
        for length, group in groups.items():
            n = max(1, min(MAX_BATCH, MAX_TOKENS // length))
            for i in range(0, len(group), n):
                part = group[i : i + n]
                p.update(zip([k for k, _ in part], answer([x for _, x in part]), strict=True))
        if set(p) != {r["id"] for r in rows} or any(v != v for x in p.values() for v in x):
            raise RuntimeError(f"{file}: missing or invalid answers")
        target.write_text(json.dumps({"model": repo, "revision": revision, "p": p}))
        seconds = round(time.perf_counter() - start, 1)
        peak = torch.cuda.max_memory_reserved() >> 20
        print(f"{name} {file.stem} {len(rows)} pairs {seconds}s peak {peak} MiB", flush=True)
    print("DONE", name, flush=True)


def score(answers: Path) -> None:
    import numpy as np
    from rule_swap import DETAILS, RULES
    from scipy.stats import rankdata

    def auc(high: Any, low: Any) -> float:
        ranks = rankdata(np.concatenate([high, low]))
        n = len(high)
        return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(low)))

    def table(name: str, rows: list[dict[str, Any]]) -> None:
        target = HERE.parent / "results" / "looped" / f"{name}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="") as out:
            writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    summary, hard = [], []
    for model in MODELS:
        p = {
            (d, r): json.loads((answers / f"{model}__{d}_{r}.json").read_text())["p"]
            for d in DETAILS
            for r in RULES
        }

        def values(key: tuple[str, str], kind: str, n: int, p: Any = p) -> Any:
            return np.array([p[key][f"{kind}{i}"] for i in range(n)])

        changed = {key: values(key, "changed", 100) for key in p}
        loops = changed["colour", "plain"].shape[1]
        rng = np.random.default_rng(0)
        picks = [rng.integers(0, 100, (len(DETAILS), 100)) for _ in range(2000)]

        def follows(rule: str, loop: int, pick: Any, changed: Any = changed) -> float:
            return float(
                np.mean(
                    [
                        auc(changed[d, rule][i, loop], changed[d, "matters"][i, loop])
                        for d, i in zip(DETAILS, pick, strict=True)
                    ]
                )
            )

        everything = np.tile(np.arange(100), (len(DETAILS), 1))
        for loop in range(loops):
            row: dict[str, Any] = {"model": model, "loops": loop + 1}
            for what, rule in (("follows", "ignored"), ("not_tone", "elsewhere")):
                row[what] = round(follows(rule, loop, everything), 3)
                row |= {f"{what}_minus_1_loop": "", f"{what}_low": "", f"{what}_high": ""}
                if loop:
                    gain = follows(rule, loop, everything) - follows(rule, 0, everything)
                    d = [follows(rule, loop, i) - follows(rule, 0, i) for i in picks]
                    low, high = np.percentile(d, [2.5, 97.5])
                    row[f"{what}_minus_1_loop"] = round(gain, 3)
                    row |= {f"{what}_low": round(low, 3), f"{what}_high": round(high, 3)}
            copies = [
                auc(
                    values((d, "plain"), "copy", 30)[:, loop],
                    values((d, "plain"), "other", 30)[:, loop],
                )
                for d in DETAILS
            ]
            row["can_do_the_task"] = round(float(np.mean(copies)), 3)
            summary.append(row)

        for file in sorted((HERE.parent / "results" / "failure_map").glob("*.halves.csv")):
            dataset = file.name.split(".")[0]
            half = {(r["left"], r["right"]): r["half"] for r in csv.DictReader(file.open())}
            rows = [
                r
                for r in csv.DictReader(file.with_name(f"{dataset}.scores.csv").open())
                if half[r["left"], r["right"]] == "analyst"
            ]
            q = json.loads((answers / f"{model}__{dataset}.json").read_text())["p"]
            s = np.array([q[f"{r['left']}|{r['right']}"] for r in rows])
            y = np.array([r["label"] == "1" for r in rows])
            text = np.array([float(r["string"]) for r in rows])
            difficult = np.where(y, text < np.median(text[y]), text > np.median(text[~y]))
            for loop in range(loops):
                line: dict[str, Any] = {"dataset": dataset, "model": model, "loops": loop + 1}
                for what, keep in (("all", y | True), ("easy", ~difficult), ("hard", difficult)):
                    line[what] = round(auc(s[keep & y, loop], s[keep & ~y, loop]), 3)
                hard.append(line)
    table("rules", summary)
    table("datasets", hard)


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else score(Path(sys.argv[2]))
