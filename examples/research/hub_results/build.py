"""Collect our research results in one folder for a Hugging Face dataset. Uploads nothing.

    python examples/research/hub_results/build.py OUT [--anymatch RESULTS_DIR]

Only numbers, record ids and labels go in, never the text of a record: several benchmarks have no
licence that would let us pass their records on. ``check`` fails if a file contains a column or a
value that looks like record text. The rule catalogue is the one exception: its text is
ours, apart from a few quoted words of each cited source.
Every number is read from the committed result files; the card is generated from the same tables.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from statistics import mean
from typing import Any

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
SIZE = HERE.parent / "size_quantization" / "results"
RULES = HERE.parent / "equivalence_rules" / "rules.jsonl"
DATASETS = ("abt_buy", "walmart_amazon", "wdc_computers", "amazon_google") + (
    "dblp_acm",
    "dblp_scholar",
    "fodors_zagat",
    "febrl_person",
)
LONGEST_VALUE = 40


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def methods() -> list[dict[str, Any]]:
    """One row per model, way of asking and dataset: weighted F1 on the check half."""
    rows = []

    def add(model: str, method: str, dataset: str, f1: str) -> None:
        rows.append({"model": model, "method": method, "dataset": dataset, "f1": float(f1)})

    names = {"plain": "one question", "rule": "rule in the question"} | {
        "split": "split questions",
        "fitted": "split questions, learned weights",
    }
    for folder, suffix in (("split_questions", "2B"), ("split_questions_9b", "9B, 4-bit")):
        for r in read(RESULTS / folder / "datasets.csv"):
            for column, name in names.items():
                add(f"{r['model'].capitalize()} {suffix}", name, r["dataset"], r[column])
    for r in read(SIZE / "full_test_datasets.csv"):
        add("Saif 2B, 4-bit", "one question", r["dataset"], r["2b_4bit_f1"])
    for r in read(RESULTS / "looped" / "repeat_f1.csv"):
        if r["dataset"] != "mean":
            add("Saif 2B", "layers 1 to 8 run twice", r["dataset"], r["repeated"])
    return rows


def predictions() -> list[dict[str, Any]]:
    rows = []
    for dataset in DATASETS:
        folder = RESULTS / "failure_map"
        half = {(r["left"], r["right"]): r["half"] for r in read(folder / f"{dataset}.halves.csv")}
        ruled = {
            m: json.loads((folder / "answers_rules" / f"{m}__{dataset}.json").read_text())["p"]
            for m in ("glide", "saif")
        }
        for r in read(folder / f"{dataset}.scores.csv"):
            key = f"{r['left']}|{r['right']}"
            rows.append(
                {"dataset": dataset, "left": r["left"], "right": r["right"], "label": r["label"]}
                | {"half": half[r["left"], r["right"]], "string": r["string"]}
                | {"glide_2b": r["glide-2b"], "saif_2b": r["saif-2b"]}
                | {f"{m}_2b_rule": p[key] for m, p in ruled.items()}
            )
    return rows


def table(rows: list[dict[str, Any]]) -> str:
    short = ["Abt-Buy", "Walmart-Amazon", "WDC", "Amazon-Google"]
    short += ["DBLP-ACM", "DBLP-Scholar", "Fodors-Zagats", "FEBRL"]
    found: dict[tuple[str, str], dict[str, float]] = {}
    for r in rows:
        found.setdefault((r["model"], r["method"]), {})[r["dataset"]] = r["f1"]
    lines = ["| Model | Method | " + " | ".join(short) + " | Mean |", "|---|---|" + "---:|" * 9]
    for (model, method), f1 in sorted(found.items(), key=lambda x: -mean(x[1].values())):
        cells = " | ".join(f"{f1[d]:.1f}" for d in DATASETS)
        lines.append(f"| {model} | {method} | {cells} | **{mean(f1.values()):.1f}** |")
    return "\n".join(lines)


def anymatch(source: Path) -> list[dict[str, Any]]:
    rows = []
    for folder, by in (("runs", "research run"), ("library", "langres")):
        for file in sorted((source / folder).glob("full__*.json")):
            _, target, seed = file.stem.split("__")
            p = json.loads(file.read_text())["predictions"]["paper_test"]
            yes = [x >= 0.5 for x in p["probabilities"]]
            hits = sum(a and b for a, b in zip(yes, p["labels"], strict=True))
            f1 = 200 * hits / (sum(yes) + sum(p["labels"]))
            rows.append({"trained_with": by, "target": target, "seed": seed[1:], "f1": f"{f1:.2f}"})
    return rows


def check(out: Path) -> None:
    for path in out.glob("*.csv"):
        for r in read(path):
            for column, value in r.items():
                if len(value) > LONGEST_VALUE:
                    raise ValueError(f"{path.name}: {column} looks like text: {len(value)} letters")
    allowed = {"README.md", "rules.jsonl"} | {p.name for p in out.glob("*.csv")}
    extra = {p.name for p in out.iterdir()} - allowed
    if extra:
        raise ValueError(f"unexpected files: {sorted(extra)}")


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True)  # a fresh folder, so nothing old is uploaded by mistake
    f1 = methods()
    write(out / "f1_by_method.csv", f1)
    write(out / "pair_scores.csv", predictions())
    write(out / "rule_following.csv", read(RESULTS / "looped" / "repeat_rules.csv"))
    write(out / "looped_model.csv", read(RESULTS / "looped" / "rules.csv"))
    shutil.copy(RULES, out / "rules.jsonl")
    configs = ["f1_by_method", "pair_scores", "rule_following", "looped_model"]
    if sys.argv[2:3] == ["--anymatch"]:
        write(out / "anymatch.csv", anymatch(Path(sys.argv[3])))
        configs.append("anymatch")
    listed = "".join(
        f"- config_name: {c}\n  data_files: {c}.csv\n" + ("  default: true\n" if not i else "")
        for i, c in enumerate(configs)
    )
    listed += "- config_name: rules\n  data_files: rules.jsonl\n"
    card = (HERE / "card.md").read_text(encoding="utf-8")
    card = card.replace("{configs}", listed.rstrip()).replace("{table}", table(f1))
    (out / "README.md").write_text(card, encoding="utf-8")
    check(out)
    for path in sorted(out.iterdir()):
        print(f"{path.stat().st_size:>9,}  {path.name}")


if __name__ == "__main__":
    main()
