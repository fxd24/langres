"""Put finished runs into a local Trackio project, from their result files.

    python examples/research/anymatch/track.py RESULTS_DIR... [--project anymatch]

Each folder name becomes part of the run name. A run that is already in the project is skipped, so
the command can be repeated. Nothing leaves this computer. Look at it with
``trackio show --project anymatch``.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import trackio
from trackio.sqlite_storage import SQLiteStorage


def f1(p: dict[str, Any]) -> float:
    """F1 in percent at the fixed cutoff 0.5."""
    yes = [x >= 0.5 for x in p["probabilities"]]
    hits = sum(a and bool(b) for a, b in zip(yes, p["labels"], strict=True))
    return 200 * hits / (sum(yes) + sum(p["labels"])) if hits else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--project", default="anymatch")
    args = parser.parse_args()
    known = set(SQLiteStorage.get_runs(args.project))
    for folder in args.folders:
        for file in sorted(folder.glob("*__*__s*.json")):
            name = f"{folder.name}/{file.stem}"
            if name in known:
                continue
            result = json.loads(file.read_text())
            variant, target, seed = file.stem.split("__")
            config = {"variant": variant, "target": target, "seed": int(seed[1:])}
            config |= {"trained_by": folder.name, "examples": result["examples"]}
            trackio.init(args.project, name=name, config=config, embed=False, auto_log_gpu=False)
            for epoch in result["history"]:
                trackio.log({k: v for k, v in epoch.items() if k != "epoch"}, step=epoch["epoch"])
            scores = {f"test_f1/{k}": round(f1(p), 2) for k, p in result["predictions"].items()}
            trackio.log(scores | {"best_epoch": result["best_epoch"]}, step=result["best_epoch"])
            trackio.finish()
    runs = SQLiteStorage.get_runs(args.project)
    print(f"{len(runs)} runs in project {args.project}, {len(set(runs) - known)} new")


if __name__ == "__main__":
    main()
