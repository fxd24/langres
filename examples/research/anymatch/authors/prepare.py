"""Rebuild the inputs of the AnyMatch authors with their own notebook.

Their repository (github.com/Jantory/anymatch) has no licence, so nothing of it is in langres. This
script reads the functions out of a local clone and calls them unchanged:

    python prepare.py REPO RAW inputs    # test samples and WDC files, needs langres
    python prepare.py REPO RAW rows      # record pairs and attribute pairs
    python prepare.py REPO RAW automl    # which matches AutoGluon gets wrong, needs autogluon

``RAW`` holds one folder per DeepMatcher dataset with its five original files. The authors read
their test samples and WDC from pickle files. A pickle can run code when it is opened, so we do not
download theirs: ``inputs`` writes them from our own pairs, which ``data.py`` checks against the
prompts published by MatchGPT.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

RAW_NAMES = {"ABT": "abt_buy", "AMGO": "amazon_google", "DBAC": "dblp_acm"} | {
    "DBGO": "dblp_scholar",
    "WAAM": "walmart_amazon",
}


def inputs(raw: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from data import load

    def frame(pairs: Any) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {f"{c}_left": v or None for c, v in p.left.items()}
                | {f"{c}_right": v or None for c, v in p.right.items()}
                | {"label": p.label}
                for p in pairs
            ]
        )

    for key, name in RAW_NAMES.items():
        frame(load(key).paper_test).to_pickle(raw / name / "test.pkl.gz")
    (raw / "wdc").mkdir(exist_ok=True)
    wdc = load("WDC")
    for split, pairs in (("train", wdc.train), ("valid", wdc.valid), ("test", wdc.paper_test)):
        frame(pairs).to_pickle(raw / "wdc" / f"{split}.pkl.gz")


def notebook(repo: Path, *, automl: bool) -> dict[str, Any]:
    """Run the definitions of the authors' notebook. Its calls are all commented out."""
    cells = json.loads((repo / "data" / "preprocess.ipynb").read_text())["cells"]
    names: dict[str, Any] = {"os": os, "pd": pd}
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.startswith("# abt_buy"):
            continue  # that cell runs directly and repeats what a later function does
        if "autogluon" in source and not automl:
            continue
        exec(source, names)  # noqa: S102 (read before use, commit pinned in the README)
    return names


def main() -> None:
    repo, raw, step = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
    if step == "inputs":
        inputs(raw)
        return
    n = notebook(repo, automl=step == "automl")
    os.chdir(raw.parent)  # the notebook uses the folders raw, prepared and automl
    if step == "automl":
        n["prepare_automl_predictions"]()
        return
    n["prepare_magellan_row_pairs"](
        n["magellan_dirs"], n["magellan_rename_columns"], n["magellan_drop_columns"]
    )
    n["prepare_wdc_row_pairs"]("raw/wdc")
    n["prepare_test_magellan_row_pairs"](
        n["magellan_dirs"], n["test_magellan_used_columns"], n["test_magellan_rename_columns"]
    )
    n["prepare_test_wdc_row_pairs"]("raw/wdc")
    n["prepare_all_attribute_pairs"](n["dataset_names"])


if __name__ == "__main__":
    main()
