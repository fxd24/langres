"""Pack one AnyMatch run for ``tpu_trial.py``: training and validation texts, never test sets.

``python pack_tpu_trial.py ANYMATCH_DIR BOX_DIR OUT`` (the research code and its built data).
"""

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from prompt import render_pair  # noqa: E402
from train import MODEL, RECORD_TOKENS, REVISION, read  # noqa: E402
from transformers import GPT2TokenizerFast  # noqa: E402

box = Path(sys.argv[2])
tokenizer = GPT2TokenizerFast.from_pretrained(MODEL, revision=REVISION)


def texts(pairs):
    sides = [s for pair in pairs for s in pair]
    for i, ids in enumerate(tokenizer(sides)["input_ids"]):
        if len(ids) > RECORD_TOKENS:
            sides[i] = tokenizer.decode(ids[:RECORD_TOKENS])
    return [render_pair(a, b) for a, b in zip(sides[::2], sides[1::2])]


run = read(box / "train" / "full__ABT__s1.json.gz")
train = run["examples"]
valid = [r for k in run["sources"] for r in read(box / "pairs" / f"{k}.json.gz")["valid"]]
out = {
    "train": list(zip(texts([(a, b) for a, b, _ in train]), [y for *_, y in train])),
    "valid": list(zip(texts([(a, b) for _, a, b, _ in valid]), [y for *_, y in valid])),
}
with gzip.open(sys.argv[3], "wt", encoding="utf-8") as handle:
    json.dump(out, handle)
print(len(train), len(valid), Path(sys.argv[3]).stat().st_size)
