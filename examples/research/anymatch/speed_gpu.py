"""GPT-2 classification speed on the RTX 3070, on training texts, with the research script's predict()."""

import json
import random
import time
import torch
from pathlib import Path
from train import MODEL, REVISION, encode, predict, read
from transformers import GPT2ForSequenceClassification, GPT2TokenizerFast

rows = [r for r in read(Path("box/train/full__AMGO__s1.json.gz"))["examples"]]
rows = random.Random(0).sample(rows, 4000)
tok = GPT2TokenizerFast.from_pretrained(MODEL, revision=REVISION)
model = GPT2ForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=2)
model.config.pad_token_id = tok.eos_token_id
model.cuda()
start = time.time()
ids, _ = encode(tok, [(a, b) for a, b, _ in rows])
predict(model, ids, tok.eos_token_id)
s = time.time() - start
out = {
    "gpu": torch.cuda.get_device_name(),
    "pairs": len(ids),
    "tokens_per_pair": round(sum(map(len, ids)) / len(ids)),
    "seconds": round(s, 1),
    "pairs_per_second": round(len(ids) / s, 1),
    "torch": torch.__version__,
    "transformers": __import__("transformers").__version__,
}
Path("out_speed.json").write_text(json.dumps(out))
print(out)
