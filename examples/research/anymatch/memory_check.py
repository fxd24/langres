"""Peak GPU memory on the longest batches that any run can meet. Prints no scores.

Takes the longest texts from the training files and the evaluation sets of all nine
datasets, does two training steps on the 32 longest and one prediction on the 128 longest::

    python memory_check.py
"""

from __future__ import annotations

from pathlib import Path

import torch
from train import (
    BATCH,
    LEARNING_RATE,
    MODEL,
    REVISION,
    WEIGHT_DECAY,
    encode,
    predict,
    read,
    train_step,
)
from transformers import GPT2ForSequenceClassification, GPT2TokenizerFast


def main() -> None:
    texts = {
        (a, b)
        for path in Path("box/train").glob("*__s1.json.gz")
        for a, b, _ in read(path)["examples"]
    } | {
        (a, b)
        for path in Path("box/pairs").glob("*.json.gz")
        for rows in read(path).values()
        for _, a, b, _ in rows
    }
    longest = sorted(texts, key=lambda t: len(t[0]) + len(t[1]), reverse=True)[:5000]
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL, revision=REVISION)
    pad = tokenizer.eos_token_id
    ids = sorted(encode(tokenizer, longest)[0], key=len, reverse=True)
    model = GPT2ForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=2)
    model.config.pad_token_id = pad
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    model.train()
    for _ in range(2):
        train_step(model, optimizer, ids[:BATCH], [0, 1] * (BATCH // 2), pad)
    print("longest", len(ids[0]), "tokens; train peak MiB", torch.cuda.max_memory_allocated() >> 20)
    torch.cuda.reset_peak_memory_stats()
    predict(model, ids[:128], pad)
    print("predict peak MiB", torch.cuda.max_memory_allocated() >> 20)
    print("reserved peak MiB", torch.cuda.max_memory_reserved() >> 20)


if __name__ == "__main__":
    main()
