"""Fine-tune GPT-2 as a yes/no classifier for one run, on the GPU box.

Needs torch and transformers, not langres. Works in chunks: after ``--minutes`` it saves a
checkpoint and exits with code 75, and the same command continues from there::

    python train.py full__ABT__s1 --box box --out out --minutes 18

Writes ``out/<run>.json`` with the training history and, per evaluation set, the ids,
probabilities and labels. Prints validation scores only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
from prompt import render_pair
from transformers import GPT2ForSequenceClassification, GPT2TokenizerFast

MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
CONTINUE = 75
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
EPOCHS = 50
PATIENCE = 6
BATCH = 32
RECORD_TOKENS = 256
# A batch with more padded tokens than this is computed in parts; the result is the same.
TRAIN_TOKENS = 4096
PREDICT_TOKENS = 16384


def read(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def f1(probabilities: list[float], labels: list[int]) -> float:
    tp = sum(1 for p, y in zip(probabilities, labels, strict=True) if p >= 0.5 and y)
    fp = sum(1 for p, y in zip(probabilities, labels, strict=True) if p >= 0.5 and not y)
    fn = sum(labels) - tp
    return 200 * tp / (2 * tp + fp + fn) if tp else 0.0


def encode(tokenizer: Any, pairs: list[tuple[str, str]]) -> tuple[list[list[int]], int]:
    """Token ids of each pair, and how many records had to be cut."""
    sides = [s for pair in pairs for s in pair]
    cut = 0
    for i, ids in enumerate(tokenizer(sides)["input_ids"]):
        if len(ids) > RECORD_TOKENS:
            sides[i] = tokenizer.decode(ids[:RECORD_TOKENS])
            cut += 1
    texts = [render_pair(a, b) for a, b in zip(sides[::2], sides[1::2], strict=True)]
    return tokenizer(texts)["input_ids"], cut


def batches(lengths: list[int], size: int, generator: random.Random | None) -> list[list[int]]:
    """Batches of similar length. With a generator, their content and order are random."""
    order = list(range(len(lengths)))
    if generator is None:
        order.sort(key=lambda i: lengths[i])
        return [order[i : i + size] for i in range(0, len(order), size)]
    generator.shuffle(order)
    out = []
    for start in range(0, len(order), size * 50):
        block = sorted(order[start : start + size * 50], key=lambda i: lengths[i])
        out += [block[i : i + size] for i in range(0, len(block), size)]
    generator.shuffle(out)
    return out


def parts(batch: list[int], lengths: list[int], limit: int) -> list[list[int]]:
    """Cut a batch so that each part fits in memory once padded."""
    size = max(1, limit // max(lengths[i] for i in batch))
    return [batch[i : i + size] for i in range(0, len(batch), size)]


def collate(ids: list[list[int]], pad: int) -> dict[str, torch.Tensor]:
    width = max(map(len, ids))
    tokens = torch.full((len(ids), width), pad)
    mask = torch.zeros((len(ids), width), dtype=torch.long)
    for row, sequence in enumerate(ids):
        tokens[row, : len(sequence)] = torch.tensor(sequence)
        mask[row, : len(sequence)] = 1
    return {"input_ids": tokens.cuda(), "attention_mask": mask.cuda()}


def predict(model: Any, ids: list[list[int]], pad: int) -> list[float]:
    model.eval()
    out = [0.0] * len(ids)
    lengths = [len(i) for i in ids]
    small = [p for b in batches(lengths, 128, None) for p in parts(b, lengths, PREDICT_TOKENS)]
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for batch in small:
            logits = model(**collate([ids[i] for i in batch], pad)).logits.float()
            for i, p in zip(batch, logits.softmax(-1)[:, 1].tolist(), strict=True):
                out[i] = round(p, 6)
    return out


def train_step(
    model: Any, optimizer: Any, ids: list[list[int]], labels: list[int], pad: int
) -> float:
    """One optimiser step on one batch. Returns the summed loss of its pairs."""
    total = 0.0
    lengths = [len(i) for i in ids]
    for part in parts(list(range(len(ids))), lengths, TRAIN_TOKENS):
        with torch.autocast("cuda", torch.bfloat16):
            loss = model(
                **collate([ids[i] for i in part], pad),
                labels=torch.tensor([labels[i] for i in part]).cuda(),
            ).loss
        (loss * len(part) / len(ids)).backward()
        total += loss.item() * len(part)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--box", type=Path, default=Path("box"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--minutes", type=float, default=18)
    parser.add_argument(
        "--smoke", type=int, default=0, help="this many examples, 2 epochs, no test"
    )
    args = parser.parse_args()
    started = time.time()
    done = args.out / f"{args.run}.json"
    if done.exists():
        return 0
    _, target, seed_text = args.run.split("__")
    seed = int(seed_text.removeprefix("s"))
    checkpoint = args.out / "checkpoints" / f"{args.run}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL, revision=REVISION)
    pad = tokenizer.eos_token_id
    train = read(args.box / "train" / f"{args.run}.json.gz")
    examples = train["examples"]
    valid = [
        row for k in train["sources"] for row in read(args.box / "pairs" / f"{k}.json.gz")["valid"]
    ]
    epochs = EPOCHS
    if args.smoke:
        random.Random(0).shuffle(examples)
        random.Random(0).shuffle(valid)
        examples, valid, epochs = examples[: args.smoke], valid[: args.smoke], 2
    ids, cut = encode(tokenizer, [(a, b) for a, b, _ in examples])
    lengths = [len(i) for i in ids]
    labels = [y for *_, y in examples]
    valid_ids, _ = encode(tokenizer, [(a, b) for _, a, b, _ in valid])
    valid_labels = [y for *_, y in valid]

    torch.manual_seed(seed)
    model = GPT2ForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=2)
    model.config.pad_token_id = pad
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history: list[dict[str, float]] = []
    best: dict[str, Any] = {"f1": -1.0, "epoch": -1, "state": None}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])

    slowest = 0.0
    while len(history) < epochs and len(history) - 1 - best["epoch"] < PATIENCE:
        begin = time.time()
        if slowest and begin - started + 1.1 * slowest > args.minutes * 60:
            state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "best": best,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            }
            torch.save(state, checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").rename(checkpoint)
            return CONTINUE
        epoch = len(history)
        model.train()
        total = 0.0
        for batch in batches(lengths, BATCH, random.Random(f"{seed}-{epoch}")):
            total += train_step(
                model, optimizer, [ids[i] for i in batch], [labels[i] for i in batch], pad
            )
        score = f1(predict(model, valid_ids, pad), valid_labels)
        slowest = max(slowest, time.time() - begin)
        history.append(
            {
                "epoch": epoch,
                "loss": round(total / len(ids), 5),
                "valid_f1": round(score, 3),
                "seconds": round(time.time() - begin, 1),
            }
        )
        print(args.run, history[-1], flush=True)
        if score > best["f1"]:
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = {"f1": score, "epoch": epoch, "state": weights}

    print(args.run, "tokens", sum(lengths), "records cut", cut, flush=True)
    print(args.run, "peak MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)
    if args.smoke:  # a smoke run never opens the target's file
        return 0

    # Only now, with the epoch chosen, is the target's file read, and only its test sets.
    model.load_state_dict(best["state"])
    folder = args.out.parent / "models" / args.run  # training costs time and power: keep the result
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    predictions = {}
    for name, rows in read(args.box / "pairs" / f"{target}.json.gz").items():
        if name == "valid":
            continue
        row_ids, row_cut = encode(tokenizer, [(a, b) for _, a, b, _ in rows])
        predictions[name] = {
            "ids": [r[0] for r in rows],
            "probabilities": predict(model, row_ids, pad),
            "labels": [r[3] for r in rows],
            "records_cut": row_cut,
        }
    result = {
        "run": args.run,
        "sources": train["sources"],
        "examples": len(ids),
        "records_cut": cut,
        "tokens": sum(lengths),
        "best_epoch": best["epoch"],
        "history": history,
        "predictions": predictions,
    }
    done.with_suffix(".part").write_text(json.dumps(result))
    done.with_suffix(".part").rename(done)
    checkpoint.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
