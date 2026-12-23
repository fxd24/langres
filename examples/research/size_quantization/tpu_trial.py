"""Does AnyMatch training run on a Colab TPU, and how fast? Two epochs of one research run.

Same data, seed, batches and settings as ``anymatch/train.py`` for ``full__ABT__s1``, except:
texts are padded to a few fixed widths and every batch has 32 rows, because a TPU compiles one
program per input shape. ``python tpu_trial.py DATA`` with the file of ``pack_tpu_trial.py``.
"""

import gzip
import json
import random
import sys
import time

import torch
from transformers import GPT2ForSequenceClassification, GPT2TokenizerFast

MODEL, REVISION = "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"
WIDTHS = (64, 128, 192, 256, 384, 576)
BATCH = 32


def say(**facts):
    print("RESULT " + json.dumps(facts), flush=True)


def batches(lengths, size, generator):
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


def tensors(ids, labels, pad, device, rows):
    """Fixed shape: extra rows are padding with the label -100, which the loss ignores."""
    longest = max(map(len, ids))
    width = next(w for w in WIDTHS if w >= longest)
    tokens = torch.full((rows, width), pad)
    mask = torch.zeros((rows, width), dtype=torch.long)
    mask[len(ids) :, 0] = 1
    target = torch.full((rows,), -100)
    for row, (sequence, label) in enumerate(zip(ids, labels)):
        tokens[row, : len(sequence)] = torch.tensor(sequence)
        mask[row, : len(sequence)] = 1
        target[row] = label
    return tokens.to(device), mask.to(device), target.to(device)


def main():
    data = json.load(gzip.open(sys.argv[1], "rt"))
    device = torch.accelerator.current_accelerator()
    say(torch=torch.__version__, device=str(device), memory=torch.accelerator.get_memory_info())
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL, revision=REVISION)
    pad = tokenizer.eos_token_id
    train, labels = (
        tokenizer([t for t, _ in data["train"]])["input_ids"],
        [y for _, y in data["train"]],
    )
    valid, valid_labels = (
        tokenizer([t for t, _ in data["valid"]])["input_ids"],
        [y for _, y in data["valid"]],
    )
    say(examples=len(train), valid=len(valid), longest=max(map(len, train + valid)))

    def fresh(mode):
        torch.manual_seed(1)
        model = GPT2ForSequenceClassification.from_pretrained(
            MODEL, revision=REVISION, num_labels=2
        )
        model.config.pad_token_id = pad
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        if mode == "compile":
            return model, torch.compile(model, backend="tpu", dynamic=False), optimizer
        torch.tpu.set_eager_mode(torch.tpu.EagerMode.DEFER_AND_FUSE)
        return model, model, optimizer

    def step(call, optimizer, batch):
        tokens, mask, target = tensors(
            [train[i] for i in batch], [labels[i] for i in batch], pad, device, BATCH
        )
        with torch.autocast(device.type, torch.bfloat16):
            loss = call(input_ids=tokens, attention_mask=mask, labels=target).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return loss.detach() * len(batch)

    order = batches([len(i) for i in train], BATCH, random.Random("1-0"))
    speed = {}
    for mode in ("compile", "fuse"):
        try:
            model, call, optimizer = fresh(mode)
            model.train()
            times = []
            for part in (order[:40], order[:40]):  # the second pass has no new shapes
                torch.accelerator.synchronize()
                begin = time.perf_counter()
                for batch in part:
                    step(call, optimizer, batch)
                torch.accelerator.synchronize()
                times.append(round(time.perf_counter() - begin, 2))
            speed[mode] = times[1]
            say(mode=mode, first_40_steps_s=times[0], same_40_steps_again_s=times[1])
        except Exception as error:
            say(mode=mode, error=f"{type(error).__name__}: {error}"[:900])
    if not speed:
        return
    mode = min(speed, key=speed.get)
    model, call, optimizer = fresh(mode)
    for epoch in range(2):
        begin = time.perf_counter()
        model.train()
        losses = []
        for batch in batches([len(i) for i in train], BATCH, random.Random(f"1-{epoch}")):
            losses.append(step(call, optimizer, batch))
        loss = torch.stack(losses).float().sum().item() / len(train)
        trained = time.perf_counter() - begin
        model.eval()
        yes = [0.0] * len(valid)
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
            for batch in batches([len(i) for i in valid], 128, None):
                tokens, mask, _ = tensors(
                    [valid[i] for i in batch], [0] * len(batch), pad, device, 128
                )
                logits = call(input_ids=tokens, attention_mask=mask).logits.float()
                for i, p in zip(batch, logits.softmax(-1)[:, 1].tolist()):
                    yes[i] = p
        hit = sum(1 for p, y in zip(yes, valid_labels) if p >= 0.5 and y)
        f1 = 200 * hit / max(1, sum(p >= 0.5 for p in yes) + sum(valid_labels))
        say(
            mode=mode,
            epoch=epoch,
            loss=round(loss, 5),
            valid_f1=round(f1, 3),
            train_s=round(trained, 1),
            seconds=round(time.perf_counter() - begin, 1),
            peak_gb=round(torch.accelerator.max_memory_allocated() / 1e9, 2),
        )


if __name__ == "__main__":
    main()
