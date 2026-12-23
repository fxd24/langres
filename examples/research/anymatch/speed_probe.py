"""Measure what the first example of the design proposal costs, and check three of its claims.

Real records (the two Abt-Buy tables), real candidate search, GPT-2 with an untrained
classification layer, which is as fast as a trained one. No label is read here except in
``labels_as_input``, which reads train splits only. Writes ``results/speed_probe.json``::

    uv run --extra trained --extra semantic python -m examples.research.anymatch.speed_probe
"""

from __future__ import annotations

import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from langres.core.blockers.vector import VectorBlocker
from langres.core.clusterer import Clusterer
from langres.core.comparators import StringComparator
from langres.core.embeddings import SentenceTransformerEmbedder
from langres.core.indexes.vector_index import FAISSIndex
from langres.core.matchers.weighted_average import WeightedAverageMatcher
from langres.core.model_ref import DEFAULT_EMBEDDING_MODEL
from langres.core.resolver import Resolver
from langres.curation.harvest import Correction, align_pairs
from langres.data import _benchmark_utils as _bu

from examples.research.anymatch.data import TARGETS, input_columns, load, to_candidates
from examples.research.anymatch.prompt import render_pair, serialize_record

OUT = Path(__file__).with_name("results") / "speed_probe.json"
MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


class Product(BaseModel):
    id: str
    name: str | None = None
    description: str | None = None
    price: str | None = None


def explicit() -> Resolver:
    """The same pipeline as ``matcher="embedding"``, with a text extractor that has a name."""
    comparator: StringComparator[Any] = StringComparator.from_schema(Product)
    return Resolver(
        blocker=VectorBlocker(
            vector_index=FAISSIndex(
                embedder=SentenceTransformerEmbedder(DEFAULT_EMBEDDING_MODEL), metric="cosine"
            ),
            schema=Product,
            text_field_extractor="concat_comparable_fields",
            k_neighbors=10,
        ),
        comparator=comparator,
        matcher=WeightedAverageMatcher(feature_specs=comparator.feature_specs),
        clusterer=Clusterer(threshold=0.5),
    )


def saves(model: Resolver) -> str:
    with tempfile.TemporaryDirectory() as folder:
        try:
            model.save(folder)
        except ValueError as exc:
            return f"ValueError: {str(exc)[:90]}"
    return "ok"


def classify(texts: list[str], device: str) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, num_labels=2
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device).eval()
    start = time.perf_counter()
    ordered = sorted(texts, key=len)
    tokens = 0
    with torch.inference_mode():
        for i in range(0, len(ordered), 32):
            batch = tokenizer(
                ordered[i : i + 32], padding=True, truncation=True, max_length=600,
                return_tensors="pt",
            ).to(device)  # fmt: skip
            tokens += int(batch["attention_mask"].sum())
            model(**batch).logits.cpu()
    seconds = time.perf_counter() - start
    return {
        "device": device,
        "pairs": len(texts),
        "tokens_per_pair": round(tokens / len(texts)),
        "seconds": round(seconds, 1),
        "pairs_per_second": round(len(texts) / seconds, 1),
    }


def labels_as_input() -> dict[str, Any]:
    """Do records plus labels, joined by ``align_pairs``, give the research script's pairs?"""
    out = {}
    for key in TARGETS:
        data = load(key)
        expected = to_candidates(data.train, input_columns(data), key)
        labels = [Correction(left_id=c.left.id, right_id=c.right.id, label=y) for c, y in expected]
        got = align_pairs([c for c, _ in expected], labels).train
        out[key] = {
            "pairs": len(expected),
            "distinct_ids": len({c.left.id for c, _ in expected}),
            "same_pairs_and_order": [(c.left.id, c.right.id, y) for c, y in expected]
            == [
                (c.left.id, c.right.id, y) for c, y in zip(got.candidates, got.labels, strict=True)
            ],
        }
    return out


def main() -> None:
    package = "langres.data.datasets.abt_buy"
    records = [
        {**row, "id": f"{side}{row['id']}"}
        for side in ("tableA", "tableB")
        for row in _bu.read_csv_rows(package, f"{side}.csv")
    ]
    out: dict[str, Any] = {
        "records": len(records),
        "all_pairs": len(records) * (len(records) - 1) // 2,
    }
    short = Resolver.from_schema(Product, matcher="embedding", threshold=0.5)
    start = time.perf_counter()
    candidates = short.candidates(records)
    out["vector_search"] = {
        "pairs": len(candidates),
        "seconds_with_model_load": round(time.perf_counter() - start, 1),
    }
    out["save matcher='embedding'"] = saves(short)
    model = explicit()
    out["explicit pipeline gives the same pairs"] = {
        (c.left.id, c.right.id) for c in model.candidates(records)
    } == {(c.left.id, c.right.id) for c in candidates}
    out["save explicit pipeline"] = saves(model)

    fields = [f for f in Product.model_fields if f != "id"]
    texts = [
        render_pair(*(serialize_record([getattr(r, f) for f in fields]) for r in (c.left, c.right)))
        for c in random.Random(0).sample(candidates, 1000)
    ]
    out["gpt2_mac"] = classify(texts, "mps" if torch.backends.mps.is_available() else "cpu")
    out["labels_as_input"] = labels_as_input()
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
