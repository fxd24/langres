"""How long do free pipelines take, and how much memory? $0, about 90 seconds.

    uv run python examples/research/pipeline_speed.py

Runs each case in its own process, so peak memory belongs to that case, and writes
``results.json`` and a generated ``report.md`` to
``examples/research/results/pipeline_speed/``. Records are a prefix of the bundled
``febrl_dedup`` benchmark (10 text fields).

* **string**: ``FuzzyString().dedupe``. "bulk" is what ships. "every pair" switches the
  bulk path off, which is how langres ran before it and still runs with ``log=``, a
  calibrator or a custom component. Both must give the same clusters, or this fails.
* **embedding**: nearest neighbours, then string comparison, timed per stage. Uses
  ``all-MiniLM-L6-v2`` from the local cache. If it cannot be loaded, deterministic
  pseudo-random vectors of the same size take its place; the report then says so, and
  the embed time is not a model's.
* **stubbed matcher**: a matcher that answers at once, so what is left is the time
  langres itself adds to each pair of a model-based pipeline.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

OUT = Path(__file__).parent / "results" / "pipeline_speed"
MODEL = "all-MiniLM-L6-v2"

CASES: list[dict[str, Any]] = [
    *({"kind": "string", "path": "every pair", "records": n} for n in (500, 1000)),
    *({"kind": "string", "path": "bulk", "records": n} for n in (500, 1000, 2000, 5000)),
    # A cut that rejects nothing: the bulk path has nothing to skip.
    *(
        {"kind": "string", "path": path, "records": 500, "threshold": 0.0}
        for path in ("every pair", "bulk")
    ),
    *({"kind": "embedding", "records": n} for n in (1000, 5000)),
    {"kind": "stub", "records": 500},
]


def peak_mb() -> float:
    """Peak memory of this process so far."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e6 if sys.platform == "darwin" else 1e3)


def load(count: int) -> tuple[type[Any], list[dict[str, Any]]]:
    from langres.data import get_benchmark

    corpus = get_benchmark("febrl_dedup").load()[0]
    return type(corpus[0]), [record.model_dump() for record in corpus[:count]]


def run_string(case: dict[str, Any]) -> dict[str, Any]:
    from langres.architectures import FuzzyString

    schema, records = load(case["records"])
    model = FuzzyString(schema=schema, threshold=case.get("threshold"))
    before = peak_mb()
    started = time.perf_counter()
    if case["path"] == "bulk":
        result = model.dedupe(records)
    else:
        with patch("langres.core._model_run.bulk_source", return_value=None):
            result = model.dedupe(records)
    seconds = time.perf_counter() - started
    clusters = json.dumps([sorted(cluster) for cluster in result])
    return {
        "seconds": seconds,
        "memory_before_mb": before,
        "threshold": result.threshold,
        "clusters": len(result),
        "clusters_sha256": hashlib.sha256(clusters.encode()).hexdigest(),
    }


def load_embedder() -> tuple[Any, str]:
    from langres.core.embeddings import FakeEmbedder, SentenceTransformerEmbedder

    try:
        embedder: Any = SentenceTransformerEmbedder(MODEL, local_files_only=True)
        embedder.encode(["warm up"])
    except Exception as exc:  # any load failure means the same here: use the stand-in
        print(f"  {MODEL} did not load ({type(exc).__name__}), using stand-in vectors")
        return FakeEmbedder(embedding_dim=384), f"stand-in vectors, {MODEL} did not load"
    return embedder, MODEL


def run_embedding(case: dict[str, Any]) -> dict[str, Any]:
    from langres.core.blockers import VectorBlocker
    from langres.core.clusterer import Clusterer
    from langres.core.comparators import StringComparator
    from langres.core.indexes import FAISSIndex
    from langres.core.matchers import WeightedAverageMatcher
    from langres.core.resolver import ERModel

    schema, records = load(case["records"])
    embedder, name = load_embedder()
    encode = embedder.encode
    embed_seconds = 0.0

    def timed_encode(*args: Any, **kwargs: Any) -> Any:
        nonlocal embed_seconds
        started = time.perf_counter()
        try:
            return encode(*args, **kwargs)
        finally:
            embed_seconds += time.perf_counter() - started

    embedder.encode = timed_encode
    fields = [field for field in schema.model_fields if field != "id"]
    comparator: StringComparator[Any] = StringComparator.from_schema(schema)
    model = ERModel(
        blocker=VectorBlocker(
            schema=schema,
            text_field_extractor=lambda r: " ".join(getattr(r, f) or "" for f in fields),
            vector_index=FAISSIndex(embedder=embedder, metric="cosine"),
            k_neighbors=10,
        ),
        comparator=comparator,
        matcher=WeightedAverageMatcher(comparator.feature_specs),
        clusterer=Clusterer(threshold=0.7),
    )
    before = peak_mb()
    source, *scoring = model._stages()
    marks = [time.perf_counter()]
    source.prepare(records)  # type: ignore[union-attr]
    pairs: Any = source.forward(records)  # type: ignore[arg-type]
    blocked = len(pairs)
    marks.append(time.perf_counter())
    for stage in scoring:
        pairs = stage.forward(pairs)
    marks.append(time.perf_counter())
    clusters = model._cluster(pairs)
    marks.append(time.perf_counter())
    return {
        "embedder": name,
        "pairs": blocked,
        "clusters": len(clusters),
        "memory_before_mb": before,
        "seconds": marks[3] - marks[0],
        "stages": {
            "embed": embed_seconds,
            "search": marks[1] - marks[0] - embed_seconds,
            "compare_and_score": marks[2] - marks[1],
            "cluster": marks[3] - marks[2],
        },
    }


def run_stub(case: dict[str, Any]) -> dict[str, Any]:
    from langres.core.blockers import AllPairsBlocker
    from langres.core.clusterer import Clusterer
    from langres.core.matcher import Matcher
    from langres.core.models import PairwiseJudgement
    from langres.core.resolver import ERModel

    class SameSurname(Matcher[Any]):
        def forward(self, candidates: Iterator[Any]) -> Iterator[PairwiseJudgement]:
            for pair in candidates:
                yield PairwiseJudgement(
                    left_id=pair.left.id,
                    right_id=pair.right.id,
                    decision=pair.left.surname == pair.right.surname,
                    score_type="prob_llm",
                    decision_step="stub",
                    provenance={"cost_usd": 0.0},
                )

    schema, records = load(case["records"])
    model = ERModel(
        blocker=AllPairsBlocker(schema=schema),
        comparator=None,
        matcher=SameSurname(),
        clusterer=Clusterer(threshold=0.5),
    )
    before = peak_mb()
    started = time.perf_counter()
    clusters = model.dedupe(records)
    return {
        "seconds": time.perf_counter() - started,
        "memory_before_mb": before,
        "clusters": len(clusters),
    }


RUNNERS = {"string": run_string, "embedding": run_embedding, "stub": run_stub}


def measure(case: dict[str, Any]) -> dict[str, Any]:
    """Run one case in a fresh process, on one core."""
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    done = subprocess.run(
        [sys.executable, __file__, "--case", json.dumps(case)],
        env=env,
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(f"case {case} failed:\n{done.stderr[-3000:]}")
    result: dict[str, Any] = json.loads(done.stdout.splitlines()[-1])
    print(f"  {case}: {result['seconds']:.2f} s, {result['peak_memory_mb']:,.0f} MB", flush=True)
    return result


def check_same_clusters(results: list[dict[str, Any]]) -> None:
    """Both string paths must agree wherever both were run."""
    seen: dict[tuple[int, float], str] = {}
    for result in results:
        if result["kind"] == "string":
            key = (result["records"], result["threshold"])
            if seen.setdefault(key, result["clusters_sha256"]) != result["clusters_sha256"]:
                raise RuntimeError(f"the two paths gave different clusters for {key}")


def report(data: dict[str, Any]) -> str:
    results = data["results"]
    strings = [r for r in results if r["kind"] == "string"]
    default = strings[0]["threshold"]
    embeddings = [r for r in results if r["kind"] == "embedding"]
    stub = next(r for r in results if r["kind"] == "stub")
    all_pairs = lambda r: r["records"] * (r["records"] - 1) // 2  # noqa: E731
    memory = lambda r: f"{r['peak_memory_mb']:,.0f} MB"  # noqa: E731

    lines = [
        "# Pipeline speed",
        "",
        "Generated by `examples/research/pipeline_speed.py` from `results.json`.",
        "Do not edit by hand.",
        "",
        f"{data['machine']}, Python {data['python']}, one core, one run per case. Records are",
        "the first N of `febrl_dedup` (10 text fields). Memory is the peak of the whole",
        "process, including Python, langres and the loaded data.",
        "",
        "## String pipeline: `FuzzyString().dedupe`",
        "",
        "| Records | Pairs | Every pair built | Bulk (shipped) |",
        "|---:|---:|---|---|",
    ]

    def string_row(count: int, threshold: float) -> str:
        cells = {
            r["path"]: f"{r['seconds']:.2f} s, {memory(r)}"
            for r in strings
            if (r["records"], r["threshold"]) == (count, threshold)
        }
        pairs = count * (count - 1) // 2
        every, bulk = (cells.get(path, "not run") for path in ("every pair", "bulk"))
        return f"| {count:,} | {pairs:,} | {every} | {bulk} |"

    counts = sorted({r["records"] for r in strings if r["threshold"] == default})
    lines += [string_row(count, default) for count in counts]
    lines += [
        "",
        f"Threshold {default}. Where both ran, the clusters were identical (checked by the",
        "script). With a threshold of 0 no pair can be skipped, and the bulk path has no",
        "advantage:",
        "",
        "| Records | Pairs | Every pair built | Bulk (shipped) |",
        "|---:|---:|---|---|",
    ]
    lines += [
        string_row(count, 0.0)
        for count in sorted({r["records"] for r in strings if r["threshold"] == 0.0})
    ]
    lines += [
        "",
        "## Embedding pipeline",
        "",
        "10 nearest neighbours (FAISS), then the same string comparison.",
        "",
        "| Records | Pairs | Embed | Search | Compare and score | Cluster | Peak memory |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in embeddings:
        stages = " | ".join(f"{seconds:.2f} s" for seconds in r["stages"].values())
        lines.append(f"| {r['records']:,} | {r['pairs']:,} | {stages} | {memory(r)} |")
    lines += ["", f"Embedder: {embeddings[0]['embedder']}."]
    if embeddings[0]["embedder"] != MODEL:
        lines += [
            "**The embed column is therefore not the time of a real model**, and the pairs are",
            "random neighbours. The other columns are real work on that many pairs.",
        ]
    lines += [
        "",
        "## Stubbed matcher",
        "",
        f"All pairs of {stub['records']:,} records with a matcher that answers at once:",
        f"{stub['seconds']:.2f} s and {memory(stub)} for {all_pairs(stub):,} pairs, or",
        f"{stub['seconds'] / all_pairs(stub) * 1e6:.0f} microseconds per pair. That is what langres",
        "adds to each pair sent to a model.",
        "",
    ]
    return "\n".join(lines)


def machine() -> str:
    if sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    return platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=OUT, help="where to write the results")
    parser.add_argument("--report-only", action="store_true", help="rebuild report.md only")
    args = parser.parse_args()

    if args.case:
        case = json.loads(args.case)
        result = RUNNERS[case["kind"]](case)
        print(json.dumps({**case, **result, "peak_memory_mb": peak_mb()}))
        return

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "results.json"
    if not args.report_only:
        results = [measure(case) for case in CASES]
        check_same_clusters(results)
        data = {
            "machine": machine(),
            "python": platform.python_version(),
            "results": results,
        }
        path.write_text(json.dumps(data, indent=2) + "\n")
    (args.out / "report.md").write_text(report(json.loads(path.read_text())))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
