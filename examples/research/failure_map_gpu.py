"""Score the failure-map pairs with Glide 2B or Saif 2B. Runs on the GPU machine only.

Usage: ``python failure_map_gpu.py glide|saif IN_DIR OUT_DIR``. ``IN_DIR`` holds the label-free
files of ``failure_map.py prepare``. Needs torch and each model's own code, not langres.
A dataset whose output exists is skipped, so an interrupted run can be repeated.
"""

from __future__ import annotations

import json
import sys
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download

MODELS = {
    "glide": ("fastino/GLiDE-2B", "742ba093a930f229c0e01622aa1c421dc9e2b70b"),
    "saif": ("GyrTech/saif-2b-r3", "7ba150ddefb31046a7449d64793497e28cfede99"),
}
MAX_BATCH = 32
#: A batch holds at most this many characters or tokens, so long records use small batches.
MAX_CHARS, MAX_TOKENS = 24_000, 8_000


def question(noun: str) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": f"Do the two records describe the same real-world {noun}?",
        "criteria": {
            "true": f"The two records describe the same real-world {noun}.",
            "false": f"The two records describe different real-world {noun}s."
            if noun != "person"
            else "The two records describe different real-world people.",
        },
    }


def glide(path: str, rows: list[dict[str, Any]]) -> Iterator[tuple[str, float]]:
    global _model
    if _model is None:
        sys.path.insert(0, path)
        from glide import Glide

        _model = Glide.from_pretrained(path, vision=False)
    q = {"match": question(rows[0]["noun"])}
    rows = sorted(rows, key=lambda r: len(r["state"]), reverse=True)
    while rows:
        n = max(1, min(MAX_BATCH, MAX_CHARS // len(rows[0]["state"])))
        batch, rows = rows[:n], rows[n:]
        answers = _model.decide_batch([{"state": r["state"], "questions": q} for r in batch])
        for r, a in zip(batch, answers, strict=True):
            yield r["id"], a["answers"]["match"]["noul"]


def load_saif(path: str) -> Any:
    """Saif's engine expects a benchmark kit; this stands in for the parts it uses."""
    import transformers

    class Base:
        def __init__(self) -> None:
            self.torch, self.device, self.limit = torch, "cuda", 32768
            self.model_id, self.provenance = "saif", {}
            self.tok = transformers.AutoTokenizer.from_pretrained(path)
            self.model = (
                transformers.AutoModelForCausalLM.from_pretrained(
                    path, dtype=torch.bfloat16, attn_implementation="sdpa"
                )
                .to("cuda")
                .eval()
            )

    kit = "decision_index"
    names = (kit, f"{kit}.engines", f"{kit}.engines.base", f"{kit}.engines.transformers_engine")
    mods: dict[str, Any] = {n: types.ModuleType(n) for n in names}
    mods[names[2]].Unsupported = type("Unsupported", (Exception,), {})
    mods[names[2]].text = lambda x: x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    mods[names[3]].TransformersEngine = Base
    sys.modules.update(mods)
    sys.path.insert(0, path + "/engine")
    from saif_di_panel_engine import Qwen35SoupEngine

    return Qwen35SoupEngine()


def saif(path: str, rows: list[dict[str, Any]]) -> Iterator[tuple[str, float]]:
    global _model
    if _model is None:
        _model = load_saif(path)
    q = question(rows[0]["noun"])
    _, keys, labels, shown, ids = _model._item(q)
    index, yes = torch.tensor(ids, device="cuda"), keys.index("true")
    same_length: dict[int, list[tuple[str, Any]]] = {}
    for r in rows:
        prompt = _model._prompt_ids(r["state"], q, labels, shown)
        same_length.setdefault(len(prompt), []).append((r["id"], prompt))
    for length, group in same_length.items():
        n = max(1, min(MAX_BATCH, MAX_TOKENS // length))
        for i in range(0, len(group), n):
            out = _model._readout([p for _, p in group[i : i + n]])[:, index]
            p_yes = torch.softmax(out, -1)[:, yes].tolist()
            yield from zip([k for k, _ in group[i : i + n]], p_yes, strict=True)


_model: Any = None


def main() -> None:
    name, source, target = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    repo, revision = MODELS[name]
    path = snapshot_download(repo, revision=revision)
    target.mkdir(parents=True, exist_ok=True)
    for file in sorted(source.glob("*.jsonl")):
        out = target / f"{name}__{file.stem}.json"
        if out.exists():
            continue
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        if any("label" in r for r in rows):
            raise RuntimeError(f"{file} contains labels")
        start = time.perf_counter()
        p = dict({"glide": glide, "saif": saif}[name](path, rows))
        if set(p) != {r["id"] for r in rows} or not all(0 <= v <= 1 for v in p.values()):
            raise RuntimeError(f"{file}: missing or invalid answers")
        seconds = round(time.perf_counter() - start, 1)
        meta = {"model": repo, "revision": revision, "question": question(rows[0]["noun"])}
        out.write_text(json.dumps({**meta, "seconds": seconds, "p": p}))
        peak = torch.cuda.max_memory_reserved() >> 20
        print(f"{name} {file.stem} {len(rows)} pairs {seconds}s peak {peak} MiB", flush=True)
    print("DONE", name, flush=True)


if __name__ == "__main__":
    main()
