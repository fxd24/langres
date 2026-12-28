"""Load one Saif size at one precision, score pairs twice, print one RESULT line.

``python worker.py SIZE PRECISION PAIRS`` with SIZE 0.8b|2b|4b|9b|27b, PRECISION full|8bit|4bit
and PAIRS a label-free file of ``failure_map.py prepare``. ``PRECISION-lean`` keeps the input
word table in main memory and only the answer rows of the output table, for small GPUs. The second pass uses other batches:
answers that differ between the passes are noise and not an effect of quantization.
"""

import gc
import json
import sys
import time
import types
from pathlib import Path

import torch
import transformers
from huggingface_hub import snapshot_download
from safetensors import safe_open

REVISIONS = {
    "2b": "7ba150ddefb31046a7449d64793497e28cfede99",
    "4b": "6afa3c2fd479ba8197eea93cd309e9ec50de8a0a",
    "9b": "6f1c077c36daf383b0d4d0da5dbc35b55b4256aa",
    "27b": "c8b377af77c25c41066e884f2153db18ffa227d9",
}
MAX_TOKENS = 8_000


def slim(model, path, ids):
    """Word vectors looked up on the CPU, and an output layer with only the rows ``ids``."""
    tensors = {}
    for file in Path(path).glob("*.safetensors"):
        with safe_open(file, "pt") as handle:
            for name in handle.keys():
                if name.endswith(("embed_tokens.weight", "lm_head.weight")):
                    tensors[name.split(".")[-2]] = handle.get_tensor(name).to(torch.bfloat16)
    words = tensors["embed_tokens"]
    rows = tensors.get("lm_head", words)[ids].cuda()

    class Words(torch.nn.Module):
        def forward(self, tokens):
            return torch.nn.functional.embedding(tokens.cpu(), words).cuda()

    class Answers(torch.nn.Module):
        def forward(self, hidden):
            return torch.nn.functional.linear(hidden.to(rows.dtype), rows)

    model.model.embed_tokens, model.lm_head = Words(), Answers()
    gc.collect()  # the old tables can sit in reference cycles
    torch.cuda.empty_cache()


def load(path, precision, lean=False):
    options = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "device_map": {"": 0}}
    if lean:
        options["device_map"] = {"model": 0, "model.embed_tokens": "cpu", "lm_head": "cpu"}
    if precision != "full":
        config = {
            "8bit": {"load_in_8bit": True, "llm_int8_skip_modules": ["lm_head"]},
            "4bit": {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": torch.bfloat16,
                "llm_int8_skip_modules": ["lm_head"],
            },
        }[precision]
        if lean:
            config["llm_int8_enable_fp32_cpu_offload"] = True
        options["quantization_config"] = transformers.BitsAndBytesConfig(**config)

    class Base:
        """Stands in for the parts of the benchmark kit that Saif's engine uses."""

        def __init__(self):
            self.torch, self.device, self.limit = torch, "cuda", 32768
            self.model_id, self.provenance = "saif", {}
            self.tok = transformers.AutoTokenizer.from_pretrained(path)
            self.model = transformers.AutoModelForCausalLM.from_pretrained(path, **options).eval()

    kit = "decision_index"
    names = (kit, f"{kit}.engines", f"{kit}.engines.base", f"{kit}.engines.transformers_engine")
    mods = {n: types.ModuleType(n) for n in names}
    mods[names[2]].Unsupported = type("Unsupported", (Exception,), {})
    mods[names[2]].text = lambda x: x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    mods[names[3]].TransformersEngine = Base
    sys.modules.update(mods)
    sys.path.insert(0, path + "/engine")
    from saif_di_panel_engine import Qwen35SoupEngine

    return Qwen35SoupEngine()


def score(engine, prompts, index, yes, max_batch):
    groups = {}
    for key, prompt in prompts:
        groups.setdefault(len(prompt), []).append((key, prompt))
    out = {}
    for length, group in groups.items():
        n = max(1, min(max_batch, MAX_TOKENS // length))
        for i in range(0, len(group), n):
            logits = engine._readout([p for _, p in group[i : i + n]])[:, index]
            p = torch.softmax(logits.float(), -1)[:, yes].tolist()
            out.update(zip([k for k, _ in group[i : i + n]], p))
    return out


def main():
    size, precision, pairs = sys.argv[1:4]
    result = {"size": size, "precision": precision, "gpu": torch.cuda.get_device_name()}
    start = time.perf_counter()
    path = snapshot_download(f"GyrTech/saif-{size}-r3", revision=REVISIONS[size])
    result["download_s"] = round(time.perf_counter() - start, 1)
    start = time.perf_counter()
    kind, _, lean = precision.partition("-")
    engine = load(path, kind, bool(lean))
    result["load_s"] = round(time.perf_counter() - start, 1)
    result["weights_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    rows = [json.loads(line) for line in Path(pairs).read_text(encoding="utf-8").splitlines()]
    q = {
        "type": "noul",
        "instructions": "Do the two records describe the same real-world product?",
        "criteria": {
            "true": "The two records describe the same real-world product.",
            "false": "The two records describe different real-world products.",
        },
    }
    _, keys, labels, shown, ids = engine._item(q)
    index, yes = torch.tensor(ids, device="cuda"), keys.index("true")
    if lean:
        result["load_peak_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        slim(engine.model, path, ids)
        torch.cuda.reset_peak_memory_stats()
        index = torch.arange(len(ids), device="cuda")
        result["weights_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    prompts = [(r["id"], engine._prompt_ids(r["state"], q, labels, shown)) for r in rows]
    result["tokens"] = sum(len(p) for _, p in prompts)
    score(engine, prompts[:32], index, yes, 32)
    torch.cuda.synchronize()
    start = time.perf_counter()
    first = score(engine, prompts, index, yes, 32)
    torch.cuda.synchronize()
    result["score_s"] = round(time.perf_counter() - start, 2)
    # The first pass also compiles kernels for each new batch shape, so time it again.
    start = time.perf_counter()
    score(engine, prompts, index, yes, 32)
    torch.cuda.synchronize()
    result["score_again_s"] = round(time.perf_counter() - start, 2)
    second = score(engine, prompts, index, yes, 5)
    result["peak_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    result["noise_max"] = max(abs(first[k] - second[k]) for k in first)
    result["noise_flips"] = sum((first[k] >= 0.5) != (second[k] >= 0.5) for k in first)
    result["p"] = {k: round(v, 5) for k, v in first.items()}
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
