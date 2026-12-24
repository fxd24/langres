"""FAISS and torch each bring their own OpenMP; on macOS they must still work together."""

import os
import subprocess
import sys

import pytest

SCRIPT = """
import faulthandler, os
faulthandler.dump_traceback_later(90, exit=True)
from langres.core.indexes.vector_index import FAISSIndex
import faiss, numpy as np, torch
from transformers import GPT2Config, GPT2Model
x = np.random.default_rng(0).normal(size=(3000, 64)).astype("float32")
index = faiss.IndexFlatIP(64)
index.add(x)
index.search(x, 10)
model = GPT2Model(GPT2Config(n_layer=4))
model(torch.randint(0, 5000, (8, 64))).last_hidden_state.sum().backward()
print("threads", os.environ["OMP_NUM_THREADS"])
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="the conflict exists on macOS only")
def test_a_torch_model_runs_after_a_faiss_search() -> None:
    hidden = ("OMP_NUM_THREADS", "KMP_DUPLICATE_LIB_OK")
    env = {k: v for k, v in os.environ.items() if k not in hidden}
    done = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.split() == ["threads", "1"]
