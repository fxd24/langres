"""How often would the acceptance rule of the design reject a correct library?

Worst case: the library run behaves like just another seed. Simulated F1 scores, no real ones.
Writes ``results/tolerance_check.json``. Needs numpy only.
"""

import json
from pathlib import Path

import numpy as np

RUNS = 200_000
NOISE = {
    "equal noise": np.ones(9),
    "three noisy targets": np.array([1, 1, 5, 0.3, 0.7, 3, 3, 1, 1]),
}


def main() -> None:
    random = np.random.default_rng(1)
    out: dict[str, dict[str, float]] = {}
    for name, sd in NOISE.items():
        research = random.normal(size=(RUNS, 3, 9)) * sd
        library = random.normal(size=(RUNS, 3, 9)) * sd
        spread = np.sqrt(research.var(1, ddof=1).sum(1)) / 9
        outside = np.abs(library[:, 0] - research[:, 0]) > np.ptp(research, axis=1)
        rejected = {
            "one given target outside its range of three seeds": outside.mean(),
            "any of nine targets outside its range": outside.any(1).mean(),
        }
        for seeds in (1, 3):
            gap = library[:, :seeds].mean((1, 2)) - research[:, :seeds].mean((1, 2))
            limit = 2 * np.sqrt(2 / seeds) * spread
            rejected[f"rule on the mean, {seeds} seed(s)"] = (np.abs(gap) > limit).mean()
        out[name] = {k: round(float(v), 3) for k, v in rejected.items()}
    path = Path(__file__).with_name("results") / "tolerance_check.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
