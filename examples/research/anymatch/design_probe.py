"""Check what today's langres can carry of the design in
``docs/plans/20261223_anymatch_in_langres_plan.md``. A stub stands in for the model.

Needs the ``[trained]`` extra only, and litellm must NOT be installed for the third check::

    uv run --extra trained python -m examples.research.anymatch.design_probe
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel

from langres.core.matcher import Matcher
from langres.core.methods_api import Method
from langres.core.models import ERCandidate, PairwiseJudgement
from langres.core.registry import register
from langres.core.resolver import Resolver
from langres.curation.harvest import Correction, align_pairs
from langres.data.mining import flip_pairs, mine_misclassified_pairs, sample_negative_pairs

OUT = Path(__file__).with_name("results") / "design_probe.json"


class Product(BaseModel):
    id: str
    name: str | None = None
    price: str | None = None


class Song(BaseModel):
    id: str
    title: str | None = None


class OtherFinetune(Method):
    kind = "finetune"


@register("anymatch_design_probe")
class StubMatcher(Matcher[Any]):
    """Says ``score`` when all values are equal. ``score`` plays the trained weights."""

    type_name: ClassVar[str] = "anymatch_design_probe"

    def __init__(self) -> None:
        self.score = 0.0

    @property
    def config(self) -> dict[str, object]:
        return {}

    @classmethod
    def from_config(cls, config: dict[str, object]) -> StubMatcher:
        return cls()

    def save_state(self, state_dir: Path) -> None:
        (state_dir / "weights.json").write_text(json.dumps(self.score))

    def load_state(self, state_dir: Path) -> None:
        self.score = json.loads((state_dir / "weights.json").read_text())

    def forward(self, candidates: Iterator[ERCandidate[Any]]) -> Iterator[PairwiseJudgement]:
        for c in candidates:
            same = c.left.model_dump(exclude={"id"}) == c.right.model_dump(exclude={"id"})
            yield PairwiseJudgement(
                left_id=c.left.id,
                right_id=c.right.id,
                score=self.score if same else 0.0,
                score_type="calibrated_prob",
                decision_step="probe",
                provenance={},
            )


def products(n: int) -> list[dict[str, str]]:
    return [{"id": f"r{i}", "name": f"thing {i // 2}", "price": "1"} for i in range(n)]


def main() -> None:
    out: dict[str, Any] = {}
    records = products(40)
    labels = [
        Correction(left_id=f"r{i}", right_id=f"r{j}", label=i // 2 == j // 2)
        for i in range(40)
        for j in range(i + 1, 40)
    ]
    aligned = align_pairs(Resolver.from_schema(Product).candidates(records), labels, split=0.2)
    train = list(zip(aligned.train.candidates, aligned.train.labels, strict=True))
    out["split when labels connect all records"] = {
        "labels": len(labels),
        "train": len(train),
        "held_out": len(aligned.valid.labels),
    }
    out["miners on aligned pairs"] = {
        "hard matches, cap 5": len(mine_misclassified_pairs(train, cap=5)),
        "non-matches at 2:1": len(sample_negative_pairs(train)),
        "flipped": len(flip_pairs(train)),
    }
    try:
        Resolver.from_schema(Product).fit(records, pairs=labels, method=OtherFinetune())
        out["fit with another fine-tuning method"] = "accepted"
    except (ImportError, TypeError) as exc:
        out["fit with another fine-tuning method"] = f"{type(exc).__name__}: {exc}"

    matcher = StubMatcher()
    matcher.score = 0.9
    with tempfile.TemporaryDirectory() as folder:
        Resolver.from_schema(Song, matcher=matcher, threshold=0.5).save(folder)
        loaded = Resolver.load(folder)
        songs = [{"id": "1", "title": "x"}, {"id": "2", "title": "x"}, {"id": "3", "title": "y"}]
        out["saved, loaded, used with another schema"] = {
            "files": sorted(
                str(p.relative_to(folder)) for p in Path(folder).rglob("*") if p.is_file()
            ),
            "clusters": [sorted(c) for c in loaded.resolve(songs)],
        }

    timing = {}
    for n in (100, 200, 400, 800):
        start = time.perf_counter()
        pairs = len(Resolver.from_schema(Product).candidates(products(n)))
        timing[n] = {"pairs": pairs, "seconds": round(time.perf_counter() - start, 1)}
    out["all-pairs blocking, records"] = timing
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
