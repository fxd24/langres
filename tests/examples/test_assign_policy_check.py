"""The shipped ``assign`` decides like the study's own linker, on made-up records."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from langres.data.profile_accretion import StreamBlock, StreamRecord

SCRIPT = Path(__file__).parents[2] / "examples" / "research" / "assign_policy_check.py"

BLOCK = StreamBlock(
    name="b",
    records=tuple(
        StreamRecord(text=text, entity=entity)
        for text, entity in (
            ("ALPHA TOOLS | PARIS 75001", "a"),
            ("ALPHA TOOL | LYON 69001", "a"),
            ("ALPHA WORKS | LYON 69001", "b"),
            ("ZEBRA | NICE 06000", "c"),
            ("ALPHA TOOLS | PARIS 75001", "a"),
            ("ALPHA WORK | LYON 69001", "b"),
        )
    ),
)


@pytest.fixture(scope="module")
def check() -> ModuleType:
    spec = importlib.util.spec_from_file_location("assign_policy_check", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_every_setting_agrees_with_the_study(check: ModuleType) -> None:
    study = sys.modules["assign_linking_study"]
    scores = study.BlockScores(BLOCK)
    reviewed = 0
    for run in check.RUNS:
        ours = check.link(BLOCK, run)
        setting = study.FIXED["always new"]
        if run.policy is not None:
            setting = study.Setting(
                location_weight=run.location_weight,
                threshold=run.threshold,
                unsure_from=run.policy.review_from,
            )
        assert ours == study.link_block(scores, setting, answer=run.answer), run.label
        reviewed += ours.reviewed
    assert reviewed
