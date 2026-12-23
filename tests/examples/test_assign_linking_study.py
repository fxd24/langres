"""Behavior of the ``assign`` linking study, on made-up records and without a download."""

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

from langres.data.profile_accretion import StreamBlock, StreamRecord, score_stream

SCRIPT = Path(__file__).parents[2] / "examples" / "research" / "assign_linking_study.py"


@pytest.fixture(scope="module")
def study() -> ModuleType:
    spec = importlib.util.spec_from_file_location("assign_linking_study", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def block(*records: tuple[str, str]) -> StreamBlock:
    return StreamBlock(
        name="b", records=tuple(StreamRecord(text=text, entity=entity) for text, entity in records)
    )


STREAM = block(
    ("ALPHA | PARIS 75001", "a"),
    ("ALPHA | LYON 69001", "a"),
    ("ALPHA WORKS | LYON 69001", "b"),
    ("ZEBRA | NICE 06000", "c"),
    ("ALPHA | PARIS 75001", "a"),
)


def test_choose_rules(study: ModuleType) -> None:
    rule = study.Setting(threshold=0.7)
    assert study.choose([], [], rule) == -1
    assert study.choose([0.7, 0.9, 0.9], [1, 1, 1], rule) == 1
    assert study.choose([0.7, 0.9, 0.9], [1, 1, 1], rule._replace(pick="oldest")) == 0
    assert study.choose([0.6], [1], rule) == -1
    assert study.choose([0.8, 0.9], [1, 1], rule._replace(margin=0.2)) == -1
    assert study.choose([0.8, 0.9], [1, 1], rule._replace(margin=0.2, unsure_from=0.5)) is None
    assert study.choose([0.6], [1], rule._replace(unsure_from=0.5)) is None
    assert study.choose([0.4], [1], rule._replace(unsure_from=0.5)) == -1


def test_tightened_bar_grows_with_size_but_allows_an_exact_match(study: ModuleType) -> None:
    rule = study.Setting(threshold=0.7, tighten=0.1)
    assert study.choose([0.75], [1], rule) == 0
    assert study.choose([0.75], [2], rule) == -1
    assert study.choose([1.0], [1024], rule) == 0


def test_a_threshold_above_one_never_links(study: ModuleType) -> None:
    counts = study.link_block(study.BlockScores(STREAM), study.FIXED["always new"])
    assert (counts.false_merges, counts.missed) == (0, 2)


@pytest.mark.parametrize("chosen", [[0, 1, 1, 2, 0], [0, 0, 0, 0, 0], [0, 1, 2, 3, 4]])
def test_tally_agrees_with_the_library_scorer(study: ModuleType, chosen: Sequence[int]) -> None:
    ours = study.total([study.tally([r.entity for r in STREAM.records], chosen, [False] * 5)])
    theirs = score_stream([STREAM], [chosen])
    assert ours["false_merges"] == theirs.false_merges
    assert ours["missed"] == theirs.missed_links
    for key in ("precision", "recall", "f1"):
        assert ours[f"bcubed_{key}"] == pytest.approx(theirs.bcubed[key], abs=1e-4)


def test_unsure_records_are_settled_or_parked(study: ModuleType) -> None:
    always_ask = study.Setting(threshold=2.0, unsure_from=0.0)
    scores = study.BlockScores(STREAM)
    answered = study.link_block(scores, always_ask, answer=True)
    assert (answered.false_merges, answered.missed, answered.reviewed) == (0, 0, 4)
    parked = study.link_block(scores, always_ask, answer=False)
    assert (parked.false_merges, parked.missed) == (0, 2)


def test_cross_validation_never_uses_the_left_out_fold(study: ModuleType) -> None:
    def row(missed: int) -> object:
        return study.Counts(10, 0, missed, 0, 10.0, 10.0)

    # "x" is best on every block except the one in fold 0, where only "y" is.
    table = {"x": [row(9), *[row(0)] * 4], "y": [row(0), *[row(1)] * 4]}
    result, rows = study.cross_validate(table, list(range(5)), limit=0.1)
    assert rows[0].missed == 9
    assert result["missed"] >= 9
    assert study.cross_validate(table, list(range(5)), limit=-1) is None


def test_confirm_applies_both_conditions(
    study: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = [study.BlockScores(STREAM)] * 3
    outcome = study.confirm(scores)
    assert outcome["baseline"]["arrivals"] == 15
    assert outcome["success"] is (outcome["candidate"]["missed"] < outcome["baseline"]["missed"])
    monkeypatch.setattr(study, "MAX_EXTRA_FALSE_MERGES", -1.0)
    assert study.confirm(scores)["success"] is False
