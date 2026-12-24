"""Tests for the comparison of langres with the AnyMatch research run. No GPU, no download."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from examples.research.anymatch import compare as module
from examples.research.anymatch.report import TARGETS

LABELS = [1] * 20 + [0] * 80


def run(wrong: int = 0, **changes: Any) -> dict[str, Any]:
    """A run that misses the first ``wrong`` matches."""
    guess = [0.1] * wrong + [0.9] * (20 - wrong) + [0.1] * 80
    return {"ids": list(map(str, range(100))), "labels": LABELS, "probabilities": guess} | changes


def research(*wrong: int) -> module.Runs:
    return {(t, s): run(w) for t in TARGETS for s, w in zip((1, 2, 3), wrong, strict=False)}


def test_a_library_that_repeats_the_research_run_is_accepted() -> None:
    result = module.compare(research(1, 2, 1), research(1))
    assert result["accepted"] is True
    assert result["targets"]["ABT"]["between research seeds"] == [1, 0, 1]
    assert result["targets"]["ABT"]["allowed"] == 5
    assert result["rule A"]["seeds"] == [1]
    assert "Accepted: yes" in module.table(result)


def test_one_target_over_its_limit_is_enough_to_fail() -> None:
    library = research(1) | {("WDC", 1): run(7)}  # 6 pairs differ, 5 are allowed
    result = module.compare(research(1, 2, 1), library)
    assert result["targets"]["WDC"]["passes"] is False
    assert result["first check"] is True
    assert result["accepted"] is False


def test_a_small_shift_everywhere_fails_the_mean_only() -> None:
    result = module.compare(research(1, 2, 1), research(4))
    assert (result["rule A"]["passes"], result["rule B"]) == (False, True)
    assert result["accepted"] is False


def test_a_large_spread_asks_for_three_library_seeds() -> None:
    result = module.compare(research(1, 9, 1), research(1))
    assert result["rule A"]["seeds"] == [1, 2, 3]
    assert result["rule A"]["limit"] == pytest.approx(2 * (2 / 3) ** 0.5 * result["rule A"]["s"])
    assert result["rule A"]["passes"] is None and result["accepted"] is None
    assert module.compare(research(1, 9, 1), research(1, 9, 1))["accepted"] is True


def test_nothing_is_decided_before_all_research_seeds_are_there() -> None:
    result = module.compare(research(1), research(1))
    assert result["accepted"] is None and result["rule B"] is None
    assert result["targets"]["ABT"]["differ"] == 0
    assert "not decided" in module.table(result)


@pytest.mark.parametrize("change", [{"ids": ["x"] * 100}, {"labels": [0] * 100}])
def test_other_pairs_or_labels_are_a_failure(change: dict[str, Any]) -> None:
    with pytest.raises(SystemExit, match="FAILED"):
        module.compare(research(1, 1, 1), {("ABT", 1): run(1, **change)})


def test_a_run_trains_saves_loads_and_scores(
    tiny_gpt2: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from examples.research.anymatch.library_run import execute
    from langres.core.matchers import sequence_classifier

    monkeypatch.setattr(sequence_classifier, "_device", lambda torch: "cpu")
    monkeypatch.setattr(sequence_classifier, "EPOCHS", 2)
    colours = "red blue green black".split()
    rows = [
        [{"id": f"a{i}", "c": colours[i % 4]}, {"id": f"b{i}", "c": colours[(i + i % 2) % 4]},
         i % 2 == 0, str(i)]
        for i in range(40)
    ]  # fmt: skip
    value = {"seed": 1, "train": rows, "valid": {"X": rows[:10]}}
    tests = {"test": rows[:8], "paper_test": rows[:4]}
    result = execute("full__ABT__s1", value, tests, tiny_gpt2, tmp_path)
    assert list((tmp_path / "full__ABT__s1").rglob("*.safetensors"))  # the weights are kept
    execute("full__ABT__s1", value, tests, tiny_gpt2, tmp_path)
    assert len(list(tmp_path.iterdir())) == 2  # an earlier folder is moved aside, not replaced
    assert len(result["history"]) == 2 and result["best_epoch"] in (0, 1)
    assert result["predictions"]["paper_test"]["ids"] == ["0", "1", "2", "3"]
    assert result["predictions"]["paper_test"]["probabilities"] == pytest.approx(
        result["predictions"]["test"]["probabilities"][:4], abs=1e-5
    )
