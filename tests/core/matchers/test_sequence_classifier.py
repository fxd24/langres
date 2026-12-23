"""Tests for :class:`~langres.core.matchers.sequence_classifier.SequenceClassifierMatcher`.

The base model is the ``tiny_gpt2`` fixture: no download, and a fit takes well under a second.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from langres.core.fit import SupervisedFitMixin
from langres.core.matchers import sequence_classifier as module
from langres.core.matchers.sequence_classifier import (
    SequenceClassifierMatcher,
    record_text,
    set_aside,
)
from langres.core.models import ERCandidate
from langres.core.resolver import Resolver
from langres.core.serialization import SerializableState
from langres.tracking.trackers import NoOpTracker

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


class RecordingTracker(NoOpTracker):
    def __init__(self) -> None:
        self.logged: list[tuple[int | None, dict[str, float]]] = []
        self.finished: list[str] = []

    def log_metrics(self, metrics: Any, *, step: int | None = None) -> None:
        self.logged.append((step, dict(metrics)))

    def finish(self, *, status: str) -> None:
        self.finished.append(status)


COLOURS = ["red", "blue", "green", "black", "white", "pink", "grey", "brown"]


class Item(BaseModel):
    id: str
    name: str | None = None
    price: float | None = None


def pair(a: str, b: str, left: str, right: str) -> ERCandidate[Item]:
    return ERCandidate(left=Item(id=a, name=left), right=Item(id=b, name=right), blocker_name="t")


def labelled(n: int = 40) -> list[tuple[ERCandidate[Item], bool]]:
    """Half matches (same colour), half non-matches."""
    out = []
    for i in range(n):
        same = i % 2 == 0
        left = COLOURS[i % 8]
        out.append((pair(f"a{i}", f"b{i}", left, left if same else COLOURS[(i + 3) % 8]), same))
    return out


@pytest.fixture
def base(tiny_gpt2: str) -> str:
    return tiny_gpt2


@pytest.fixture(autouse=True)
def cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same numbers on every machine."""
    monkeypatch.setattr(module, "_device", lambda torch: "cpu")


def scores(matcher: SequenceClassifierMatcher[Any], pairs: list[ERCandidate[Any]]) -> list[float]:
    return [j.score for j in matcher.forward(iter(pairs)) if j.score is not None]


# --- text -------------------------------------------------------------------------------


def test_record_text_has_values_in_schema_order_and_never_the_id() -> None:
    assert record_text(Item(id="secret", name=" red ", price=0.0)) == "COL red , COL 0.0"


@pytest.mark.parametrize("missing", [None, "", "  "])
def test_missing_values_are_written_as_not_available(missing: str | None) -> None:
    assert record_text(Item(id="1", name=missing)) == "COL N/A , COL N/A"


def test_nan_is_a_missing_value() -> None:
    assert record_text(Item(id="1", name="red", price=float("nan"))) == "COL red , COL N/A"


def test_pair_text_is_the_paper_s_question() -> None:
    text = SequenceClassifierMatcher("x").pair_text(pair("1", "2", "red", "blue"))
    assert text == (
        "Record A is <p>COL red , COL N/A </p>. Record B is <p>COL blue , COL N/A </p>. "
        "Given the attributes of the two records, are they the same?"
    )


def test_long_records_are_cut_so_that_the_question_survives(base: str) -> None:
    matcher = SequenceClassifierMatcher[Item](base)
    matcher.fit(*zip(*labelled(), strict=True))
    long = pair("1", "2", "red " * 500, "blue " * 500)
    [ids] = module._token_ids(matcher, matcher._tokenizer, 128, [long])
    text = matcher._tokenizer.decode(ids)
    assert len(ids) <= 128
    assert text.endswith("same ?") and "red" in text and "blue" in text


# --- setting pairs aside -------------------------------------------------------------------


def test_set_aside_takes_a_tenth_of_each_kind_and_loses_nothing() -> None:
    pairs = labelled(200)
    rest, held = set_aside(pairs, seed=1)
    assert [sum(y for _, y in held), len(held)] == [10, 20]
    assert len(rest) == 180
    assert set_aside(pairs, seed=1) == (rest, held)
    assert set_aside(pairs, seed=2)[1] != held


def test_set_aside_keeps_a_pair_and_its_copies_together() -> None:
    pairs = labelled(20)
    flipped = [(pair(c.right.id, c.left.id, "x", "y"), label) for c, label in pairs]
    rest, held = set_aside(pairs + flipped)

    def keys(some: list[tuple[ERCandidate[Item], bool]]) -> set[frozenset[str]]:
        return {frozenset({c.left.id, c.right.id}) for c, _ in some}

    assert len(held) == 4  # one match, one non-match, each with its copy
    assert not keys(rest) & keys(held)


def test_set_aside_works_when_all_records_are_connected() -> None:
    pairs = [(pair("hub", f"b{i}", "red", "red"), i % 2 == 0) for i in range(20)]
    rest, held = set_aside(pairs)
    assert (len(rest), len(held)) == (18, 2)


def test_set_aside_trains_on_the_only_match() -> None:
    pairs = [(c, i == 0) for i, (c, _) in enumerate(labelled(20))]
    rest, held = set_aside(pairs)
    assert sum(y for _, y in rest) == 1
    assert sum(y for _, y in held) == 0


# --- fit ---------------------------------------------------------------------------------


def test_implements_the_optional_contracts() -> None:
    matcher = SequenceClassifierMatcher[Item]("x")
    assert isinstance(matcher, SupervisedFitMixin)
    assert isinstance(matcher, SerializableState)


def test_learns_and_scores_in_input_order(base: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "LEARNING_RATE", 5e-3)
    monkeypatch.setattr(module, "PATIENCE", 50)
    monkeypatch.setattr(module, "PREDICT_CHUNK", 7)  # forward works in several chunks
    pairs = labelled(80)
    matcher = SequenceClassifierMatcher[Item](base)
    matcher.fit(*zip(*pairs, strict=True), valid=pairs, seed=0)
    judgements = list(matcher.forward(c for c, _ in pairs))
    assert [(j.left_id, j.right_id) for j in judgements] == [
        (c.left.id, c.right.id) for c, _ in pairs
    ]
    assert [bool(j.score and j.score >= 0.5) for j in judgements] == [y for _, y in pairs]
    assert {j.score_type for j in judgements} == {"calibrated_prob"}
    assert judgements[0].provenance == {"base": base}


def test_same_seed_gives_the_same_model(base: str) -> None:
    pairs = labelled()
    results = []
    for seed in (3, 3, 4):
        matcher = SequenceClassifierMatcher[Item](base)
        matcher.fit(*zip(*pairs, strict=True), seed=seed)
        results.append(scores(matcher, [c for c, _ in pairs]))
    assert results[0] == results[1] != results[2]


def test_a_batch_in_parts_trains_like_a_whole_batch(
    base: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without dropout the only difference is rounding."""
    from transformers import AutoModelForSequenceClassification

    def one_step(limit: int) -> Any:
        monkeypatch.setattr(module, "TRAIN_TOKENS", limit)
        torch.manual_seed(0)
        model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=2)
        model.config.pad_token_id = 1
        model.eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        ids = [[4, 13, 14, 15], [4, 13], [5, 16, 17], [5]]
        module._train_step(model, optimizer, ids, [1, 0, 1, 0], 1)
        return model.score.weight.detach()

    assert torch.allclose(one_step(4), one_step(4096), atol=1e-6)


def test_stops_early_and_keeps_the_best_epoch(base: str, monkeypatch: pytest.MonkeyPatch) -> None:
    f1 = iter([10.0, 50.0, 20.0, 50.0, 30.0])
    seen: list[Any] = []

    def fake_f1(probabilities: list[float], labels: list[bool]) -> float:
        seen.append(probabilities)
        return next(f1)

    monkeypatch.setattr(module, "PATIENCE", 3)
    monkeypatch.setattr(module, "_f1", fake_f1)
    pairs = labelled()
    matcher = SequenceClassifierMatcher[Item](base)
    matcher.fit(*zip(*pairs, strict=True), valid=pairs)
    assert len(seen) == 5  # epoch 2 was best, then three without a better one
    assert scores(matcher, [c for c, _ in pairs]) == pytest.approx(seen[1], abs=1e-6)


def test_fit_stops_after_the_last_epoch(base: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = iter(range(1, 100))
    monkeypatch.setattr(module, "EPOCHS", 2)
    monkeypatch.setattr(module, "_f1", lambda *_: float(next(calls)))
    SequenceClassifierMatcher[Item](base).fit(*zip(*labelled(), strict=True))
    assert next(calls) == 3


def test_warns_if_training_finds_no_match(
    base: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(module, "_f1", lambda *_: 0.0)
    SequenceClassifierMatcher[Item](base).fit(*zip(*labelled(), strict=True))
    assert "found none of the matches" in caplog.text


def test_f1_counts_a_probability_of_one_half_as_a_match() -> None:
    assert module._f1([0.5, 0.9, 0.1, 0.7], [True, True, True, False]) == pytest.approx(200 / 3)
    assert module._f1([0.1], [True]) == 0.0


@pytest.mark.parametrize("kind", [True, False])
def test_labels_of_one_kind_are_an_error_before_training(kind: bool) -> None:
    pairs = [(c, kind) for c, _ in labelled()]
    with pytest.raises(ValueError, match="only (matches|non-matches)"):
        SequenceClassifierMatcher[Item]("no/such-model").fit(*zip(*pairs, strict=True))


def test_nothing_to_set_aside_is_an_error_that_names_the_way_out() -> None:
    with pytest.raises(ValueError, match="early stopping.*valid="):
        SequenceClassifierMatcher[Item]("no/such-model").fit(*zip(*labelled(2), strict=True))


def test_candidates_and_labels_must_have_the_same_length() -> None:
    with pytest.raises(ValueError, match="40 candidates but 39 labels"):
        candidates, labels = zip(*labelled(), strict=True)
        SequenceClassifierMatcher[Item]("no/such-model").fit(candidates, labels[1:])


def test_scoring_before_fit_is_an_error() -> None:
    with pytest.raises(ValueError, match="fit"):
        list(SequenceClassifierMatcher[Item]("x").forward(iter([labelled()[0][0]])))


def test_missing_extra_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match=r"langres\[semantic\]"):
        SequenceClassifierMatcher[Item]("x").fit(*zip(*labelled(), strict=True))


# --- device --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_device_choice(cuda: bool, mps: bool, expected: str) -> None:
    from types import SimpleNamespace as N

    fake = N(cuda=N(is_available=lambda: cuda), backends=N(mps=N(is_available=lambda: mps)))
    assert _REAL_DEVICE(fake) == expected


_REAL_DEVICE = module._device


# --- in a pipeline, saved and loaded -----------------------------------------------------------


def test_untrained_matcher_saves_its_config_only(tmp_path: Path) -> None:
    matcher = SequenceClassifierMatcher[Item]("some/model")
    matcher.save_state(tmp_path)
    assert list(tmp_path.iterdir()) == []
    assert SequenceClassifierMatcher.from_config(matcher.config).base == "some/model"


def test_state_comes_back_with_the_same_scores(base: str, tmp_path: Path) -> None:
    pairs = labelled()
    matcher = SequenceClassifierMatcher[Item](base)
    matcher.fit(*zip(*pairs, strict=True))
    matcher.save_state(tmp_path)
    loaded = SequenceClassifierMatcher[Item].from_config(matcher.config)
    loaded.load_state(tmp_path)
    candidates = [c for c, _ in pairs]
    assert scores(loaded, candidates) == pytest.approx(scores(matcher, candidates), abs=1e-6)


def test_a_folder_with_only_pickled_weights_is_refused(base: str, tmp_path: Path) -> None:
    """Reading a pickle can run code, so a folder from someone else must not cause it."""
    matcher = SequenceClassifierMatcher[Item](base)
    matcher.fit(*zip(*labelled(), strict=True))
    matcher.save_state(tmp_path)
    (tmp_path / "model.safetensors").unlink()
    torch.save(matcher._model.state_dict(), tmp_path / "pytorch_model.bin")
    loaded = SequenceClassifierMatcher[Item](base)
    with pytest.raises(OSError, match="safetensors"):
        loaded.load_state(tmp_path)
    assert loaded._model is None


RULE_MODULE = """
from typing import ClassVar
from pydantic import BaseModel
from langres.core.matchers.sequence_classifier import SequenceClassifierMatcher
from langres.core.registry import register


class Product(BaseModel):
    id: str
    name: str | None = None


class ProductByColour(Product):
    rule: ClassVar[str] = "Two colours of one product are different."


@register("rule_matcher")
class RuleMatcher(SequenceClassifierMatcher):
    type_name = "rule_matcher"

    def question(self, candidate):
        return f"{getattr(candidate.left, 'rule', '')} {super().question(candidate)}".strip()
"""

LOAD_SCRIPT = """
import json, sys
{imports}
from langres.core.models import ERCandidate
from langres.core.resolver import Resolver
from {schema_module} import {schema} as Schema
from langres.core.matchers import sequence_classifier
sequence_classifier._device = lambda torch: "cpu"
from langres.core.blockers.all_pairs import AllPairsBlocker
AllPairsBlocker(schema=Schema)  # registers the schema by name
model = Resolver.load(sys.argv[1])
pair = ERCandidate(left=Schema(id="1", name="red"), right=Schema(id="2", name="blue"), blocker_name="t")
[judgement] = model.module.forward(iter([pair]))
print(json.dumps([type(model.module).__name__, judgement.score, model.module.pair_text(pair)]))
"""


def _saved_and_loaded_elsewhere(
    tmp_path: Path, matcher: SequenceClassifierMatcher[Any], schema: type[BaseModel], imports: str
) -> tuple[list[Any], float]:
    import json
    import os

    model = Resolver.from_schema(schema, matcher=matcher, threshold=0.5)
    model.save(tmp_path / "model")
    script = LOAD_SCRIPT.format(
        imports=imports, schema_module=schema.__module__, schema=schema.__name__
    )
    path = os.pathsep.join([str(tmp_path), *sys.path])
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "model")],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": path},
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    here = ERCandidate(
        left=schema(id="1", name="red"), right=schema(id="2", name="blue"), blocker_name="t"
    )
    return json.loads(result.stdout.splitlines()[-1]), scores(matcher, [here])[0]


def test_a_rule_matcher_survives_a_fresh_process(
    base: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "my_rules.py").write_text(RULE_MODULE)
    monkeypatch.syspath_prepend(tmp_path)
    import my_rules  # type: ignore[import-not-found]

    pairs = [
        (
            ERCandidate(
                left=my_rules.ProductByColour(id=c.left.id, name=c.left.name),
                right=my_rules.ProductByColour(id=c.right.id, name=c.right.name),
                blocker_name="t",
            ),
            y,
        )
        for c, y in labelled()
    ]
    matcher = my_rules.RuleMatcher(base)
    matcher.fit(*zip(*pairs, strict=True))
    (name, score, text), expected = _saved_and_loaded_elsewhere(
        tmp_path, matcher, my_rules.ProductByColour, "import my_rules"
    )
    assert name == "RuleMatcher"
    assert "Two colours of one product are different. Given the attributes" in text
    assert score == pytest.approx(expected, abs=1e-6)


def test_the_plain_matcher_is_found_without_importing_it(base: str, tmp_path: Path) -> None:
    from langres.core.models import CompanySchema

    pairs = labelled()
    matcher = SequenceClassifierMatcher[Any](base)
    matcher.fit(*zip(*pairs, strict=True))
    (name, score, _), expected = _saved_and_loaded_elsewhere(tmp_path, matcher, CompanySchema, "")
    assert name == "SequenceClassifierMatcher"
    assert score == pytest.approx(expected, abs=1e-6)


def test_hub_metadata_names_the_base_model_and_the_extra() -> None:
    from langres._pretrained_artifact import resource_facts

    model = Resolver.from_schema(Item, matcher=SequenceClassifierMatcher("openai-community/gpt2"))
    refs, extras = resource_facts(model._build_manifest())
    assert [(r.base, r.kind) for r in refs] == [("openai-community/gpt2", "hf")]
    assert "semantic" in extras


def test_resolver_fit_trains_it_like_any_other_matcher(base: str) -> None:
    from langres.curation.harvest import Correction

    records = [{"id": f"r{i}", "name": COLOURS[i // 2 % 8], "price": None} for i in range(16)]
    labels = [
        Correction(left_id=f"r{i}", right_id=f"r{j}", label=i // 2 == j // 2)
        for i in range(16)
        for j in range(i + 1, 16)
    ]
    matcher = SequenceClassifierMatcher[Item](base)
    model = Resolver.from_schema(Item, matcher=matcher, threshold=0.5)
    model.fit(records, pairs=labels)
    assert model.fit_report_ is not None and model.fit_report_.trained
    assert model.fit_report_.n_train == 120
    model.dedupe(records)


# --- a live view ----------------------------------------------------------------------------


def test_every_epoch_is_reported_to_the_tracker(base: str, monkeypatch: pytest.MonkeyPatch) -> None:
    f1 = iter([10.0, 50.0, 20.0])
    monkeypatch.setattr(module, "PATIENCE", 1)
    monkeypatch.setattr(module, "_f1", lambda *_: next(f1))
    tracker = RecordingTracker()
    SequenceClassifierMatcher[Item](base).fit(*zip(*labelled(), strict=True), tracker=tracker)
    assert [(step, m["early_stopping_f1"]) for step, m in tracker.logged] == [
        (0, 10.0),
        (1, 50.0),
        (2, 20.0),
    ]
    assert all(m["loss"] > 0 for _, m in tracker.logged)
    assert tracker.finished == ["completed"]


def test_a_failed_training_closes_the_tracker_s_run(
    base: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any) -> float:
        raise RuntimeError("no memory")

    monkeypatch.setattr(module, "_train_step", broken)
    tracker = RecordingTracker()
    with pytest.raises(RuntimeError, match="no memory"):
        SequenceClassifierMatcher[Item](base).fit(*zip(*labelled(), strict=True), tracker=tracker)
    assert tracker.finished == ["failed"]


def test_an_unknown_tracker_is_an_error_before_anything_is_loaded() -> None:
    with pytest.raises(ValueError, match="unknown tracker backend"):
        SequenceClassifierMatcher[Item]("no/such-model").fit(
            *zip(*labelled(), strict=True), tracker="nope"
        )
