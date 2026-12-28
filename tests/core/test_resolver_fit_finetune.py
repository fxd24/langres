"""Tests for ``Resolver.fit(..., method=QLoRA(...))`` -- the fine-tune surface (PR-F).

``fit`` dispatches ``kind="finetune"`` to ``_fit_finetune``, which aligns the
labeled supervision, delegates training to
:func:`~langres.training.finetune.run_finetune` (here a *monkeypatched fake trainer*,
so no GPU / no peft/trl), repoints the Resolver's matcher at the produced
``model_ref`` as an in-process logprob :class:`LLMMatcher`, and records the
``model_ref`` + GPU-seconds + held-out pair metrics in ``fit_report_``.

These lock that wiring with a fake trainer; the REAL peft/trl training is the CPU
dry-run in ``tests/core/test_finetune.py`` (the ``test-finetune`` job).
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Any, ClassVar

import pytest

from langres.core.blockers.all_pairs import AllPairsBlocker
from langres.core.clusterer import Clusterer
from langres.training.finetune import TrainOutcome
from langres.curation.harvest import Correction, LabeledPair
from langres.core.matchers.cascade_judge import CascadeMatcher
from langres.core.matchers.llm_judge import LLMMatcher
from langres.core.methods_api import Method
from langres.core.models import CompanySchema, PairwiseJudgement
from langres.core.resolver import Resolver

# a-b, c-d, e-f are three entity-disjoint matching pairs (all-pairs blocking
# proposes each), so an entity-disjoint held-out split has whole pairs to hold.
RECORDS = [
    {"id": "a", "name": "Acme Corp"},
    {"id": "b", "name": "Acme Corporation"},
    {"id": "c", "name": "Beta Inc"},
    {"id": "d", "name": "Beta Incorporated"},
    {"id": "e", "name": "Cyan LLC"},
    {"id": "f", "name": "Cyan Limited"},
]


def _resolver() -> Resolver:
    """A Resolver whose matcher is an LLMMatcher (so ``_llm_render_config`` fires)."""
    return Resolver(
        blocker=AllPairsBlocker(schema=CompanySchema),
        comparator=None,
        matcher=LLMMatcher(client=object(), model="gpt-5-mini"),
        clusterer=Clusterer(threshold=0.5),
    )


@pytest.fixture
def fake_train_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the default ``QLoRATrainer`` with a fake -- captures calls, no GPU.

    ``run_finetune`` instantiates the module-global ``QLoRATrainer`` when no
    trainer is injected (the ``Resolver._fit_finetune`` path), so patching it here
    exercises the real orchestration end-to-end without importing peft/trl.
    """
    calls: list[dict[str, Any]] = []

    class _FakeTrainer:
        def train(
            self, base: str, conversations: list[Any], method: Any, output_dir: str
        ) -> TrainOutcome:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "adapter_config.json").write_text("{}")
            (out / "adapter_model.safetensors").write_text(f"weights {len(calls)}")
            # The real SFTTrainer leaves these next to the adapter.
            (out / "checkpoint-1").mkdir()
            (out / "checkpoint-1" / "optimizer.pt").write_text("optimizer state")
            calls.append({"base": base, "conversations": conversations, "output_dir": output_dir})
            return TrainOutcome(
                adapter_dir=output_dir,
                train_seconds=8.0,
                n_train=len(conversations),
                merged=False,
                device="cpu",
            )

    monkeypatch.setattr("langres.training.finetune.QLoRATrainer", _FakeTrainer)
    return calls


def _predict_all_match(self: Any, candidates: Any) -> Any:
    """A fake ``LLMMatcher.forward`` that scores every valid candidate a match."""
    for cand in candidates:
        yield PairwiseJudgement(
            left_id=str(cand.left.id),
            right_id=str(cand.right.id),
            score=1.0,
            score_type="prob_llm",
            decision_step="fake",
            provenance={},
        )


class _NotQLoRA(Method):
    """A ``kind="finetune"`` method that is NOT a ``QLoRA`` -- the type-guard input."""

    kind: ClassVar[str] = "finetune"

    def describe(self) -> str:
        return "not-a-qlora finetune"


# --- labels= path: no split, repoint the matcher, report ref + GPU-seconds ----


def test_labels_path_trains_repoints_and_reports(
    fake_train_calls: list[dict[str, Any]],
) -> None:
    """``fit(labels=...)`` fine-tunes, repoints the matcher at the ref, fills the report."""
    from langres.training.finetune import QLoRA

    resolver = _resolver()

    result = resolver.fit(
        [{"id": "a", "name": "Acme Corp"}, {"id": "b", "name": "Acme Corporation"}],
        labels=[True],  # the single a-b candidate is a match
        method=QLoRA(base="tiny/model", gpu_hourly_usd=4.0),
    )

    assert result is resolver
    report = resolver.fit_report_
    assert report is not None
    assert report.trained is True
    assert "finetune" in report.trainable and "tiny/model" in report.trainable
    assert report.n_train == 1
    # unmerged QLoRA -> a base+adapter dict ref
    assert isinstance(report.model_ref, dict)
    assert report.model_ref["base"] == "tiny/model"
    assert report.gpu_seconds == 8.0
    assert report.cost == pytest.approx(8.0 / 3600.0 * 4.0)
    # matcher is now an in-process logprob yes/no LLMMatcher over the produced ref
    assert isinstance(resolver.module, LLMMatcher)
    assert resolver.module.model_ref.base == "tiny/model"
    assert resolver.module.model_ref.adapter is not None
    assert resolver.module.confidence == "logprob"
    assert resolver.module.config["response_parser"] == "binary_yes_no"
    # the fake trainer actually saw the one rendered conversation
    assert len(fake_train_calls) == 1
    assert fake_train_calls[0]["base"] == "tiny/model"
    assert len(fake_train_calls[0]["conversations"]) == 1


# --- pairs= path: entity-disjoint held-out split + scored valid metrics -------


def test_pairs_path_holds_out_valid_and_scores_it(
    fake_train_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``fit(pairs=, split=)`` reports coverage, a held-out split, and valid metrics."""
    from langres.training.finetune import QLoRA

    monkeypatch.setattr(LLMMatcher, "forward", _predict_all_match)
    resolver = _resolver()
    pairs = [
        LabeledPair(left_id="a", right_id="b", score=None, label=True, source="correction"),
        LabeledPair(left_id="c", right_id="d", score=None, label=True, source="correction"),
        LabeledPair(left_id="e", right_id="f", score=None, label=True, source="correction"),
    ]

    resolver.fit(RECORDS, pairs=pairs, split=0.5, seed=0, method=QLoRA(base="tiny/model"))

    report = resolver.fit_report_
    assert report is not None
    assert report.split == 0.5
    assert report.seed == 0
    assert report.n_valid >= 1
    assert report.coverage is not None
    assert report.coverage.gold_coverage == pytest.approx(1.0)  # every positive has a candidate
    assert report.metrics is not None
    assert report.metrics.recall == pytest.approx(1.0)  # fake scores every valid pair a match


# --- guards: QLoRA required; supervision required and exclusive ---------------


def test_non_qlora_finetune_method_raises_typeerror() -> None:
    """A ``kind="finetune"`` method that is not a ``QLoRA`` is a clear TypeError."""
    with pytest.raises(TypeError, match=r"requires a QLoRA method.*not-a-qlora finetune"):
        _resolver().fit([{"id": "a", "name": "A"}], method=_NotQLoRA())


def test_both_labels_and_pairs_raises() -> None:
    """Fine-tuning takes labels= XOR pairs=, never both."""
    from langres.training.finetune import QLoRA

    with pytest.raises(ValueError, match="not both"):
        _resolver().fit(
            [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
            labels=[True],
            pairs=[
                LabeledPair(left_id="a", right_id="b", score=None, label=True, source="correction")
            ],
            method=QLoRA(base="tiny/model"),
        )


def test_neither_labels_nor_pairs_raises() -> None:
    """Fine-tuning needs supervision -- no labels and no pairs is a clear error."""
    from langres.training.finetune import QLoRA

    with pytest.raises(ValueError, match="needs labeled supervision"):
        _resolver().fit([{"id": "a", "name": "A"}], method=QLoRA(base="tiny/model"))


# --- save/load: the trained weights travel with the artifact ------------------

TWO_RECORDS = [{"id": "a", "name": "Acme Corp"}, {"id": "b", "name": "Acme Corporation"}]


def _finetuned() -> Resolver:
    from langres.training.finetune import QLoRA

    return _resolver().fit(TWO_RECORDS, labels=[True], method=QLoRA(base="tiny/model"))


def _adapter(resolver: Resolver) -> Path:
    adapter = resolver.module.model_ref.adapter  # type: ignore[attr-defined]
    assert adapter is not None
    return Path(adapter)


def test_saved_finetune_survives_a_move_and_the_loss_of_the_training_folder(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    """``save`` copies the adapter in; ``load`` finds it where the artifact is now."""
    _finetuned().save(tmp_path / "saved")
    shutil.rmtree(fake_train_calls[0]["output_dir"])
    moved = (tmp_path / "saved").rename(tmp_path / "moved")

    loaded = Resolver.load(moved)

    adapter = _adapter(loaded)
    assert adapter.is_relative_to(moved.resolve())
    assert (adapter / "adapter_model.safetensors").read_text() == "weights 0"
    assert loaded.module.model_ref.base == "tiny/model"  # type: ignore[attr-defined]
    assert adapter.stat().st_mode == moved.stat().st_mode  # not private like a temp folder
    # Optimizer state is only needed to resume training, so it is not shipped.
    assert not (adapter / "checkpoint-1").exists()


def test_loaded_finetune_can_be_saved_again(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Saving a loaded pipeline works, both in place and to a new folder."""
    _finetuned().save(tmp_path / "one")
    shutil.rmtree(fake_train_calls[0]["output_dir"])
    loaded = Resolver.load(tmp_path / "one")

    loaded.save(tmp_path / "one")
    loaded.save(tmp_path / "two")
    shutil.rmtree(tmp_path / "one")

    adapter = _adapter(Resolver.load(tmp_path / "two"))
    assert (adapter / "adapter_model.safetensors").read_text() == "weights 0"


def test_saving_a_new_finetune_over_an_old_one_replaces_the_weights(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    """No file of the previous fine-tune is left behind in the artifact."""
    _finetuned().save(tmp_path / "saved")
    old = _adapter(Resolver.load(tmp_path / "saved"))
    (old / "leftover.safetensors").write_text("old shard")

    _finetuned().save(tmp_path / "saved")
    shutil.rmtree(fake_train_calls[1]["output_dir"])

    adapter = _adapter(Resolver.load(tmp_path / "saved"))
    assert (adapter / "adapter_model.safetensors").read_text() == "weights 1"
    assert not (adapter / "leftover.safetensors").exists()


def test_an_artifact_saved_before_weights_were_copied_still_loads(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    """An old artifact has neither the config key nor the folder: the path is kept."""
    _finetuned().save(tmp_path / "saved")
    manifest_path = tmp_path / "saved" / "resolver.json"
    manifest = json.loads(manifest_path.read_text())
    for component in manifest["components"]:
        component["config"].pop("save_weights", None)
    manifest_path.write_text(json.dumps(manifest))
    shutil.rmtree(tmp_path / "saved" / "module", ignore_errors=True)

    loaded = Resolver.load(tmp_path / "saved")

    assert str(_adapter(loaded)) == fake_train_calls[0]["output_dir"]


def test_finetuned_pipeline_is_refused_by_the_hub_bundle(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    """A shareable bundle holds no weights, so it refuses instead of naming a temp path."""
    from langres.hub import ArtifactEligibilityError, save_pretrained

    with pytest.raises(ArtifactEligibilityError, match="state-free"):
        save_pretrained(_finetuned(), tmp_path / "bundle", allow_sensitive_config=True)
    assert not (tmp_path / "bundle").exists()


# --- LLMMatcher(save_weights=...) on its own ----------------------------------


def _with_matcher(**kwargs: Any) -> Resolver:
    resolver = _resolver()
    resolver.module = LLMMatcher(client=object(), **kwargs)
    return resolver


def test_merged_model_folder_is_saved_too(tmp_path: Path) -> None:
    """A merged fine-tune has no adapter: the whole model folder is the weights."""
    trained = tmp_path / "trained"
    trained.mkdir()
    (trained / "model.safetensors").write_text("merged")
    _with_matcher(model=str(trained), save_weights=True).save(tmp_path / "saved")
    shutil.rmtree(trained)

    module = Resolver.load(tmp_path / "saved").module

    assert isinstance(module, LLMMatcher)
    assert module.model_ref.kind == "local"
    assert module.model == module.model_ref.base
    assert (Path(module.model) / "model.safetensors").read_text() == "merged"


@pytest.mark.parametrize(
    "ref",
    ["gpt-5-mini", "org/model", {"base": "org/model", "adapter": "org/adapter"}, "./my-model"],
)
def test_a_reference_the_user_chose_is_saved_as_a_reference(ref: Any, tmp_path: Path) -> None:
    """Without ``save_weights`` nothing is copied and the config has no new key."""
    resolver = _with_matcher(model=ref)
    resolver.save(tmp_path / "saved")

    assert [p.name for p in (tmp_path / "saved").iterdir()] == ["resolver.json"]
    assert "save_weights" not in (tmp_path / "saved" / "resolver.json").read_text()
    loaded = Resolver.load(tmp_path / "saved")
    assert loaded.module.model_ref == resolver.module.model_ref  # type: ignore[attr-defined]


def test_leftover_weights_are_ignored_by_a_pipeline_that_does_not_use_them(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Saving an API matcher over a fine-tuned artifact must not revive the adapter."""
    _finetuned().save(tmp_path / "saved")
    _with_matcher(model="gpt-5-mini").save(tmp_path / "saved")

    loaded = Resolver.load(tmp_path / "saved")

    assert loaded.module.model_ref.adapter is None  # type: ignore[attr-defined]
    assert loaded.module.model == "gpt-5-mini"  # type: ignore[attr-defined]


def test_saving_after_the_training_folder_is_gone_is_a_clear_error(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    resolver = _finetuned()
    shutil.rmtree(fake_train_calls[0]["output_dir"])
    with pytest.raises(FileNotFoundError, match="train again and save right after"):
        resolver.save(tmp_path / "saved")


def test_loading_an_artifact_without_its_weights_is_a_clear_error(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    _finetuned().save(tmp_path / "saved")
    module_dir = tmp_path / "saved" / "module"
    (module_dir / "adapter").rename(module_dir / "renamed")
    with pytest.raises(FileNotFoundError, match="Copy the whole saved folder"):
        Resolver.load(tmp_path / "saved")


def test_using_a_pipeline_copied_without_its_weights_is_a_clear_error(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    """Only ``resolver.json`` was copied: fail with the reason, not in a Hub lookup."""
    _finetuned().save(tmp_path / "saved")
    shutil.rmtree(fake_train_calls[0]["output_dir"])
    (tmp_path / "copy").mkdir()
    shutil.copy(tmp_path / "saved" / "resolver.json", tmp_path / "copy")

    loaded = Resolver.load(tmp_path / "copy")

    with pytest.raises(FileNotFoundError, match="copy the whole saved folder"):
        loaded.resolve(TWO_RECORDS)


def test_a_finetuned_matcher_inside_a_cascade_keeps_its_weights(
    fake_train_calls: list[dict[str, Any]], tmp_path: Path
) -> None:
    resolver = _finetuned()
    resolver.module = CascadeMatcher(
        student=resolver.module,
        escalation=LLMMatcher(client=object(), model="gpt-5-mini"),
        band=(0.3, 0.7),
    )
    resolver.save(tmp_path / "saved")
    shutil.rmtree(fake_train_calls[0]["output_dir"])

    module = Resolver.load(tmp_path / "saved").module

    assert isinstance(module, CascadeMatcher)
    student = module.student
    assert isinstance(student, LLMMatcher) and student.model_ref.adapter is not None
    weights = Path(student.model_ref.adapter) / "adapter_model.safetensors"
    assert weights.read_text() == "weights 0"


# --- an empty held-out split is announced -------------------------------------


def test_split_that_holds_out_nothing_warns_once_and_still_trains(
    fake_train_calls: list[dict[str, Any]],
) -> None:
    """Labels that connect every record leave nothing to hold out: say so, then train."""
    from langres.training.finetune import QLoRA

    pairs = [
        LabeledPair(left_id=a, right_id=b, score=None, label=a == "a", source="correction")
        for a, b in [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "f")]
    ]
    resolver = _resolver()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolver.fit(RECORDS, pairs=pairs, split=0.2, method=QLoRA(base="tiny/model"))

    held_out = [w for w in caught if "held out" in str(w.message)]
    assert len(held_out) == 1
    assert held_out[0].category is UserWarning
    assert held_out[0].filename == __file__  # points at the caller, not into langres
    report = resolver.fit_report_
    assert report is not None
    assert (report.n_train, report.n_valid, report.metrics) == (5, 0, None)
    assert "quality was not measured" in report.to_markdown()


# --- methods that build their own matcher from the labels (MatcherTrainer) -------------------


class _Trainer(Method):
    """Returns a string matcher and remembers what it was given."""

    kind: ClassVar[str] = "finetune"
    seen: list[Any] = []

    def fit_matcher(self, sources: Any, *, valid: Any = None, seed: int = 0) -> Any:
        self.seen.append((sources, valid, seed))
        return Resolver.from_schema(CompanySchema).module


_LABELS = [
    Correction(left_id="a", right_id="b", label=True),
    Correction(left_id="c", right_id="f", label=False),
]


def test_a_matcher_trainer_gets_the_labelled_pairs_and_its_matcher_is_used() -> None:
    model, method = Resolver.from_schema(CompanySchema, threshold=0.5), _Trainer()
    model.fit(RECORDS, pairs=_LABELS, method=method, seed=3)
    [(sources, valid, seed)] = method.seen
    assert (list(sources), valid, seed) == (["data"], None, 3)
    assert [c.left.id for c in sources["data"].candidates] == ["a", "c"]
    assert sources["data"].labels == [True, False]
    assert model.fit_report_ is not None
    assert model.fit_report_.metrics is None and model.fit_report_.coverage is None


@pytest.mark.parametrize("given", [{}, {"labels": [True]}, {"labels": [True], "pairs": _LABELS}])
def test_a_matcher_trainer_needs_pairs(given: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="pairs="):
        Resolver.from_schema(CompanySchema).fit(RECORDS, method=_Trainer(), **given)


def test_a_matcher_trainer_needs_the_pipeline_s_schema() -> None:
    model = Resolver(
        blocker=AllPairsBlocker(schema_factory=lambda r: CompanySchema(**r)),
        comparator=None,
        matcher=Resolver.from_schema(CompanySchema).module,
        clusterer=Clusterer(threshold=0.5),
    )
    with pytest.raises(ValueError, match="schema="):
        model.fit(RECORDS, pairs=_LABELS, method=_Trainer())
