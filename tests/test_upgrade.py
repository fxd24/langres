"""Code written for langres 0.3 gets an error that names the 0.4 replacement."""

import importlib
import inspect
import re
import warnings
from pathlib import Path
from typing import Any

import pytest

import langres
import langres.core
from langres import _upgrade
from langres.architectures import FuzzyString, RetrieveLLM, VectorLLMCascade
from langres.resources import FakeEmbedder, FakeLLM

REMOVED = [("langres", name) for name in _upgrade.REPLACED] + [
    (module, name) for module, names in _upgrade.MOVED.items() for name in names
]


def _from_import(module: str, name: str) -> None:
    exec(f"from {module} import {name}", {})


class TestRemovedNames:
    def test_every_name_removed_since_0_3_0_is_covered(self) -> None:
        """44 names left ``__all__``; ``metrics`` and ``benchmark`` still import."""
        assert len(REMOVED) == 42

    @pytest.mark.parametrize(("module", "name"), REMOVED)
    def test_both_ways_of_reaching_it_raise_the_same_import_error(
        self, module: str, name: str
    ) -> None:
        package = importlib.import_module(module)
        with pytest.raises(ImportError) as attribute:
            getattr(package, name)
        with pytest.raises(ImportError) as from_import:
            _from_import(module, name)

        assert str(attribute.value) == str(from_import.value)
        assert f"{module}.{name} was removed in langres 0.4" in str(attribute.value)
        assert name not in package.__all__

    @pytest.mark.parametrize(
        ("module", "name"), [pair for pair in REMOVED if pair[1] not in _upgrade.REPLACED]
    )
    def test_the_suggested_import_works(self, module: str, name: str) -> None:
        with pytest.raises(ImportError) as error:
            getattr(importlib.import_module(module), name)
        suggestion = re.search(r"`from (\S+) import (\S+)`", str(error.value))
        assert suggestion is not None
        _from_import(*suggestion.groups())

    def test_the_verbs_name_the_method_that_replaced_them(self) -> None:
        with pytest.raises(ImportError, match=r"FuzzyString\(\)\.dedupe\(records\)"):
            langres.dedupe  # noqa: B018
        with pytest.raises(ImportError, match=r"FuzzyString\(\)\.compare\(left, right\)"):
            langres.link  # noqa: B018

    @pytest.mark.parametrize("name", ["metrics", "benchmark"])
    def test_paths_that_still_work_keep_working(self, name: str) -> None:
        _from_import("langres.core", name)
        importlib.import_module(f"langres.core.{name}")

    @pytest.mark.parametrize("package", [langres, langres.core])
    def test_introspection_and_star_import_are_unaffected(self, package: Any) -> None:
        assert not hasattr(package, "never_existed")
        assert not {name for module, name in REMOVED if module == package.__name__} & set(
            dir(package)
        )
        inspect.getmembers(package)
        exec(f"from {package.__name__} import *", {})

    def test_the_changelog_lists_every_removed_name(self) -> None:
        changelog = (Path(__file__).parents[1] / "CHANGELOG.md").read_text(encoding="utf-8")
        section = changelog.split("### Upgrading from 0.3\n", 1)[1].split("\n### ", 1)[0]
        for _, name in REMOVED:
            assert f"`{name}`" in section, name
        for names in _upgrade.MOVED.values():
            for target in names.values():
                owner, _, new_name = target.rpartition(".")
                assert owner in section and new_name in section, target


class TestOfflineFlag:
    @pytest.fixture(autouse=True)
    def _not_warned_yet(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_upgrade, "_offline_warned", False)
        monkeypatch.delenv("LANGRES_OFFLINE", raising=False)

    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "t", "yes", "Y", "on"])
    def test_a_paid_architecture_warns_once(
        self, value: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LANGRES_OFFLINE", value)
        with pytest.warns(UserWarning, match="no longer blocks spending") as caught:
            VectorLLMCascade(llm="openrouter/openai/gpt-4o-mini")
        assert caught[0].filename == __file__

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            VectorLLMCascade(llm="openrouter/openai/gpt-4o-mini")

    def test_a_paid_research_recipe_warns_at_the_callers_line(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LANGRES_OFFLINE", "1")
        with pytest.warns(UserWarning, match="no longer blocks spending") as caught:
            RetrieveLLM(embedder=FakeEmbedder(), llm="openrouter/openai/gpt-4o-mini")
        assert caught[0].filename == __file__

    @pytest.mark.parametrize("value", [None, "", "0", "false", "no", "off"])
    def test_no_warning_when_the_flag_is_off(
        self, value: str | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if value is not None:
            monkeypatch.setenv("LANGRES_OFFLINE", value)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            VectorLLMCascade(llm="openrouter/openai/gpt-4o-mini")

    def test_free_models_never_warn(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LANGRES_OFFLINE", "1")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            FuzzyString()
            RetrieveLLM(embedder=FakeEmbedder(), llm=FakeLLM())
            VectorLLMCascade(llm="Qwen/Qwen3-0.6B")  # runs in-process
            VectorLLMCascade(llm="./my-model")
