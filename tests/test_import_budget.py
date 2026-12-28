"""Import weight + spend-safety tests (W0.4: extras split + lazy heavy imports).

Two concerns, both closed by making ``langres/__init__.py``'s import chain --
``langres.core``, ``langres.clients``, ``langres.core.blockers``,
``langres.core.matchers`` -- resolve heavy/optional-dependency symbols lazily
(PEP 562 ``__getattr__``) instead of eager top-level imports:

1. **Import weight**: a bare ``import langres`` must not pull torch, litellm,
   faiss, sentence-transformers, or scikit-learn into ``sys.modules`` (the
   ``[semantic]``/``[llm]``/``[trained]`` extras) -- these are now optional
   dependencies, not installed in a core-only environment, and even when
   installed should not slow down or bloat a plain import.
2. **Spend safety**: ``litellm`` calls ``load_dotenv()`` as an import side
   effect, silently populating ``OPENROUTER_API_KEY``/etc. from any ``.env``
   on the path -- independent of whether a judge is ever chosen. A bare
   ``import langres`` must never trigger this (this already cost real
   OpenRouter spend once this session, before this fix).

Subprocess-based (mirrors the existing dspy import-safety pattern in
``tests/test_verbs.py``/``tests/core/modules/test_dspy_judge.py``) since the
whole point is a *fresh* process/import state -- ``sys.modules`` in the
current pytest process is already polluted by other tests.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _import_ok(module_name: str) -> bool:
    """True if ``module_name`` is importable, without actually importing it."""
    return importlib.util.find_spec(module_name) is not None


# ---------------------------------------------------------------------------
# Import weight: heavy/optional deps must stay out of sys.modules.
# ---------------------------------------------------------------------------

_HEAVY_MODULES = [
    "torch",
    "transformers",
    "litellm",
    "faiss",
    "sentence_transformers",
    "sklearn",
    # Tracking backends (S1): the ExperimentTracker adapters must load mlflow/
    # wandb/trackio lazily, never on a bare `import langres`. huggingface_hub
    # is trackio's own transitive dependency and was absent from the eager
    # import graph before trackio_tracker.py -- listed here so it can't
    # silently become eager either.
    "mlflow",
    "wandb",
    "trackio",
    "huggingface_hub",
    # Fine-tune stack ([finetune], PR-F): peft/trl/bitsandbytes import lazily
    # inside training.finetune's QLoRATrainer.train, never on a bare `import langres`.
    "peft",
    "trl",
    "bitsandbytes",
]

_CHECK_SCRIPT = (
    "import sys; import langres; "
    "leaked = [m for m in {modules!r} if m in sys.modules]; "
    "assert not leaked, f'heavy modules leaked into sys.modules: {{leaked}}'; "
    "print('OK')"
).format(modules=_HEAVY_MODULES)


def test_import_langres_excludes_heavy_modules_from_sys_modules() -> None:
    """Plain ``import langres`` must not import torch/litellm/faiss/sentence-transformers."""
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"import-budget check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_experiment_contracts_keep_runner_and_heavy_backends_lazy() -> None:
    script = (
        "import sys; import langres.experiments as experiments; "
        "assert 'langres.experiments.runner' not in sys.modules; "
        "assert 'langres.benchmarks.runner' not in sys.modules; "
        f"leaked = [m for m in {_HEAVY_MODULES!r} if m in sys.modules]; "
        "assert not leaked, leaked; "
        "assert experiments.EvaluationProtocol; "
        "print('OK')"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"experiment import-budget check failed.\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_linkage_dataset_loader_does_not_import_a_vector_backend() -> None:
    script = (
        "import sys; import langres.data.amazon_google; "
        "heavy = ['faiss', 'torch', 'sentence_transformers', 'qdrant_client']; "
        "leaked = [name for name in heavy if name in sys.modules]; "
        "assert not leaked, leaked"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_research_retrieve_qdrant_path_does_not_import_faiss() -> None:
    script = (
        "import sys; "
        "from langres.architectures import Retrieve; "
        "from langres.core.models import CompanySchema; "
        "from langres.resources import FakeEmbedder; "
        "model = Retrieve(embedder=FakeEmbedder(), schema=CompanySchema, retrieve_k=1); "
        "model.dedupe([{'id': 'a', 'name': 'A'}, {'id': 'b', 'name': 'B'}]); "
        "assert 'qdrant_client' in sys.modules; "
        "assert 'faiss' not in sys.modules"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


# The autoresearch facade (``langres.optimize`` / ``langres.score_blocking``,
# PR P-C) is eager-exported from ``langres/__init__.py`` -- so a bare
# ``import langres`` must expose both as callables WHILE staying import-light:
# ``langres/optimize.py``'s module top is stdlib/typing only (every factory /
# loop / data / metrics / faiss import is lazy inside a function body), so
# pulling the module into the eager graph must not drag torch / faiss /
# sentence-transformers
# / litellm / scikit-learn into ``sys.modules``. Fresh-process for an unpolluted
# import state (same pattern as the checks above).
#
# The facade is a *module*; the engine it drives is the ``langres.autoresearch``
# package. The ``callable(langres.optimize)`` assertion below is also what makes
# the two un-mergeable: it is the export binding the attribute to the function,
# which is what shadows any ``langres.optimize.<submodule>`` out of reach of
# attribute traversal. See ``test_autoresearch_engine_is_importable_every_way``.
_OPTIMIZE_FACADE_HEAVY_DEPS = [
    "torch",
    "faiss",
    "sentence_transformers",
    "litellm",
    "sklearn",
]

_OPTIMIZE_FACADE_SCRIPT = (
    "import sys; import langres; "
    "assert callable(langres.optimize), 'langres.optimize missing or not callable'; "
    "assert callable(langres.score_blocking), 'langres.score_blocking missing or not callable'; "
    "leaked = [m for m in {modules!r} if m in sys.modules]; "
    "assert not leaked, f'optimize facade leaked heavy modules on bare import: {{leaked}}'; "
    "print('OK')"
).format(modules=_OPTIMIZE_FACADE_HEAVY_DEPS)


def test_optimize_facade_is_eager_and_import_light() -> None:
    """``langres.optimize``/``score_blocking`` are callable on bare import, pulling no heavy dep."""
    result = subprocess.run(
        [sys.executable, "-c", _OPTIMIZE_FACADE_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"optimize-facade import-budget check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


# The engine must NOT live under the callable's name. `langres.optimize` is bound
# to the optimize() FUNCTION (see `_exports/_optimize.py`), so a submodule under
# that name is reachable by `from ... import ...` -- which goes through
# sys.modules -- but NOT by attribute traversal, which finds the function and
# stops. A layout that put the engine at `langres.optimize.*` shipped exactly
# that: the `from` form worked while both dotted forms raised, and the whole test
# suite stayed green because every in-repo call site uses the `from` form.
#
# So this asserts the two forms that BROKE, not just the one that worked -- a
# check that only exercised the `from` form would have passed against the bug.
# `objective` is the probe on purpose: pure-stdlib, so this needs no extra, and
# the shadowing is a property of the NAME, not of any one submodule.
#
# Fresh-process: `import langres` (which the facade check above needs) would
# populate sys.modules and let a dotted access succeed off an already-imported
# parent, hiding the very failure this guards.
_ENGINE_IMPORT_SCRIPT = (
    "import langres.autoresearch.objective as o1; "
    "assert o1.Objective is not None, 'import-as form: Objective missing'; "
    "import langres.autoresearch.objective; "
    "import langres; "
    "assert langres.autoresearch.objective.Objective is not None, 'dotted-access form'; "
    "from langres.autoresearch.objective import Objective; "
    "assert Objective is langres.autoresearch.objective.Objective, 'from form disagrees'; "
    "assert callable(langres.optimize), 'the facade must STILL be the callable'; "
    "import sys, types; "
    "import langres.optimize; "
    "assert isinstance(sys.modules['langres.optimize'], types.ModuleType), "
    "'plain `import langres.optimize` must still resolve a MODULE'; "
    "import langres.optimize as facade_alias; "
    "assert facade_alias is langres.optimize, "
    "'`import langres.optimize as x` binds getattr(langres, \"optimize\") -- the function'; "
    "print('OK')"
)


def test_autoresearch_engine_is_importable_every_way() -> None:
    """The engine resolves by ``import as``, dotted access, AND ``from`` -- not just ``from``.

    The regression guard for the shadowed-name defect: the engine lives at
    ``langres.autoresearch.*`` precisely because ``langres.optimize`` is a
    callable and cannot carry submodules. This also pins that splitting them did
    not cost the facade anything -- it is still the callable, and plain
    ``import langres.optimize`` still resolves a module in ``sys.modules``.

    Note the last assertion, which looks backwards and is not: ``import
    langres.optimize as x`` binds x to the **function**, not the module, because
    ``import a.b as c`` compiles to ``c = getattr(a, 'b')`` and only falls back to
    ``sys.modules['a.b']`` on ``AttributeError`` -- and the root export makes that
    getattr succeed. Measured identical on ``origin/main``, so it is inherent to
    the callable export, not something this layout introduced. It is pinned here
    because it is the same shadowing mechanism the engine had to move to escape:
    the module object is only reachable via ``sys.modules``.
    """
    result = subprocess.run(
        [sys.executable, "-c", _ENGINE_IMPORT_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"engine import-form check failed -- the engine may be shadowed by the "
        f"optimize callable again.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


# The prompt-optimize ``Method`` objects (``Bootstrap`` / ``MIPRO`` / ``GEPA``)
# are pure config a caller constructs at the fit call site -- constructing one
# (even ``GEPA(reflection_model=...)``, which names a DSPy optimizer) must never
# pull ``dspy`` into ``sys.modules``. The heavy ``dspy`` import stays lazy inside
# ``dspy_judge``, reached only when a fit actually compiles. Fresh-process so the
# check is not masked by another test having already imported dspy.
_METHODS_PROMPT_IMPORT_LIGHT_SCRIPT = (
    "import sys; "
    "from langres.training.methods_prompt import GEPA, MIPRO, Bootstrap; "
    "Bootstrap(); MIPRO(auto='heavy'); GEPA(reflection_model='x', max_metric_calls=10); "
    "assert 'dspy' not in sys.modules, 'methods_prompt pulled dspy on construct'; "
    "print('OK')"
)


def test_methods_prompt_stays_import_light() -> None:
    """Constructing a prompt-optimize ``Method`` must not import ``dspy`` (config only)."""
    result = subprocess.run(
        [sys.executable, "-c", _METHODS_PROMPT_IMPORT_LIGHT_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"methods_prompt import-budget check failed.\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


# The eval harness (``core.metrics`` / the ``langres.benchmarks`` harness) must be
# importable without the ``[eval]`` extra: ``ranx`` (ranking metrics MRR/NDCG/MAP)
# is now imported lazily inside ``evaluate_blocking_with_ranking`` only, so
# importing the modules must never pull ``ranx`` into ``sys.modules``.
# Subprocess-based for a fresh import state (this pytest process loads ranx via the
# ranking-metric test). The curated ``langres.eval`` facade gets the same assertion
# in ``tests/test_eval.py``.
_RANX_DECOUPLE_SCRIPT = (
    "import sys; "
    "import langres.core.metrics; "
    "import langres.benchmarks.runner; import langres.benchmarks.judge_eval; "
    "assert 'ranx' not in sys.modules, "
    "'ranx leaked into sys.modules without calling the ranking metrics'; "
    "print('OK')"
)


def test_core_metrics_and_benchmark_do_not_import_ranx() -> None:
    """core.metrics/the benchmark harness must import without the [eval] extra.

    Locks in the ranx decoupling: ``ranx`` is imported lazily only when
    ``evaluate_blocking_with_ranking`` (MRR/NDCG/MAP) actually runs, so the
    module imports stay ranx-free.
    """
    result = subprocess.run(
        [sys.executable, "-c", _RANX_DECOUPLE_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"ranx-decoupling check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


# ``langres.testing`` (the public ``ScriptedJudge`` test/example double) must
# stay out of the core import graph: a bare ``import langres`` should never
# pull it in (it's an explicit ``from langres.testing import ScriptedJudge``
# opt-in), and importing it directly must stay light -- no
# torch/litellm/faiss/sentence-transformers/scikit-learn/dspy/ranx. Same
# subprocess pattern as the ranx-decoupling check above, since the whole point
# is a fresh, unpolluted ``sys.modules``.
_TESTING_MODULE_NOT_EAGER_SCRIPT = (
    "import sys; import langres; "
    "assert 'langres.testing' not in sys.modules, "
    "'langres.testing was eagerly imported by a bare import langres'; "
    "print('OK')"
)


def test_import_langres_does_not_eagerly_import_testing_module() -> None:
    """A bare ``import langres`` must not pull in ``langres.testing``."""
    result = subprocess.run(
        [sys.executable, "-c", _TESTING_MODULE_NOT_EAGER_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"langres.testing eager-import check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


_TESTING_MODULE_HEAVY_DEPS = [
    "torch",
    "litellm",
    "faiss",
    "sentence_transformers",
    "sklearn",
    "dspy",
    "ranx",
]

_TESTING_MODULE_IMPORT_LIGHT_SCRIPT = (
    "import sys; import langres.testing; "
    "leaked = [m for m in {modules!r} if m in sys.modules]; "
    "assert not leaked, f'langres.testing leaked heavy modules: {{leaked}}'; "
    "print('OK')"
).format(modules=_TESTING_MODULE_HEAVY_DEPS)


def test_import_langres_testing_stays_import_light() -> None:
    """``import langres.testing`` alone must not pull the heavy/optional stack."""
    result = subprocess.run(
        [sys.executable, "-c", _TESTING_MODULE_IMPORT_LIGHT_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"langres.testing import-budget check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


# The EvalReport tearsheet (``langres.report.eval_report``) and its SVG backend
# (``langres.report._svg``) render entirely from stdlib + numpy (a core dep). They
# must NEVER pull the heavy/optional stack -- that is the permanent guarantee a
# $0 report can always be built on a bare core-only install (no torch, no
# matplotlib, no litellm). Same fresh-process subprocess pattern as above.
_EVAL_REPORT_HEAVY_DEPS = [
    "torch",
    "litellm",
    "faiss",
    "sentence_transformers",
    "sklearn",
    "ranx",
    "mlflow",
    "wandb",
    "matplotlib",
    "dspy",
]

_EVAL_REPORT_IMPORT_LIGHT_SCRIPT = (
    "import sys; import langres.report.eval_report; import langres.report._svg; "
    "leaked = [m for m in {modules!r} if m in sys.modules]; "
    "assert not leaked, f'eval_report/_svg leaked heavy modules: {{leaked}}'; "
    "print('OK')"
).format(modules=_EVAL_REPORT_HEAVY_DEPS)


def test_eval_report_stays_import_light() -> None:
    """``import langres.report.eval_report`` (+ ``_svg``) must not pull a heavy dep.

    The tearsheet is dependency-free by construction: inline SVG, no matplotlib,
    no ML stack. This locks it so a future edit can never regress the $0,
    core-only path.
    """
    result = subprocess.run(
        [sys.executable, "-c", _EVAL_REPORT_IMPORT_LIGHT_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"eval_report import-budget check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


# The data-profile report (``langres.data.data_profile``) and its shared render
# scaffold (``langres.report._report_html``) render entirely from stdlib + numpy (a
# core dep) + the import-light ``core.metrics``. Like the EvalReport tearsheet
# they must NEVER pull the heavy/optional stack -- the plan's load-bearing
# guarantee that a ``$0`` data profile is buildable on a bare core-only install
# (no torch, no sentence-transformers, no matplotlib). The report *consumes*
# precomputed embeddings; it never generates them, so it carries no [semantic]
# dep. Same fresh-process subprocess pattern as the eval_report check above.
_DATA_PROFILE_IMPORT_LIGHT_SCRIPT = (
    "import sys; import langres.data.data_profile; import langres.report._report_html; "
    "leaked = [m for m in {modules!r} if m in sys.modules]; "
    "assert not leaked, f'data_profile/_report_html leaked heavy modules: {{leaked}}'; "
    "print('OK')"
).format(modules=_EVAL_REPORT_HEAVY_DEPS)


def test_data_profile_stays_import_light() -> None:
    """``import langres.data.data_profile`` (+ ``_report_html``) must not pull a heavy dep.

    The data profile is dependency-free by construction: inline SVG, no
    matplotlib, no ML stack, no embedding generation (embeddings are consumed
    precomputed). This locks it so a future edit can never regress the $0,
    core-only path.
    """
    result = subprocess.run(
        [sys.executable, "-c", _DATA_PROFILE_IMPORT_LIGHT_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"data_profile import-budget check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


# ``langres.data.registry.list_methods`` is a public, import-light discovery API
# (exported from ``langres.data``): it must return the method NAMES without
# pulling ``langres.methods`` — which imports VectorBlocker / RandomForestMatcher /
# EmbeddingScoreMatcher at module scope, dragging in faiss / scikit-learn /
# sentence-transformers. The names live in the ``langres._method_names`` leaf so
# a core-only (or ``[semantic]``-only) user can list them. Subprocess-based for a
# fresh import state (this pytest process is already polluted by other tests).
_LIST_METHODS_SCRIPT = (
    "import sys; import langres.data.registry as r; r.list_methods(); "
    "assert 'langres.methods' not in sys.modules, "
    "'list_methods pulled langres.methods (the heavy dispatch module)'; "
    "leaked = [m for m in ['faiss', 'sklearn', 'sentence_transformers'] if m in sys.modules]; "
    "assert not leaked, f'list_methods leaked heavy modules: {leaked}'; "
    "print('OK')"
)


def test_registry_list_methods_stays_import_light() -> None:
    """``registry.list_methods()`` must not pull ``langres.methods`` or the heavy stack.

    Guards the P2 fix: method NAMES come from the import-light
    ``langres._method_names`` leaf, so name-listing is safe in a core-only /
    partial-extras install even though ``langres.methods`` (dispatch) imports the
    ``[semantic]``/``[trained]`` stack at module scope.
    """
    result = subprocess.run(
        [sys.executable, "-c", _LIST_METHODS_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"list_methods import-budget check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


_TRACKING_MODULES = ["ranx", "mlflow", "wandb"]

_TRACKING_CHECK_SCRIPT = (
    "import sys; import langres; "
    "leaked = [m for m in {modules!r} if m in sys.modules]; "
    "assert not leaked, f'tracking deps leaked into sys.modules: {{leaked}}'; "
    "print('OK')"
).format(modules=_TRACKING_MODULES)


def test_import_langres_excludes_tracking_deps_from_sys_modules() -> None:
    """The S1 tracking layer must not pull ranx/mlflow/wandb on a bare import.

    ``tracking/runs.py`` refs the result models (which need ``ranx``) only under
    ``TYPE_CHECKING``, and the ``ExperimentTracker`` adapters import
    ``mlflow``/``wandb`` lazily -- so eager ``import langres`` stays clean.
    """
    result = subprocess.run(
        [sys.executable, "-c", _TRACKING_CHECK_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"tracking import-budget check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


# The flywheel's back half is root-exported, but its three lazy names
# (``EvalReport``, ``gold_pairs_from_clusters``, ``derive_threshold``) must not
# drag their owning modules into a bare ``import langres``: ``report.eval_report``
# pulls ``data.benchmark``/``core.metrics`` (kept out of the eager graph on
# purpose), and ``training.calibration`` imports scikit-learn ([trained]) at module
# scope. Same fresh-process subprocess pattern as above.
#
# !! THIS LIST IS A DENY LIST, SO IT ROTS OPEN !! Every entry asserts a module is
# ABSENT from ``sys.modules``, which a module that no longer exists satisfies
# trivially -- so a stale path stops guarding without failing. Re-point entries
# when a module moves; never just delete one.
# ``test_root_lazy_module_paths_all_exist`` below is what makes that rule
# enforceable rather than aspirational -- it fails when a path here goes stale.
_ROOT_LAZY_MODULES = [
    "langres.report.eval_report",
    "langres.data.benchmark",
    "langres.training.calibration",
    "langres.data.data_profile",
]

_ROOT_LAZY_SCRIPT = (
    "import sys; import langres; "
    "leaked = [m for m in {modules!r} if m in sys.modules]; "
    "assert not leaked, f'lazy root-export modules were eagerly imported: {{leaked}}'; "
    "print('OK')"
).format(modules=_ROOT_LAZY_MODULES)


def test_import_langres_does_not_eagerly_import_lazy_root_export_modules() -> None:
    """The lazy root exports must stay lazy: bare import pulls none of their modules."""
    result = subprocess.run(
        [sys.executable, "-c", _ROOT_LAZY_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"root-export laziness check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_root_lazy_module_paths_all_exist() -> None:
    """Every path in ``_ROOT_LAZY_MODULES`` must name a module that EXISTS.

    This is the executable half of the deny list above, and it is the whole
    reason that list can be trusted. The laziness check asserts each module is
    *absent* from ``sys.modules`` -- a condition a module that no longer exists
    satisfies perfectly. So a path that goes stale does not fail there; it
    silently stops guarding, and the suite stays green while checking nothing.
    (That is not hypothetical: the `report` extraction left
    ``langres.core.eval_report`` in this list, passing vacuously against a module
    that had ceased to exist.)

    A deny list rots OPEN. This test makes it rot CLOSED: move a module named
    above without re-pointing it, and this goes red instead of going quiet.

    It must live in its own function, not inside the laziness check:
    ``find_spec`` imports the *parent* package to resolve a submodule, which
    would populate ``sys.modules`` and defeat the very absence assertion it
    guards. That check runs in a subprocess, so this one cannot contaminate it.
    """
    missing = [m for m in _ROOT_LAZY_MODULES if importlib.util.find_spec(m) is None]
    assert not missing, (
        f"stale paths in _ROOT_LAZY_MODULES -- these guard NOTHING, because a "
        f"module that does not exist can never appear in sys.modules: {missing}"
    )


# The finetune surface ([finetune], PR-F) must be import-light: resolving the
# ``langres.finetune``/``QLoRA`` symbols and importing ``langres.training.finetune``
# must NOT pull the training stack (peft/trl/bitsandbytes) or torch/transformers --
# they load lazily only inside ``QLoRATrainer.train``. So a core+[llm] user can
# reference the symbols, build a ``QLoRA(...)`` spec, and inject a custom trainer
# without the (Linux-only, heavy) QLoRA deps installed. Fresh-process subprocess
# for an unpolluted ``sys.modules``.
_FINETUNE_MODULES = ["peft", "trl", "bitsandbytes", "torch", "transformers"]

_FINETUNE_IMPORT_LIGHT_SCRIPT = (
    "import sys; import langres; "
    "langres.finetune; langres.QLoRA; langres.run_finetune; "
    "import langres.training.finetune; "
    "leaked = [m for m in {modules!r} if m in sys.modules]; "
    "assert not leaked, f'finetune surface leaked the training stack: {{leaked}}'; "
    "print('OK')"
).format(modules=_FINETUNE_MODULES)


def test_finetune_surface_stays_import_light() -> None:
    """``langres.finetune``/``QLoRA`` + ``training.finetune`` must not pull peft/trl/torch."""
    result = subprocess.run(
        [sys.executable, "-c", _FINETUNE_IMPORT_LIGHT_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"finetune import-budget check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_anymatch_parts_stay_import_light() -> None:
    """The trainable classifier and ``AnyMatch`` load no model library until ``fit``."""
    script = (
        "import sys; import langres.core.matchers.sequence_classifier; "
        "import langres; langres.AnyMatch(tracker='trackio'); "
        "leaked = [m for m in ['torch', 'transformers', 'sklearn', 'litellm'] if m in sys.modules]; "
        "assert not leaked, leaked"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_import_langres_is_fast() -> None:
    """Soft timing budget: a warm ``import langres`` should be well under a second.

    Not a hard CI gate (machine-dependent) -- records the actual number on
    failure so a regression is visible rather than silently tolerated.
    """
    script = (
        "import time; t0 = time.perf_counter(); import langres; print(time.perf_counter() - t0)"
    )
    # Warm-up run (module bytecode cache, filesystem cache) so the measured
    # run reflects steady-state import cost, not first-ever compilation.
    subprocess.run([sys.executable, "-c", "import langres"], capture_output=True, text=True)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    elapsed = float(result.stdout.strip())
    assert elapsed < 2.0, f"import langres took {elapsed:.3f}s (budget: 2.0s)"


# ---------------------------------------------------------------------------
# Spend safety: import must never populate OPENROUTER_API_KEY/etc. from a
# nearby .env (the litellm load_dotenv() footgun).
# ---------------------------------------------------------------------------


def test_import_langres_does_not_leak_env_from_dotenv(tmp_path: Path) -> None:
    """A ``.env`` with a real-looking key must not leak into ``os.environ``.

    Reproduces the actual footgun: litellm's import runs ``load_dotenv()``,
    which walks up the directory tree from cwd looking for a ``.env`` file
    and populates ``os.environ`` from it -- independent of any matcher= choice.
    Runs the subprocess with cwd set to a directory containing exactly that
    kind of ``.env``; since litellm must stay out of sys.modules (previous
    test), the key must never appear.

    Explicitly strips ``OPENROUTER_API_KEY`` from the child's inherited
    environment first: an *earlier* test in this suite legitimately importing
    litellm (e.g. to test ``LLMMatcher`` directly) can itself trigger
    ``load_dotenv()`` in THIS pytest process, populating the real key from the
    repo's own ``.env`` a few directories up -- that's a pre-existing fact of
    running this suite locally with a real key configured, not a regression
    this test is checking for. Isolating it here keeps the assertion about
    ``import langres`` specifically, not about the ambient dev environment.
    """
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=sk-test-canary-should-not-leak\n")
    child_env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    script = (
        "import os; import langres; "
        "assert 'OPENROUTER_API_KEY' not in os.environ, "
        "'OPENROUTER_API_KEY leaked into os.environ via import langres'; "
        "print('OK')"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=child_env,
    )
    assert result.returncode == 0, (
        f"spend-safety check failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


# ---------------------------------------------------------------------------
# Lazy attribute resolution (PEP 562 __getattr__) -- in-process, exercising
# the actual resolution/caching/error paths of each __getattr__.
# ---------------------------------------------------------------------------


#: Implementations ``langres.core`` deliberately no longer re-exports, and the
#: package that owns each one now. Data for
#: ``TestCoreLazyGetattr::test_implementations_are_not_re_exported``.
_MOVED_OFF_THE_FACADE: dict[str, str] = {
    "AllPairsBlocker": "langres.core.blockers",
    "CompositeBlocker": "langres.core.blockers",
    "KeyBlocker": "langres.core.blockers",
    "VectorBlocker": "langres.core.blockers",
    "StringComparator": "langres.core.comparators",
    "AnchorStore": "langres.curation.anchor_store",
    "Canonicalizer": "langres.curation.canonicalizer",
    "CorrelationClusterer": "langres.core.clusterers",
    "CascadeMatcher": "langres.core.matchers",
    "EmbeddingScoreMatcher": "langres.core.matchers",
    "WeightedAverageMatcher": "langres.core.matchers",
    "LLMMatcher": "langres.core.matchers",
    "RandomForestMatcher": "langres.core.matchers.random_forest_judge",
    "SelectMatcher": "langres.core.matchers.select_judge",
    "SentenceTransformerEmbedder": "langres.core.embeddings",
    "FakeEmbedder": "langres.core.embeddings",
    "FAISSIndex": "langres.core.indexes",
    "VectorIndex": "langres.core.indexes",
    "PipelineDebugger": "langres.metrics.debugging",
}


class TestCoreLazyGetattr:
    """``langres.core.__getattr__`` for the optional-extra symbols left on the facade.

    ``langres.core`` carries **contracts** only, so the lazy names here are the
    contract-adjacent handful that still need an extra: ``Calibrator``
    (scikit-learn, ``[trained]``) and the ``MlflowTracker``/``WandbTracker``
    adapters. The *implementations* keep their own lazy seams in the packages
    that own them -- covered by ``TestBlockersPackageLazyGetattr`` and
    ``TestModulesPackageLazyGetattr`` below, which assert exactly the
    resolve/cache/actionable-ImportError behaviour this class used to assert
    for the same classes via the facade.
    """

    def test_calibrator_resolves_and_caches(self) -> None:
        pytest.importorskip("sklearn", reason="requires the [trained] extra")
        import langres.core as core

        cal = core.Calibrator
        from langres.training.calibration import Calibrator

        assert cal is Calibrator
        # Cached on the module namespace -- a second access must not re-hit
        # __getattr__ (it's now a plain module attribute).
        assert core.__dict__["Calibrator"] is Calibrator

    def test_implementations_are_not_re_exported(self) -> None:
        """The facade is contracts-only: an implementation must NOT resolve here.

        This is the regression guard for the facade-emptying wave -- re-adding
        any of these to a ``core/_exports`` fragment puts ``langres.core`` back
        above the components it sits beneath and re-knots the import graph
        (``tests/test_import_tangle.py`` is the ratchet that measures the cost).
        """
        import langres.core as core

        for name, owner in _MOVED_OFF_THE_FACADE.items():
            assert name not in core.__all__, (
                f"{name} is back in langres.core.__all__ -- it is an implementation "
                f"and belongs to {owner}"
            )
            # ImportError where 0.3 exported the name (see tests/test_upgrade.py).
            with pytest.raises((AttributeError, ImportError), match=name):
                getattr(core, name)

    def test_contracts_are_still_re_exported(self) -> None:
        """The other half of the split: the contracts stay on the facade."""
        import langres.core as core

        for name in (
            "Blocker",
            "Comparator",
            "Matcher",
            "GroupwiseMatcher",
            "Clusterer",
            "Resolver",
            "ERCandidate",
            "PairwiseJudgement",
            "register",
        ):
            assert name in core.__all__, f"{name} is a contract and must stay on langres.core"
            assert getattr(core, name) is not None

    def test_calibrator_raises_actionable_import_error_when_trained_absent(self) -> None:
        """Core-only install (no [trained]): a real, un-simulated ImportError.

        Unlike ``test_missing_dependency_raises_actionable_import_error``
        below (which *simulates* absence via monkeypatching so it also runs
        when the extra IS installed), this exercises the genuine failure path
        -- meaningful only in a core-only environment, so it skips itself when
        scikit-learn is actually importable.
        """
        if _import_ok("sklearn"):
            pytest.skip("scikit-learn is installed ([trained] extra present) -- nothing to observe")
        import langres.core as core

        with pytest.raises(ImportError, match=r"langres\.core\.Calibrator.*langres\[trained\]"):
            core.Calibrator  # noqa: B018

    def test_unknown_attribute_raises_attribute_error(self) -> None:
        import langres.core as core

        with pytest.raises(AttributeError, match="not_a_real_attribute"):
            core.not_a_real_attribute  # noqa: B018

    def test_missing_dependency_raises_actionable_import_error(self, monkeypatch) -> None:
        """A missing [trained] package surfaces a 'pip install' hint, not a raw traceback."""
        import importlib

        import langres.core as core

        # __getattr__ caches a successful resolution onto the module namespace
        # (see its docstring) -- an earlier test in this file may have already
        # resolved and cached Calibrator, which would make this access skip
        # __getattr__ entirely. Clear it so the patched import is actually hit.
        monkeypatch.delitem(vars(core), "Calibrator", raising=False)

        real_import_module = importlib.import_module

        def _fail_for_sklearn(name: str, *args: object, **kwargs: object) -> object:
            if name == "langres.training.calibration":
                raise ModuleNotFoundError("No module named 'sklearn'")
            return real_import_module(name, *args, **kwargs)

        monkeypatch.setattr(core.importlib, "import_module", _fail_for_sklearn)
        with pytest.raises(ImportError, match=r"langres\.core\.Calibrator.*langres\[trained\]"):
            core.Calibrator  # noqa: B018


class TestRootLazyGetattr:
    """``langres.__getattr__``: the flywheel root exports (paved road).

    The loop's back half is importable from ``langres`` directly -- eagerly
    where free (the harvest surface is already in the eager import graph via
    ``langres.core``), lazily where it would add import weight (see
    ``test_import_langres_does_not_eagerly_import_lazy_root_export_modules``).
    """

    def test_harvest_surface_is_eagerly_root_exported(self) -> None:
        import langres
        from langres.curation import harvest

        assert langres.Correction is harvest.Correction
        assert langres.CorrectionLog is harvest.CorrectionLog
        assert langres.harvest_labeled_pairs is harvest.harvest_labeled_pairs
        assert langres.derive_threshold_from_pairs is harvest.derive_threshold_from_pairs

    def test_eval_report_resolves_and_caches(self) -> None:
        import langres
        from langres.report.eval_report import EvalReport

        assert langres.EvalReport is EvalReport
        # Cached on the module namespace -- a second access must not re-hit
        # __getattr__ (it's now a plain module attribute).
        assert vars(langres)["EvalReport"] is EvalReport

    def test_gold_pairs_from_clusters_resolves(self) -> None:
        import langres
        from langres.data.benchmark import gold_pairs_from_clusters

        assert langres.gold_pairs_from_clusters is gold_pairs_from_clusters

    def test_derive_threshold_resolves(self) -> None:
        pytest.importorskip("sklearn", reason="requires the [trained] extra")
        import langres

        from langres.training.calibration import derive_threshold

        assert langres.derive_threshold is derive_threshold

    def test_unknown_attribute_raises_attribute_error(self) -> None:
        import langres

        with pytest.raises(AttributeError, match="not_a_real_attribute"):
            langres.not_a_real_attribute  # noqa: B018

    def test_derive_threshold_missing_sklearn_raises_actionable_import_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing [trained] extra surfaces a 'pip install' hint, not a raw traceback."""
        import langres

        # Clear any cached resolution from an earlier test so __getattr__ runs.
        monkeypatch.delitem(vars(langres), "derive_threshold", raising=False)

        def _fail(name: str) -> object:
            raise ModuleNotFoundError("No module named 'sklearn'")

        monkeypatch.setattr(langres.importlib, "import_module", _fail)
        with pytest.raises(ImportError, match=r"langres\.derive_threshold.*langres\[trained\]"):
            langres.derive_threshold  # noqa: B018

    def test_no_extra_symbol_propagates_import_error_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """EvalReport needs no extra: an ImportError from it is a genuine bug
        and must propagate as-is, never dressed up as a 'pip install' hint."""
        import langres

        monkeypatch.delitem(vars(langres), "EvalReport", raising=False)

        def _fail(name: str) -> object:
            raise ModuleNotFoundError("No module named 'nonsense_dep'")

        monkeypatch.setattr(langres.importlib, "import_module", _fail)
        with pytest.raises(ModuleNotFoundError, match="nonsense_dep"):
            langres.EvalReport  # noqa: B018


class TestClientsLazyGetattr:
    """``langres.clients.__getattr__`` for ``create_llm_client``/``create_wandb_tracker``."""

    def test_create_llm_client_resolves(self) -> None:
        pytest.importorskip("litellm", reason="requires the [llm] extra")
        import langres.clients as clients

        from langres.clients.llm import create_llm_client

        assert clients.create_llm_client is create_llm_client

    def test_create_wandb_tracker_resolves(self) -> None:
        import langres.clients as clients

        from langres.tracking.factories import create_wandb_tracker

        assert clients.create_wandb_tracker is create_wandb_tracker

    def test_unknown_attribute_raises_attribute_error(self) -> None:
        import langres.clients as clients

        with pytest.raises(AttributeError, match="not_a_real_attribute"):
            clients.not_a_real_attribute  # noqa: B018


class TestBlockersPackageLazyGetattr:
    """``langres.core.blockers.__getattr__`` for ``VectorBlocker``."""

    def test_vector_blocker_resolves_via_package_path(self) -> None:
        pytest.importorskip("faiss", reason="requires the [semantic] extra")
        import langres.core.blockers as blockers

        from langres.core.blockers.vector import VectorBlocker

        assert blockers.VectorBlocker is VectorBlocker
        # Cached on the module namespace -- a second access must not re-hit
        # __getattr__ (matches core/clients/modules' lazy loaders).
        assert blockers.__dict__["VectorBlocker"] is VectorBlocker

    def test_unknown_attribute_raises_attribute_error(self) -> None:
        import langres.core.blockers as blockers

        with pytest.raises(AttributeError, match="not_a_real_attribute"):
            blockers.not_a_real_attribute  # noqa: B018


class TestModulesPackageLazyGetattr:
    """``langres.core.matchers.__getattr__`` for LLMMatcher/LLMMatcher/CascadeChainMatcher."""

    def test_llm_judge_resolves_via_package_path(self) -> None:
        pytest.importorskip("litellm", reason="requires the [llm] extra")
        import langres.core.matchers as modules_pkg

        from langres.core.matchers.llm_judge import LLMMatcher

        assert modules_pkg.LLMMatcher is LLMMatcher

    def test_llm_judge_module_resolves_via_package_path(self) -> None:
        pytest.importorskip("litellm", reason="requires the [llm] extra")
        import langres.core.matchers as modules_pkg

        from langres.core.matchers.llm_judge import LLMMatcher

        assert modules_pkg.LLMMatcher is LLMMatcher

    def test_cascade_module_resolves_via_package_path(self) -> None:
        pytest.importorskip("litellm", reason="requires the [llm] extra")
        pytest.importorskip("sentence_transformers", reason="requires the [semantic] extra")
        import langres.core.matchers as modules_pkg

        from langres.core.matchers.cascade import CascadeChainMatcher

        assert modules_pkg.CascadeChainMatcher is CascadeChainMatcher

    def test_unknown_attribute_raises_attribute_error(self) -> None:
        import langres.core.matchers as modules_pkg

        with pytest.raises(AttributeError, match="not_a_real_attribute"):
            modules_pkg.not_a_real_attribute  # noqa: B018

    def test_missing_dependency_raises_actionable_import_error(self, monkeypatch) -> None:
        import langres.core.matchers as modules_pkg

        # See the analogous comment in TestCoreLazyGetattr: clear any cached
        # resolution from an earlier test so __getattr__ actually runs.
        monkeypatch.delitem(vars(modules_pkg), "LLMMatcher", raising=False)

        def _fail(name: str) -> object:
            raise ModuleNotFoundError("No module named 'litellm'")

        monkeypatch.setattr(modules_pkg.importlib, "import_module", _fail)
        with pytest.raises(ImportError, match=r"langres\.core\.matchers\.LLMMatcher.*llm"):
            modules_pkg.LLMMatcher  # noqa: B018
