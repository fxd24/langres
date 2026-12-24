"""One method registry: judge/method name -> :class:`MethodSpec` (closes #55's debt).

Before this module, a *name-selectable* judge had to be wired into three
hand-rolled dispatch switches -- ``core/presets.py:build_judge`` (the verbs),
``core/resolver.py:_build_module_for_judge`` (``ERModel.from_schema``), and
``methods.py:_make_module_builder`` (the benchmark harness) -- and the same
string could mean different things per layer (``llm_judge`` the *method* built
``LLMMatcher`` while ``zero_shot_llm`` the *judge name* built ``DSPyMatcher``).
Every site resolves through this one registry, so a judge name maps to exactly
one construction everywhere, together with its identity metadata: the score
family it emits, its default decision threshold, and the underlying model id
stamped on results (see the model-identity design note,
``docs/research/20260713_model_identity_and_hub.md``).

W4 removed the first of those three sites: ``core/presets.py`` and its
``matcher="auto"`` allowlist are gone, leaving ``from_schema`` and the
benchmark harness. The registry does NOT replace each layer's *policy* -- what
is unified is the construction and the metadata, one spec per name, looked up
by everyone.

Id grammar (decided once, deliberately): **bare names are built-ins**;
``/`` is **reserved** for future HF-style author namespacing of third-party
methods (``"jdoe/ditto"``). :func:`get_method` and :func:`register_method`
both reject slashed ids today so the namespace stays clean until the
entry-points publishing seam (v0.4) defines it. ``model=`` stays an
orthogonal kwarg -- model ids contain slashes themselves
(``openrouter/openai/gpt-4o-mini``), so the model axis never rides inside the
method id.

Import discipline: this module is eager-imported by ``langres.core``, so every
builder lazy-imports its judge class inside the build function -- dspy, litellm,
scikit-learn and friends must stay out of ``sys.modules`` on a bare
``import langres`` (see ``tests/test_import_budget.py``).
"""

from __future__ import annotations

import difflib
import warnings
from collections.abc import Callable
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, model_validator

from langres.core.comparator import Comparator
from langres.core.comparators import StringComparator
from langres.core.matcher import Matcher
from langres.core.model_ref import (
    DEFAULT_EMBEDDING_MODEL,
    IN_PROCESS_KINDS,
    LITELLM_ROUTABLE_KINDS,
    SERVED_KINDS,
    BackboneKind,
    ModelRef,
    UnsupportedBackboneError,
    normalize_model_ref,
)
from langres.core.score_type import DEFAULT_THRESHOLDS, ScoreType

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "MethodSpec",
    "UnknownMethodError",
    "get_method",
    "list_methods",
    "register_method",
]

# ``DEFAULT_EMBEDDING_MODEL`` is re-exported (not defined) here: it now lives in
# the stdlib-only ``core.model_ref`` leaf beside the rest of the backbone
# vocabulary, so ``core.embeddings`` can share the ONE literal without importing
# this registry (which would knot the graph). It stays in ``__all__`` because
# ``from langres.core.method_registry import DEFAULT_EMBEDDING_MODEL`` is an
# existing import path. The old comment here claimed it was "defined once so the
# construction sites cannot drift" -- it was in fact copied twice more into
# ``core/embeddings.py``, which is exactly the drift it claimed to prevent.

#: Install line for the ``[llm]`` extra, woven into the actionable ImportError
#: an LLM-family builder raises when its lazy import fails.
_INSTALL_LLM_EXTRA = "`uv sync --extra llm` or `pip install 'langres[llm]'`"

#: Install line for the ``[trained]`` extra, woven into the actionable
#: ImportError the supervised ``random_forest`` builder raises when scikit-learn
#: is absent (the same shape as ``_INSTALL_LLM_EXTRA``).
_INSTALL_TRAINED_EXTRA = "`uv sync --extra trained` or `pip install 'langres[trained]'`"


class UnknownMethodError(ValueError):
    """Raised when a judge/method name is not registered (or uses reserved grammar).

    Subclasses :class:`ValueError` so pre-registry callers that caught
    ``ValueError`` from the old dispatch switches keep working. The message
    carries the available names and a ``difflib`` did-you-mean suggestion.
    """


class MethodSpec(BaseModel):
    """One name-selectable judge method: builder + identity metadata.

    The single registration seam for judges (closing issue #55's three-site
    wiring debt): registering a spec makes the name resolvable by the verbs
    (subject to their allowlist), ``Resolver.from_schema``, and the benchmark
    harness alike.

    Attributes:
        name: The registry key (bare, slash-free -- see the module docstring's
            id grammar).
        build: The module builder. Called as ``build(schema, *, model,
            entity_noun, client, comparator, **params)`` where ``model`` may be
            ``None`` (the builder falls back to its own default),
            ``client`` is an optional injected LLM client/LM (tests, the
            benchmark harness), ``comparator`` is an optional pre-built
            :class:`~langres.core.comparator.Comparator` (so custom
            weights/excludes flow into feature-spec-driven judges), and
            ``params`` are judge-specific knobs (e.g. ``prompt_template`` for
            ``"prompt_llm"``). Unknown params fail loudly (``TypeError``).
        score_type: The :class:`~langres.core.models.PairwiseJudgement`
            score-family tag this judge emits -- used as the fallback label
            when a run produces no judgements.
        default_threshold: The decision threshold used when a caller passes
            ``threshold=None`` (E12: score scales differ per family, so each
            method carries its own sane default). **Omit it and it is filled
            from the method's own ``score_type`` via**
            :data:`~langres.core.score_type.DEFAULT_THRESHOLDS`, which is where
            a family's shipped cut is written down. Set it explicitly only to
            *override* the family -- a per-method deviation someone should have
            to justify. Before this defaulted from the family, **eight** specs
            each spelled out the same two literals, and a change to the family's
            cut would have moved some of them and silently left the rest behind.
        default_model: The underlying model id when the caller names none --
            the value stamped on results as ``model`` (``None`` for judges
            with no model at all, e.g. pure-string similarity).
        accepted_kinds: The backbone :data:`~langres.core.model_ref.BackboneKind`
            forms this method can actually run. **Empty means the method has no
            model slot at all** (pure string similarity), so a caller's
            ``model=`` is an error rather than a silently-dropped argument.

            This replaces the old ``accepts_model: bool``, which could only say
            *whether* a slot took a backbone, never *which kinds* — so the
            DSPy-backed methods advertised ``accepts_model=True`` while
            meaning "a litellm id **string**", and a local path or
            ``{base, adapter}`` was forwarded into ``DSPyMatcher(model=...)`` to
            die deep inside litellm. Declaring the kinds turns that into a typed
            error at construction, and the bool falls out of it
            (``accepts_model`` == ``bool(accepted_kinds)``).
        needs_comparator: Whether the pipeline must attach per-feature
            comparison vectors for this judge to score (drives the
            ``Comparator`` slot in the assembled ``Resolver``).
        requires_extra: The optional-dependency extra this judge needs
            (``"llm"``, ``"trained"``), or ``None``. The builder raises an
            actionable ``ImportError`` naming the install line when the extra
            is missing.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    build: Callable[..., Matcher[Any]]
    score_type: str
    default_threshold: float = 0.5
    default_model: str | None = None
    accepted_kinds: frozenset[BackboneKind] = frozenset()
    needs_comparator: bool = False
    requires_extra: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_threshold_from_family(cls, data: Any) -> Any:
        """Fill an omitted ``default_threshold`` from the method's ``score_type``.

        ``mode="before"`` because it must distinguish *omitted* from *explicitly
        0.5*, and after validation the field default has already erased that
        difference.

        An unrecognized ``score_type`` is left alone and keeps the field default
        of ``0.5``. Note what that does **not** mean: ``score_type`` is typed
        plain ``str``, not :data:`~langres.core.score_type.ScoreType`, so nothing
        downstream rejects a typo'd family either -- it is simply accepted with a
        ``0.5`` cut. (An earlier version of this docstring claimed "the field's
        own validation owns that error", which was wrong; there is no such
        validation. Tightening the annotation is a separate change with its own
        blast radius across every registered spec and third-party method.)
        """
        if isinstance(data, dict) and "default_threshold" not in data:
            family = data.get("score_type")
            if family in DEFAULT_THRESHOLDS:
                return {**data, "default_threshold": DEFAULT_THRESHOLDS[cast(ScoreType, family)]}
        return data

    def check_backbone(self, model: str | dict[str, str] | ModelRef | None) -> ModelRef | None:
        """Validate a caller's ``model=`` against this method's ``accepted_kinds``.

        The ONE place a caller's backbone is checked before construction, so
        every dispatch path (verbs, ``Resolver.from_schema``, the benchmark
        harness) rejects the same refs with the same message.

        Returns ``None`` when the caller named no model (the method's
        ``default_model``, if any, then stands).

        Raises:
            UnsupportedBackboneError: The method has no model slot, or the ref's
                kind is not one this method can run.
            InvalidModelRefError: ``model`` is malformed (from normalization).
        """
        if model is None:
            return None
        if not self.accepted_kinds:
            raise UnsupportedBackboneError(
                f"method {self.name!r} has no model slot, so model={model!r} would be silently "
                f"ignored. It scores without a model"
                + (f" (its fixed identity is {self.default_model!r})" if self.default_model else "")
                + ". Drop the model= argument, or pick a method that takes one: "
                + ", ".join(sorted(n for n, s in _METHOD_REGISTRY.items() if s.accepted_kinds))
                + "."
            )
        ref = normalize_model_ref(model)
        if ref.kind not in self.accepted_kinds:
            raise UnsupportedBackboneError(
                f"method {self.name!r} cannot run a {ref.kind!r} backbone ({ref.base!r}): it "
                f"accepts {', '.join(map(repr, sorted(self.accepted_kinds)))}. "
                + (
                    "This method is DSPy-backed, and DSPy routes every completion through "
                    "litellm — it has no in-process route. Serve the model and pass "
                    '{"base": ..., "kind": "endpoint", "api_base": ...}, or use a method '
                    "backed by LLMMatcher (e.g. 'prompt_llm'), which runs local weights "
                    "in-process."
                    if IN_PROCESS_KINDS & {ref.kind}
                    else "Name a backbone of an accepted kind."
                )
            )
        # An unmerged PEFT adapter must be assembled in-process, which only a
        # method supporting EVERY in-process kind can do. A litellm-only method
        # nominally accepts `hf` (see LITELLM_ROUTABLE_KINDS) but cannot assemble
        # anything, so the kind check above would otherwise wave an adapter
        # through to fail later, deeper, and less legibly.
        if ref.adapter is not None and not IN_PROCESS_KINDS <= self.accepted_kinds:
            raise UnsupportedBackboneError(
                f"method {self.name!r} cannot run an unmerged base+adapter ref "
                f"(base={ref.base!r}, adapter={ref.adapter!r}): assembling a PEFT adapter "
                "needs an in-process backend, and this method runs its model over litellm. "
                "Use a method backed by LLMMatcher (e.g. 'prompt_llm'), or merge the adapter "
                "into the base weights and reference the merged model."
            )
        return ref


_METHOD_REGISTRY: dict[str, MethodSpec] = {}


def _reject_namespaced(name: str) -> None:
    """Reject a slashed method id (reserved grammar -- see module docstring)."""
    if "/" in name:
        raise UnknownMethodError(
            f"unknown method {name!r}: '/' in a method id is reserved for future "
            "author-namespaced third-party methods ('author/method'); built-in "
            "methods use bare names. If you meant to pick a model, pass it as the "
            "separate model= argument (model ids like 'openrouter/openai/gpt-4o-mini' "
            "keep their slashes there)."
        )


def register_method(spec: MethodSpec) -> None:
    """Register ``spec`` under ``spec.name``.

    Args:
        spec: The method spec to register.

    Raises:
        UnknownMethodError: If ``spec.name`` contains ``/`` (reserved for the
            future ``author/method`` namespace -- v0.4's entry-points seam
            defines it; until then every registered name is bare).
        ValueError: If ``spec.name`` is already registered (loud collision,
            mirroring ``core.registry.register``).
    """
    _reject_namespaced(spec.name)
    if spec.name in _METHOD_REGISTRY:
        raise ValueError(f"Method '{spec.name}' is already registered")
    _METHOD_REGISTRY[spec.name] = spec


def get_method(name: str) -> MethodSpec:
    """Look up a registered :class:`MethodSpec` by name.

    Raises:
        UnknownMethodError: If ``name`` is not registered (message lists the
            available names with a did-you-mean suggestion), or contains the
            reserved ``/`` namespace separator.
    """
    _reject_namespaced(name)
    spec = _METHOD_REGISTRY.get(name)
    if spec is None:
        available = sorted(_METHOD_REGISTRY)
        suggestions = difflib.get_close_matches(name, available, n=3)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise UnknownMethodError(
            f"unknown method {name!r}.{hint} Available methods: {', '.join(available)}"
        )
    return spec


def list_methods() -> list[str]:
    """Every registered method name, sorted."""
    return sorted(_METHOD_REGISTRY)


# ---------------------------------------------------------------------------
# Built-in specs
# ---------------------------------------------------------------------------
# Builders share one calling convention (see MethodSpec.build) and lazy-import
# anything beyond the always-installed core deps (import-budget discipline).


def _llm_extra_error(name: str, missing: str) -> ImportError:
    """The actionable [llm]-extra ImportError every LLM-family builder raises."""
    return ImportError(
        f'judge "{name}" needs the [llm] extra ({missing} is not installed). '
        f"Install it with {_INSTALL_LLM_EXTRA}."
    )


def _trained_extra_error(name: str, missing: str) -> ImportError:
    """The actionable [trained]-extra ImportError the random-forest builder raises."""
    return ImportError(
        f'judge "{name}" needs the [trained] extra ({missing} is not installed). '
        f"Install it with {_INSTALL_TRAINED_EXTRA}."
    )


def _feature_specs(schema: type[BaseModel], comparator: Comparator[Any] | None) -> Any:
    """Feature specs from the caller's comparator (custom weights win) or the schema."""
    return (
        comparator if comparator is not None else StringComparator.from_schema(schema)
    ).feature_specs


def _build_string(
    schema: type[BaseModel],
    *,
    model: str | None = None,
    entity_noun: str = "entity",
    client: Any = None,
    comparator: Comparator[Any] | None = None,
) -> Matcher[Any]:
    """``string`` / ``weighted_average``: missing-aware weighted string similarity."""
    from langres.core.matchers.weighted_average import WeightedAverageMatcher

    return WeightedAverageMatcher(feature_specs=_feature_specs(schema, comparator))


def _build_embedding(
    schema: type[BaseModel],
    *,
    model: str | None = None,
    entity_noun: str = "entity",
    client: Any = None,
    comparator: Comparator[Any] | None = None,
) -> Matcher[Any]:
    """``embedding`` / ``embedding_cosine``: pass the blocker's cosine similarity through."""
    from langres.core.matchers.embedding_score import EmbeddingScoreMatcher

    return EmbeddingScoreMatcher()


def _build_zero_shot_llm(
    schema: type[BaseModel],
    *,
    model: str | None = None,
    entity_noun: str = "entity",
    client: Any = None,
    comparator: Comparator[Any] | None = None,
) -> Matcher[Any]:
    """``zero_shot_llm`` / ``dspy_judge``: the DSPy ChainOfThought judge, price pinned."""
    from langres.clients.openrouter import DEFAULT_OPENROUTER_MODEL, dspy_price_per_1k

    try:
        from langres.core.matchers.dspy_judge import DSPyMatcher
    except ImportError as exc:
        raise _llm_extra_error("zero_shot_llm", "dspy") from exc

    resolved_model = model or DEFAULT_OPENROUTER_MODEL
    judge: DSPyMatcher[Any] = DSPyMatcher(lm=client, model=resolved_model, entity_noun=entity_noun)
    # Honest-cost seam: DSPyMatcher prices each pair as tokens/1000 * price. Its
    # price defaults to $0, so without this pin a real paid run would report $0
    # and the verbs' spend cap could never trip (unknown models stay $0 --
    # the callers warn about that blind cap).
    judge.price_per_1k_tokens = dspy_price_per_1k(resolved_model)
    return judge


def _build_prompt_llm(
    schema: type[BaseModel],
    *,
    model: str | None = None,
    entity_noun: str = "entity",
    client: Any = None,
    comparator: Comparator[Any] | None = None,
    **params: Any,
) -> Matcher[Any]:
    """``prompt_llm`` / ``llm_judge``: the prompt-seam ``LLMMatcher`` (issue #103).

    ``params`` flow straight into :class:`~langres.core.matchers.llm_judge.LLMMatcher`
    (``prompt_template``, ``system_prompt``, ``response_parser`` /
    ``record_serializer`` -- registered *names* serialize, see
    ``llm_judge.RESPONSE_PARSERS`` -- ``on_parse_error``, ``temperature``,
    ``provider``, ``confidence``); an unknown param fails loudly.
    """
    from langres.clients.openrouter import DEFAULT_OPENROUTER_MODEL

    try:
        from langres.core.matchers.llm_judge import LLMMatcher
    except ImportError as exc:
        raise _llm_extra_error("prompt_llm", "litellm") from exc

    judge: LLMMatcher[Any] = LLMMatcher(
        client=client,
        model=model or DEFAULT_OPENROUTER_MODEL,
        entity_noun=entity_noun,
        **params,
    )
    return judge


def _build_select_judge(
    schema: type[BaseModel],
    *,
    model: str | None = None,
    entity_noun: str = "entity",
    client: Any = None,
    comparator: Comparator[Any] | None = None,
) -> Matcher[Any]:
    """``select_judge``: ComEM-style set-wise judge (one LLM call per anchor group)."""
    from langres.clients.openrouter import DEFAULT_OPENROUTER_MODEL, dspy_price_per_1k

    try:
        from langres.core.matchers.select_judge import SelectMatcher
    except ImportError as exc:
        raise _llm_extra_error("select_judge", "dspy") from exc

    resolved_model = model or DEFAULT_OPENROUTER_MODEL
    judge: SelectMatcher[Any] = SelectMatcher(lm=client, model=resolved_model)
    judge.price_per_1k_tokens = dspy_price_per_1k(resolved_model)
    return judge


def _build_rapidfuzz(
    schema: type[BaseModel],
    *,
    model: str | None = None,
    entity_noun: str = "entity",
    client: Any = None,
    comparator: Comparator[Any] | None = None,
) -> Matcher[Any]:
    """``rapidfuzz``: classical string baseline over the schema's comparable fields.

    Reuses ``StringComparator.from_schema``'s field selection and weights so
    ``rapidfuzz`` and ``weighted_average`` score on the *same* fields. The
    ``-> ""`` for a missing value is RapidfuzzMatcher's documented convention;
    it makes a field absent on *both* records a perfect match -- an intrinsic
    property of the classical baseline, deliberately preserved (the benchmark
    race is meant to surface exactly such method differences).
    """
    from langres.core.matchers.rapidfuzz import RapidfuzzMatcher

    def field_getter(field: str) -> Callable[[Any], str]:
        def get(entity: Any) -> str:
            value = getattr(entity, field, None)
            return value if isinstance(value, str) else ""

        return get

    specs = _feature_specs(schema, comparator)
    for spec in specs:
        if spec.kind != "string":
            raise ValueError(
                f"rapidfuzz compares text only, so it cannot use the {spec.kind} feature "
                f"{spec.name!r}. Use 'weighted_average'."
            )
    extractors = {spec.name: (field_getter(spec.name), spec.weight) for spec in specs}
    return RapidfuzzMatcher(field_extractors=extractors)


def _build_cascade(
    schema: type[BaseModel],
    *,
    model: str | None = None,
    entity_noun: str = "entity",
    client: Any = None,
    comparator: Comparator[Any] | None = None,
    cascade_low: float = 0.3,
    cascade_high: float = 0.9,
) -> Matcher[Any]:
    """``cascade``: embedding early-exit + LLM on the uncertain band.

    ``CascadeChainMatcher`` requires a non-empty ``llm_api_key`` at construction even
    when no pair escalates; a placeholder satisfies that and the real client (a
    mock in tests, a live one in paid runs) is injected, so no live key is ever
    needed at build time. The injected client must be **OpenAI-shaped**
    (``client.chat.completions.create(...)``), unlike ``llm_judge``'s
    LiteLLM-shaped ``client.completion(...)``.
    """
    from langres.clients.openrouter import DEFAULT_OPENROUTER_MODEL

    try:
        from langres.core.matchers.cascade import CascadeChainMatcher
    except ImportError as exc:
        raise _llm_extra_error("cascade", "litellm") from exc

    with warnings.catch_warnings():
        # CascadeChainMatcher is deprecated in favor of CascadeMatcher (T3), but this
        # registry still constructs it deliberately (migration tracked in
        # TODOS.md). Suppress the DeprecationWarning at this one sanctioned
        # construction site so run_methods("cascade") stays noise-free.
        warnings.simplefilter("ignore", DeprecationWarning)
        module: Matcher[Any] = CascadeChainMatcher(
            llm_model=model or DEFAULT_OPENROUTER_MODEL,
            llm_api_key="injected",
            low_threshold=cascade_low,
            high_threshold=cascade_high,
        )
    if client is not None:
        module._llm_client = client  # type: ignore[attr-defined]
    return module


def _build_fellegi_sunter(
    schema: type[BaseModel],
    *,
    model: str | None = None,
    entity_noun: str = "entity",
    client: Any = None,
    comparator: Comparator[Any] | None = None,
) -> Matcher[Any]:
    """``fellegi_sunter``: unsupervised EM-fit probabilistic record linkage."""
    from langres.core.comparators import StringComparator
    from langres.core.matchers.fellegi_sunter import FellegiSunterMatcher

    fs_comparator = comparator if comparator is not None else StringComparator.from_schema(schema)
    # FellegiSunterMatcher is typed against StringComparator, the concrete class
    # StringComparator.from_schema returns; a caller-supplied `comparator` is only
    # typed as the Comparator ABC, hence the cast.
    return FellegiSunterMatcher(comparator=cast(StringComparator[Any], fs_comparator))


def _build_random_forest(
    schema: type[BaseModel],
    *,
    model: str | None = None,
    entity_noun: str = "entity",
    client: Any = None,
    comparator: Comparator[Any] | None = None,
) -> Matcher[Any]:
    """``random_forest``: supervised sklearn forest over comparator similarities."""
    try:
        from langres.core.matchers.random_forest_judge import RandomForestMatcher
    except ImportError as exc:
        raise _trained_extra_error("random_forest", "scikit-learn") from exc

    return RandomForestMatcher(feature_specs=_feature_specs(schema, comparator))


def _register_builtins() -> None:
    """Seed the registry with the built-in methods (module import time).

    ``default_model`` for the LLM family deliberately references
    ``clients.openrouter.DEFAULT_OPENROUTER_MODEL`` so the registry and every
    builder agree on one literal.
    """
    from langres.clients.openrouter import DEFAULT_OPENROUTER_MODEL

    specs = [
        # -- The name-selectable judge family (from_schema's allowlist) -------
        MethodSpec(
            name="string",
            build=_build_string,
            score_type="heuristic",
            needs_comparator=True,
        ),
        MethodSpec(
            name="embedding",
            build=_build_embedding,
            score_type="sim_cos",
            # The judge scores the preset-built VectorBlocker's cosine sims,
            # so the pipeline's model IS the pinned embedder.
            default_model=DEFAULT_EMBEDDING_MODEL,
            # The embedder backbone is loaded in-process by the VectorBlocker this
            # method's pipeline pins; build_resolver threads the caller's model= to it.
            accepted_kinds=IN_PROCESS_KINDS,
        ),
        MethodSpec(
            name="zero_shot_llm",
            build=_build_zero_shot_llm,
            score_type="prob_llm",
            default_model=DEFAULT_OPENROUTER_MODEL,
            # DSPy-backed: litellm-only, so a local dir/adapter is rejected at
            # construction (B10). `hf` is admitted -- see LITELLM_ROUTABLE_KINDS.
            accepted_kinds=LITELLM_ROUTABLE_KINDS,
            requires_extra="llm",
        ),
        MethodSpec(
            name="prompt_llm",
            build=_build_prompt_llm,
            score_type="prob_llm",
            default_model=DEFAULT_OPENROUTER_MODEL,
            # LLMMatcher-backed: litellm AND a transformers backend.
            accepted_kinds=SERVED_KINDS | IN_PROCESS_KINDS,
            requires_extra="llm",
        ),
        # -- The benchmark-harness method names (methods.py race) ------------
        # Historical aliases keep their exact pre-registry construction; each
        # name has ONE meaning everywhere now (e.g. "llm_judge" builds LLMMatcher
        # on every path -- it shares prompt_llm's builder).
        MethodSpec(
            name="rapidfuzz",
            build=_build_rapidfuzz,
            score_type="heuristic",
        ),
        MethodSpec(
            name="weighted_average",
            build=_build_string,
            score_type="heuristic",
            needs_comparator=True,
        ),
        MethodSpec(
            name="embedding_cosine",
            build=_build_embedding,
            score_type="sim_cos",
            # No default_model: the benchmark path scores whatever embedder the
            # dataset's pinned blocker used -- unknown at spec level.
        ),
        MethodSpec(
            name="llm_judge",
            build=_build_prompt_llm,
            score_type="prob_llm",
            default_model=DEFAULT_OPENROUTER_MODEL,
            # LLMMatcher-backed: litellm AND a transformers backend.
            accepted_kinds=SERVED_KINDS | IN_PROCESS_KINDS,
            requires_extra="llm",
        ),
        MethodSpec(
            name="dspy_judge",
            build=_build_zero_shot_llm,
            score_type="prob_llm",
            default_model=DEFAULT_OPENROUTER_MODEL,
            # DSPy-backed: litellm-only, so a local dir/adapter is rejected at
            # construction (B10). `hf` is admitted -- see LITELLM_ROUTABLE_KINDS.
            accepted_kinds=LITELLM_ROUTABLE_KINDS,
            requires_extra="llm",
        ),
        MethodSpec(
            name="select_judge",
            build=_build_select_judge,
            score_type="prob_group_llm",
            default_model=DEFAULT_OPENROUTER_MODEL,
            # DSPy-backed: litellm-only, so a local dir/adapter is rejected at
            # construction (B10). `hf` is admitted -- see LITELLM_ROUTABLE_KINDS.
            accepted_kinds=LITELLM_ROUTABLE_KINDS,
            requires_extra="llm",
        ),
        MethodSpec(
            name="cascade",
            # Mixed emitter: early-exits are "sim_cos", escalations "prob_llm";
            # the fallback tag names the LLM family it escalates into.
            build=_build_cascade,
            score_type="prob_llm",
            default_model=DEFAULT_OPENROUTER_MODEL,
            # LLMMatcher-backed: litellm AND a transformers backend.
            accepted_kinds=SERVED_KINDS | IN_PROCESS_KINDS,
            requires_extra="llm",
        ),
        MethodSpec(
            name="fellegi_sunter",
            build=_build_fellegi_sunter,
            score_type="prob_fs",
            needs_comparator=True,
        ),
        MethodSpec(
            name="random_forest",
            build=_build_random_forest,
            score_type="prob_rf",
            needs_comparator=True,
            requires_extra="trained",
        ),
    ]
    for spec in specs:
        register_method(spec)


_register_builtins()
