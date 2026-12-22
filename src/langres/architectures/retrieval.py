"""Four named retrieval recipes over the shared resource Op algebra."""

from __future__ import annotations

import warnings
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias, cast

from pydantic import BaseModel

from langres._upgrade import warn_offline_flag_ignored
from langres.core.clusterer import Clusterer
from langres.core.model_ref import ModelRef
from langres.core.models import predicted_match
from langres.core.op import Op, Stage, ThresholdSelect, TopKSelect
from langres.core.op_adapters import ClustererStage
from langres.core.pairs import Pairs
from langres.core.registry import register_model
from langres.core.resolver import ERModel
from langres.core.results import DedupeResult, LinkVerdict
from langres.core.score_type import ScoreType, resolve_threshold
from langres.core.spend import SpendMonitor
from langres.resources import (
    CrossEncoderReranker,
    Embedder,
    Generate,
    LLM,
    Parse,
    Rerank,
    Reranker,
    Retrieve as RetrieveOp,
    SentenceTransformer,
    llm_from_model_ref,
)

if TYPE_CHECKING:
    from langres.tracking.judgement_log import JudgementLog

ResourceRef: TypeAlias = str | dict[str, str] | ModelRef
EmbedderLike: TypeAlias = Embedder | ResourceRef
RerankerLike: TypeAlias = Reranker | ResourceRef
LLMLike: TypeAlias = LLM | ResourceRef


def _embedder(value: EmbedderLike) -> Embedder:
    return value if isinstance(value, Embedder) else SentenceTransformer(value)


def _reranker(value: RerankerLike) -> Reranker:
    return value if isinstance(value, Reranker) else CrossEncoderReranker(value)


def _llm(value: LLMLike) -> LLM:
    """Normalize the LLM slot; called directly from each paid recipe's ``__init__``."""
    llm = value if isinstance(value, LLM) else llm_from_model_ref(value)
    if llm.requires_cost_accounting:
        warn_offline_flag_ignored(stacklevel=4)
    return llm


def _cluster_stage(clusterer: Clusterer | None) -> ClustererStage[Any]:
    if clusterer is None:
        return ClustererStage(Clusterer(threshold=0.0))
    threshold_free = copy(clusterer)
    threshold_free.threshold = 0.0
    return ClustererStage(threshold_free)


def _resolve_threshold(threshold: float | None, score_type: ScoreType) -> float:
    """Take the family default for ``None``, then range-check whatever we ended up with."""
    resolved = resolve_threshold(threshold, score_type)
    if not 0.0 <= resolved <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")
    return resolved


def _warn_threshold_is_inert(threshold: float | None, recipe: str) -> None:
    """Warn when a caller sets a ``threshold`` this recipe's topology cannot honour.

    Verified by running, not by reading: ``RetrieveLLM`` and ``RetrieveRerankLLM``
    return byte-identical clusters at ``threshold`` 0.0, 0.5 and 0.99. The chain
    is ``... -> Generate -> Parse -> ThresholdSelect``; ``Parse()``'s default
    ``parse_binary_response`` emits a ``decision`` and leaves ``score=None``, and
    :func:`~langres.core.models.predicted_match` gives ``decision`` precedence
    over the score *by design*. So the ``ThresholdSelect`` still does real work
    (it drops ``decision=False`` rows and abstentions) but its **number** cannot
    change any outcome.

    Warning rather than raising: the parameter is on four public constructors and
    is swept by the experiment matrix, so a hard error would break callers to fix
    a no-op. Warning rather than staying silent: a knob that quietly ignores you
    is worse than no knob -- users tune it, see nothing move, and blame the model.
    Only an *explicit* value warns; ``None`` means the caller expressed no
    preference and there is nothing to contradict.
    """
    if threshold is not None:
        warnings.warn(
            f"{recipe}(threshold={threshold!r}) has no effect. This recipe parses the "
            "LLM's answer into a decision (Parse -> decision=True/False, score=None), "
            "and predicted_match gives a decision precedence over any score, so the "
            "match cut is the LLM's verdict rather than a number. To spend less, "
            "lower llm_k (fewer pairs reach the LLM); to cut on a score, use "
            "Retrieve or RetrieveRerank, whose thresholds do apply.",
            UserWarning,
            stacklevel=3,
        )


class _LoggingParse(Parse[Any]):
    """Per-call Parse wrapper that records paid LLM decisions."""

    def __init__(
        self,
        parse: Parse[Any],
        *,
        log: JudgementLog,
        threshold: float | None,
        model: str | None,
        stage_id: str,
    ) -> None:
        super().__init__(parse.parser, on_parse_error=parse.on_parse_error)
        self._log = log
        self._threshold = threshold
        self._model = model
        self._stage_id = stage_id

    def forward(self, pairs: Pairs[Any]) -> Pairs[Any]:
        parsed = super().forward(pairs)
        for row in parsed.rows:
            judgement = row.to_judgement()
            verdict = (
                predicted_match(judgement, self._threshold) if self._threshold is not None else None
            )
            self._log.append(
                judgement,
                verdict=verdict,
                model=self._model,
                stage_id=self._stage_id,
            )
        return parsed


class _ResearchRecipe(ERModel):
    """Shared inspection sugar; each concrete class still spells out its topology."""

    accepted_method_kinds: ClassVar[frozenset[str] | None] = frozenset()

    def _initialize_recipe(
        self,
        resources: dict[str, Embedder | Reranker | LLM],
        *,
        schema: type[BaseModel] | None,
        budget_usd: float | None,
        monitor: SpendMonitor | None,
    ) -> None:
        if monitor is not None and budget_usd is not None:
            raise ValueError(
                "pass budget_usd= or monitor=, not both: the supplied SpendMonitor already "
                "carries the shared experiment budget"
            )
        self._declared_resources = {
            slot: resource.model_ref for slot, resource in resources.items()
        }
        self._resource_values = resources
        self._init_state(budget_usd=budget_usd)
        if monitor is not None:
            self._spend_monitor = monitor
        if schema is not None:
            self._bind(schema)

    def _adopt_topology(
        self,
        ops: list[Stage],
    ) -> None:
        replay_boundary = max(
            index for index, stage in enumerate(ops) if isinstance(stage, ThresholdSelect)
        )
        try:
            built = type(self).from_topology(
                ops=ops,
                replay_boundary=replay_boundary,
                monitor=self._spend_monitor,
            )
        except ValueError as exc:
            if not str(exc).startswith(
                "replay_boundary requires every prefix stage to have a "
                "registered, stable output identity"
            ):
                raise
            # Dependency-injected test/custom resources may be runnable without
            # being safely serializable. Keep them benchmarkable, but do not
            # claim byte-replay identity until their exact type is registered.
            built = type(self).from_topology(ops=ops, monitor=self._spend_monitor)
        self.__dict__ = built.__dict__

    def _recipe_ops(self, schema: type[BaseModel]) -> list[Stage]:
        raise NotImplementedError

    def _explicit_body(self, *, log: JudgementLog | None = None) -> list[Op[Any]]:
        """Add per-call logging around LLM Parse decisions without mutating topology."""
        body = super()._explicit_body(log=log)
        if log is None:
            return body
        wrapped: list[Op[Any]] = []
        for body_index, op in enumerate(body):
            if not isinstance(op, Parse):
                wrapped.append(op)
                continue
            model = None
            for upstream in reversed(body[:body_index]):
                model = self._stage_resource_ref(upstream)
                if model is not None:
                    break
            threshold = self._direct_log_threshold(body, body_index)
            wrapped.append(
                _LoggingParse(
                    op,
                    log=log,
                    threshold=threshold,
                    model=model,
                    stage_id=self._execution_step(op, body_index + 1).stage_id,
                )
            )
        return wrapped

    def _bind(self, schema: type[BaseModel]) -> None:
        """Build this recipe's explicit topology once schema is known."""
        if not self.is_bound:
            self._adopt_topology(self._recipe_ops(schema))

    def dedupe(
        self,
        records: list[dict[str, Any]],
        *,
        log: JudgementLog | str | Path | None = None,
    ) -> DedupeResult:
        """Infer a schema before the base front door chooses its topology path."""
        prepared = records
        if len(records) >= 2 and self._ops is None:
            prepared = self._prepare(records)
        return super().dedupe(prepared, log=log)

    def compare(
        self,
        left: dict[str, Any],
        right: dict[str, Any],
        *,
        log: JudgementLog | str | Path | None = None,
    ) -> LinkVerdict:
        """Infer a schema before the base front door chooses its topology path."""
        prepared = [left, right]
        if self._ops is None:
            prepared = self._prepare(prepared)
        return super().compare(prepared[0], prepared[1], log=log)

    @property
    def resources(self) -> dict[str, ModelRef]:
        """Every model-bearing slot in this recipe, derived from the live Ops."""
        if self._ops is None:
            return dict(self._declared_resources)
        slots: dict[str, ModelRef] = {}
        for stage in self._require_ops():
            if isinstance(stage, RetrieveOp):
                slots["embedder"] = stage.resource.model_ref
            elif isinstance(stage, Rerank):
                slots["reranker"] = stage.resource.model_ref
            elif isinstance(stage, Generate):
                slots["llm"] = stage.resource.model_ref
        return slots

    @property
    def resource_runtime(self) -> dict[str, dict[str, Any]]:
        """Weightless runtime configuration for each declared resource slot."""
        if self._ops is None:
            resources = self._resource_values
        else:
            resources = {}
            for stage in self._require_ops():
                if isinstance(stage, RetrieveOp):
                    resources["embedder"] = stage.resource
                elif isinstance(stage, Rerank):
                    resources["reranker"] = stage.resource
                elif isinstance(stage, Generate):
                    resources["llm"] = stage.resource
        return {
            slot: resource.runtime_config.model_dump(mode="json")
            for slot, resource in resources.items()
        }

    @property
    def backbone(self) -> str | None:
        """Compatibility sugar only when the recipe has exactly one model slot."""
        resources = self.resources
        if len(resources) != 1:
            return None
        return next(iter(resources.values())).base


@register_model("retrieve")
class Retrieve(_ResearchRecipe):
    """Embed, retrieve nearest neighbours, threshold, and cluster.

    ``threshold=None`` (the default) cuts at the ``"sim_cos"`` family's shipped
    value from :data:`~langres.core.score_type.DEFAULT_THRESHOLDS`, because the
    scores being cut here *are* embedding cosine similarities and that is the
    scale the constant was measured on.

    **Known inconsistency, disclosed rather than silently relied on:** the
    :class:`~langres.resources.op_adapters.Retrieve` op stamps those rows
    ``score_type="heuristic"`` (``resources/retrieve.py:174``), not
    ``"sim_cos"`` -- the tag is hard-coded and not parameterizable. So the family
    used to resolve this default is chosen from what the score **is**, not from
    the tag the op happens to emit. That mismatch is the same coarse-tag problem
    called out on :class:`RetrieveRerank` below (which stamps a *cross-encoder*
    score ``"heuristic"`` too), and fixing it means changing a resource's emitted
    contract -- a separate change with its own blast radius, not a threshold one.

    **That default is a floor, not a tuning, and you are choosing the scale it
    sits on.** ``embedder=`` is required here, and a cosine cut belongs to the
    encoder, not to the family tag -- two models both emitting "cosine
    similarity" disagree about what ``0.9`` means. The shipped value was picked
    to be *safe* on every checkpoint measured rather than optimal on any one of
    them (see ``docs/research/20260728_threshold_constant.md`` §7), so it stops
    the out-of-the-box path being badly wrong and no more. If you have labels,
    derive the cut instead:
    :func:`langres.training.calibration.derive_threshold`.
    """

    def __init__(
        self,
        *,
        embedder: EmbedderLike,
        schema: type[BaseModel] | None = None,
        retrieve_k: int = 20,
        threshold: float | None = None,
        text_field: str | None = None,
        source_field: str | None = None,
        clusterer: Clusterer | None = None,
        budget_usd: float | None = None,
        monitor: SpendMonitor | None = None,
    ) -> None:
        self.retrieve_k = retrieve_k
        self.threshold = _resolve_threshold(threshold, "sim_cos")
        self.text_field = text_field
        self.source_field = source_field
        self.clusterer_override = clusterer
        self._initialize_recipe(
            {"embedder": _embedder(embedder)},
            schema=schema,
            budget_usd=budget_usd,
            monitor=monitor,
        )

    def _recipe_ops(self, schema: type[BaseModel]) -> list[Stage]:
        embedder = cast(Embedder, self._resource_values["embedder"])
        return [
            RetrieveOp(
                embedder,
                schema=schema,
                k=self.retrieve_k,
                text_field=self.text_field,
                source_field=self.source_field,
            ),
            ThresholdSelect(self.threshold),
            _cluster_stage(self.clusterer_override),
        ]


@register_model("retrieve_rerank")
class RetrieveRerank(_ResearchRecipe):
    """Retrieve, rescore with one reusable Reranker, threshold, and cluster.

    ``threshold=None`` (the default) cuts at the ``"heuristic"`` family's shipped
    value, because that is what :class:`~langres.resources.op_adapters.Rerank`
    tags its output with by default.

    **Know what that inherits.** ``"heuristic"`` is a coarse tag: it covers both
    normalized string similarity *and* whatever scale your reranker emits, and
    those are not the same numbers. A cross-encoder's score distribution is
    model-specific and nothing here has measured one. If your reranker's scale
    differs, either pass an explicit ``threshold=`` or retag the operation
    (``Rerank(reranker, out_space=...)``) and build the chain yourself.
    """

    def __init__(
        self,
        *,
        embedder: EmbedderLike,
        reranker: RerankerLike,
        schema: type[BaseModel] | None = None,
        retrieve_k: int = 20,
        threshold: float | None = None,
        text_field: str | None = None,
        source_field: str | None = None,
        clusterer: Clusterer | None = None,
        budget_usd: float | None = None,
        monitor: SpendMonitor | None = None,
    ) -> None:
        self.retrieve_k = retrieve_k
        self.threshold = _resolve_threshold(threshold, "heuristic")
        self.text_field = text_field
        self.source_field = source_field
        self.clusterer_override = clusterer
        self._initialize_recipe(
            {
                "embedder": _embedder(embedder),
                "reranker": _reranker(reranker),
            },
            schema=schema,
            budget_usd=budget_usd,
            monitor=monitor,
        )

    def _recipe_ops(self, schema: type[BaseModel]) -> list[Stage]:
        embedder = cast(Embedder, self._resource_values["embedder"])
        reranker = cast(Reranker, self._resource_values["reranker"])
        return [
            RetrieveOp(
                embedder,
                schema=schema,
                k=self.retrieve_k,
                text_field=self.text_field,
                source_field=self.source_field,
            ),
            Rerank(reranker),
            ThresholdSelect(self.threshold),
            _cluster_stage(self.clusterer_override),
        ]


@register_model("retrieve_llm")
class RetrieveLLM(_ResearchRecipe):
    """Retrieve candidates, ask one LLM, parse decisions, and cluster.

    **``threshold=`` cannot change this recipe's output** and warns if you set
    it: ``Parse()`` turns the answer into a ``decision``, and
    :func:`~langres.core.models.predicted_match` gives a decision precedence over
    any score. Verified by running -- clusters are identical at 0.0, 0.5 and
    0.99. ``llm_k`` is the knob that actually moves cost and recall here.
    """

    def __init__(
        self,
        *,
        embedder: EmbedderLike,
        llm: LLMLike,
        schema: type[BaseModel] | None = None,
        retrieve_k: int = 20,
        llm_k: int = 5,
        threshold: float | None = None,
        text_field: str | None = None,
        source_field: str | None = None,
        clusterer: Clusterer | None = None,
        budget_usd: float | None = None,
        monitor: SpendMonitor | None = None,
    ) -> None:
        if llm_k <= 0:
            raise ValueError("llm_k must be positive")
        _warn_threshold_is_inert(threshold, type(self).__name__)
        self.retrieve_k = retrieve_k
        self.llm_k = llm_k
        self.threshold = _resolve_threshold(threshold, "prob_llm")
        self.text_field = text_field
        self.source_field = source_field
        self.clusterer_override = clusterer
        self._initialize_recipe(
            {
                "embedder": _embedder(embedder),
                "llm": _llm(llm),
            },
            schema=schema,
            budget_usd=budget_usd,
            monitor=monitor,
        )

    def _recipe_ops(self, schema: type[BaseModel]) -> list[Stage]:
        embedder = cast(Embedder, self._resource_values["embedder"])
        llm = cast(LLM, self._resource_values["llm"])
        return [
            RetrieveOp(
                embedder,
                schema=schema,
                k=self.retrieve_k,
                text_field=self.text_field,
                source_field=self.source_field,
            ),
            TopKSelect(self.llm_k),
            Generate(llm),
            Parse(),
            ThresholdSelect(self.threshold),
            _cluster_stage(self.clusterer_override),
        ]


@register_model("retrieve_rerank_llm")
class RetrieveRerankLLM(_ResearchRecipe):
    """Retrieve, rerank, prune, ask one LLM, parse decisions, and cluster.

    **``threshold=`` cannot change this recipe's output** and warns if you set
    it -- same reason as :class:`RetrieveLLM`: ``Parse()`` emits a ``decision``,
    which outranks any score. Note the reranker's score is *overwritten* by
    ``Parse``, so it orders the ``TopKSelect(llm_k)`` and then stops mattering.
    """

    def __init__(
        self,
        *,
        embedder: EmbedderLike,
        reranker: RerankerLike,
        llm: LLMLike,
        schema: type[BaseModel] | None = None,
        retrieve_k: int = 20,
        llm_k: int = 5,
        threshold: float | None = None,
        text_field: str | None = None,
        source_field: str | None = None,
        clusterer: Clusterer | None = None,
        budget_usd: float | None = None,
        monitor: SpendMonitor | None = None,
    ) -> None:
        if llm_k <= 0:
            raise ValueError("llm_k must be positive")
        _warn_threshold_is_inert(threshold, type(self).__name__)
        self.retrieve_k = retrieve_k
        self.llm_k = llm_k
        self.threshold = _resolve_threshold(threshold, "prob_llm")
        self.text_field = text_field
        self.source_field = source_field
        self.clusterer_override = clusterer
        self._initialize_recipe(
            {
                "embedder": _embedder(embedder),
                "reranker": _reranker(reranker),
                "llm": _llm(llm),
            },
            schema=schema,
            budget_usd=budget_usd,
            monitor=monitor,
        )

    def _recipe_ops(self, schema: type[BaseModel]) -> list[Stage]:
        embedder = cast(Embedder, self._resource_values["embedder"])
        reranker = cast(Reranker, self._resource_values["reranker"])
        llm = cast(LLM, self._resource_values["llm"])
        return [
            RetrieveOp(
                embedder,
                schema=schema,
                k=self.retrieve_k,
                text_field=self.text_field,
                source_field=self.source_field,
            ),
            Rerank(reranker),
            TopKSelect(self.llm_k),
            Generate(llm),
            Parse(),
            ThresholdSelect(self.threshold),
            _cluster_stage(self.clusterer_override),
        ]


__all__ = ["Retrieve", "RetrieveLLM", "RetrieveRerank", "RetrieveRerankLLM"]
