"""``VectorLLMCascade``: vector blocking + a cheap student + an LLM at the margin.

One architecture, one file, deliberately self-contained -- see
:mod:`langres.architectures` for why this file rebuilds a vector blocker that
other code also knows how to build.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel

from langres._upgrade import warn_offline_flag_ignored
from langres.core.clusterer import Clusterer
from langres.core.comparators import StringComparator
from langres.core.matchers.embedding_score import EmbeddingScoreMatcher
from langres.core.model_ref import (
    DEFAULT_EMBEDDING_MODEL,
    ModelRef,
    backend_for,
    normalize_model_ref,
    to_config,
)
from langres.core.registry import register_model
from langres.core.resolver import ERModel
from langres.core.score_type import resolve_threshold

__all__ = ["VectorLLMCascade"]

#: Neighbors per record the vector blocker retrieves. The recall/cost dial: it
#: makes blocking O(N*k) instead of O(N^2), and any true pair outside a record's
#: top-k is unrecoverable downstream -- no matcher can judge a pair it never sees.
_K_NEIGHBORS = 10

#: The student-score band that escalates to the LLM (both edges inclusive). Below
#: it the pair is confidently different, above it confidently the same; inside it
#: the cheap embedding score is not trustworthy and the paid model earns its fee.
#: **This band is the cost lever**: widen it to spend more and (hopefully) score
#: better, narrow it to spend less.
_ESCALATION_BAND = (0.35, 0.85)


@register_model("vector_llm_cascade")
class VectorLLMCascade(ERModel):
    """Vector blocking, an embedding student everywhere, an LLM only at the margin.

    **The paid architecture.** It makes real API calls, and it does so because
    you constructed it -- there is no key-sniffing, no ``"auto"``, and no way to
    reach this class by accident::

        from langres.architectures import VectorLLMCascade

        model = VectorLLMCascade(llm="openrouter/openai/gpt-4o-mini")
        clusters = model.dedupe(records)

    Topology:

    ===============  ===========================================================
    blocker          ``VectorBlocker`` (FAISS, cosine) over ``embedder`` -- O(N*k)
    comparator       ``StringComparator`` -- attached for provenance/inspection
    matcher          ``CascadeMatcher``: ``EmbeddingScoreMatcher`` (free) with
                     escalation to ``LLMMatcher`` (paid) inside the band
    clusterer        ``Clusterer`` -- transitive closure above ``threshold``
    ===============  ===========================================================

    **Architecture vs backbone, which this class exists to demonstrate.** The
    topology above is the architecture. ``embedder=`` and ``llm=`` are
    *backbones* -- what fills the two model slots. Swapping either gives you a
    different-performing, different-priced model that is still a
    ``VectorLLMCascade``: same class, same identity. That is the invariant, and
    ``TestProof3BackboneSwapKeepsArchitectureIdentity`` in
    ``tests/architectures/test_w4_proofs.py`` proves it rather than asserting it.
    Both are :class:`~langres.core.model_ref.ModelRef`\\ s, so both are
    **weightless**: neither carries weight bytes, only a reference string.

    **It persists.** ``save()``/``load()`` round-trip like any other
    architecture (inherited from :meth:`~langres.core.resolver.ERModel.save`).
    The ``VectorBlocker``'s multi-field blocking text is a **named**, registered
    extractor (``core.blockers.vector.concat_comparable_fields``) rather than a
    closure, so it serializes as a name and reloads intact -- mirroring the
    named-callable seam :class:`~langres.core.matchers.llm_judge.LLMMatcher` uses
    for ``response_parser``. Pass ``schema=`` (not an inferred one) for anything
    you intend to ``save`` -- an inferred schema is an ephemeral class a fresh
    process cannot import back.

    **Where the money goes.** The student scores every blocked pair for free; only
    pairs in ``escalation_band`` reach the LLM. Cost therefore tracks the *band
    width* and the *blocked pair count* (``~N*k``), not the record count squared.
    Every paid call is metered by this model's one spend ledger and stops at
    ``budget_usd`` -- see :meth:`~langres.core.resolver.ERModel._scorer`.

    Requires the ``[semantic]`` extra (the embedder + FAISS) and ``[llm]`` (the
    LLM matcher). Both are imported lazily, inside ``_topology``, so merely
    importing this module -- or constructing the class -- pulls in neither, and
    reaches no ``Settings`` and no litellm. Construction is free and offline;
    only :meth:`~langres.core.resolver.ERModel.dedupe`/``compare`` can spend.

    Args:
        llm: The escalation backbone -- a litellm model id
            (``"openrouter/openai/gpt-4o-mini"``), a dict, or a
            :class:`~langres.core.model_ref.ModelRef`. This is the one that costs
            money.
        embedder: The student/blocking backbone -- a sentence-transformers model
            (``"BAAI/bge-base-en-v1.5"``). Defaults to
            :data:`~langres.core.model_ref.DEFAULT_EMBEDDING_MODEL`. Runs
            in-process; costs nothing but time.
        threshold: The match cut on the cascade's output. ``None`` (the default)
            takes the ``"prob_llm"`` family's shipped cut from
            :data:`~langres.core.score_type.DEFAULT_THRESHOLDS` -- **0.7, not
            0.5**. The registry has declared 0.7 for every LLM-family method
            since the ``MethodSpec`` unification, but nothing read it, so this
            constructor's own hard-coded ``0.5`` was what actually cut. Wiring
            the declaration up changes this architecture's out-of-the-box cut;
            pass ``threshold=0.5`` for the previous behaviour.
        escalation_band: The student-score interval that escalates to the LLM.
            Widen to spend more, narrow to spend less.
        k_neighbors: Neighbors per record the blocker retrieves.
        entity_noun: The domain noun woven into the LLM's prompt ("company",
            "product", ...). Free, and it measurably helps.
        clusterer: The grouping algorithm. ``None`` (default) builds the base
            transitive-closure :class:`~langres.core.clusterer.Clusterer` -- the
            unchanged shipped behaviour. Pass
            :class:`~langres.core.clusterers.correlation.CorrelationClusterer`
            to opt into pivot clustering, which measures better on the benchmark
            portfolio (``docs/research/20260727_closure_diagnostic.md``) and is
            the recommended choice::

                from langres.core.clusterers import CorrelationClusterer

                VectorLLMCascade(llm=..., clusterer=CorrelationClusterer())

            It matters most here, where the judgements were *paid* for: closure
            merges through a chain, so it can seat a pair the LLM was paid to
            reject inside one output cluster. That mechanism is structural --
            it follows from transitive closure, not from any scorer.

            The published *magnitude* does not transfer to this architecture:
            the 5.6x portfolio reduction (3.0x-7.4x per benchmark) was measured
            with the **$0 rapidfuzz scorer on one split seed**, and the
            diagnostic says a decider LLM "could move the numbers" and that the
            ordering surviving is "a hypothesis, not a measurement". Read the
            ratio as evidence from the $0 path, not as a measurement of a paid
            cascade. Either way it does not eliminate the problem -- neither
            clusterer prices rejected edges into its objective (see
            ``CorrelationClusterer``).

            This selects the *algorithm* only: the clusterer is rebuilt at this
            model's ``threshold``, so any threshold set on the object you pass is
            ignored and ``threshold=`` stays the one match cut. Topology is
            otherwise unchanged -- this is still a ``VectorLLMCascade``.
        schema: The entity schema; omit to infer it from the records on first
            use. Pass it explicitly for anything you intend to ``save``.
        budget_usd: Spend cap for this model's whole lifetime, in USD. ``None``
            resolves to :data:`~langres.core.spend_cap.DEFAULT_BUDGET_USD` -- it
            does **not** mean uncapped.
    """

    #: Refuses every fit kind. ``prompt`` (DSPy) and ``finetune`` (QLoRA) both
    #: repoint the matcher slot at a different model -- ``_fit_finetune``
    #: literally replaces it -- which would leave something else calling itself
    #: VectorLLMCascade. ``calibrate`` is refused too, and that one is a genuine
    #: judgement call rather than an obvious "no": a Platt map is post-hoc and
    #: leaves the topology alone, so it is *safe* here in the way it is safe on
    #: FuzzyString. It is excluded because this architecture's scores come from a
    #: CascadeMatcher -- a mix of the student's cosine and the LLM's probability,
    #: two different scales stitched at the band edges -- and fitting one
    #: monotone map across that seam produces a number that looks like a
    #: calibrated probability and is not. Calibrate the LLM matcher directly if
    #: you need one. Flip this to ``frozenset({"calibrate"})`` if that reasoning
    #: is ever shown wrong; nothing else depends on it.
    accepted_method_kinds: ClassVar[frozenset[str] | None] = frozenset()

    def __init__(
        self,
        *,
        llm: str | dict[str, str] | ModelRef,
        embedder: str | dict[str, str] | ModelRef = DEFAULT_EMBEDDING_MODEL,
        threshold: float | None = None,
        escalation_band: tuple[float, float] = _ESCALATION_BAND,
        k_neighbors: int = _K_NEIGHBORS,
        entity_noun: str = "entity",
        clusterer: Clusterer | None = None,
        schema: type[BaseModel] | None = None,
        budget_usd: float | None = None,
    ) -> None:
        # Normalize both backbones HERE, at construction, so a malformed ref
        # raises now -- with the traceback pointing at the caller's own line --
        # rather than deep inside a blocker build on the first dedupe().
        self.llm = normalize_model_ref(llm)
        if backend_for(self.llm.kind) == "litellm":  # hf/local weights run in-process, unpaid
            warn_offline_flag_ignored()
        self.embedder = normalize_model_ref(embedder)
        self.threshold = resolve_threshold(threshold, "prob_llm")
        self.escalation_band = escalation_band
        self.k_neighbors = k_neighbors
        self.entity_noun = entity_noun
        # NOT ``self.clusterer``: that name is an ERModel SLOT (a property whose
        # getter raises until the model is bound). This is the un-bound *choice*,
        # read by _topology at bind time -- same split, same name, as the four
        # retrieval recipes in architectures/retrieval.py.
        self.clusterer_override = clusterer
        self._init_state(budget_usd=budget_usd)
        if schema is not None:
            self._bind(schema)

    @property
    def backbone(self) -> str | None:
        """The **paid** backbone -- the LLM id.

        Overridden because the base implementation reads ``self.module.model``,
        and this architecture's matcher is a ``CascadeMatcher``, which has no
        ``model`` of its own: it is a composition of two matchers that do. The
        base would honestly report ``None``, which would be true and useless --
        this model plainly runs a model. Of the two backbones it carries, the LLM
        is the one that costs money and decides the hard pairs, so it is the one
        a result stamps. The embedder is reachable at ``self.embedder``.

        **The slot wins; the constructor argument is only a fallback.** The two
        agree for a constructed-and-bound model, but they come apart at both ends:

        * :meth:`~langres.core.resolver.ERModel.from_components` (which ``load``
          uses) never runs ``__init__``, so ``self.llm`` does not exist on a
          reloaded model -- reading it would raise ``AttributeError``. Identity
          lives in the slots; that is the invariant ``from_components``
          documents.
        * An *unbound* model has no slots yet (topology is built lazily, on first
          use) but the caller did name an ``llm=``. Reporting ``None`` there
          would be hiding an answer we have.

        Hence: read the slot when there is one, else fall back to the argument,
        else ``None``. ``getattr(self, "llm", None)`` rather than ``self.llm``
        precisely because the reloaded model has no such attribute.
        """
        escalation = getattr(self._module, "escalation", None)
        model = getattr(escalation, "model", None)
        if isinstance(model, str):
            return model
        llm: ModelRef | None = getattr(self, "llm", None)
        return None if llm is None else llm.base

    def _topology(self, schema: type[BaseModel]) -> dict[str, Any]:
        """Build the four slots for ``schema``. Called once, on binding.

        Every heavy import is inside this function on purpose: ``[semantic]``
        (faiss/sentence-transformers/torch) and ``[llm]`` (litellm) must stay out
        of ``sys.modules`` for anyone who merely imports or constructs this class
        -- ``tests/test_import_budget.py`` is the gate, and proof #2b pins that
        construction alone reaches neither ``Settings`` nor litellm.
        """
        from langres.core.blockers.vector import VectorBlocker
        from langres.core.embeddings import SentenceTransformerEmbedder
        from langres.core.indexes.vector_index import FAISSIndex
        from langres.core.matchers.cascade_judge import CascadeMatcher
        from langres.core.matchers.llm_judge import LLMMatcher

        comparator: StringComparator[Any] = StringComparator.from_schema(schema)

        index = FAISSIndex(
            embedder=SentenceTransformerEmbedder(self.embedder.base), metric="cosine"
        )
        # The blocking text is every comparable string field concatenated. Passed
        # by REGISTERED NAME, not a closure, so the blocker (and therefore this
        # whole model) round-trips through ``save``/``load`` -- see
        # ``core.blockers.vector.concat_comparable_fields``.
        blocker = VectorBlocker(
            vector_index=index,
            schema=schema,
            text_field_extractor="concat_comparable_fields",
            k_neighbors=self.k_neighbors,
        )
        student: EmbeddingScoreMatcher[Any] = EmbeddingScoreMatcher(threshold=self.threshold)
        escalation: LLMMatcher[Any] = LLMMatcher(
            model=to_config(self.llm), entity_noun=self.entity_noun
        )
        return {
            "blocker": blocker,
            "comparator": comparator,
            "matcher": CascadeMatcher(
                student=student, escalation=escalation, band=self.escalation_band
            ),
            "clusterer": self._build_clusterer(),
        }

    def _build_clusterer(self) -> Clusterer:
        """The clusterer slot: the caller's algorithm, at THIS model's threshold.

        Rebuilt through ``config``/``from_config`` rather than used as passed, so
        ``threshold=`` stays the single match cut no matter what threshold the
        caller happened to set on the object. That is the same clone seam
        ``ERModel`` already puts every clusterer through on every resolve (its
        ``_closure_clusterer``), so a clusterer that survives a run survives this,
        and ``from_config`` re-runs ``__init__`` -- keeping the range validation a
        plain attribute assignment would have skipped.
        """
        if self.clusterer_override is None:
            return Clusterer(threshold=self.threshold)
        return type(self.clusterer_override).from_config(
            {**self.clusterer_override.config, "threshold": self.threshold}
        )
