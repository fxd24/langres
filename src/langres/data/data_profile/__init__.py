"""Composable data-profile report: the ``ProfileSection`` bag + its container.

The public surface of the data-layer profiler (plan §2). The report is a *bag of
sections* -- one self-contained :class:`ProfileSection` per metric family (label
structure, mining readiness, corpus fields, separability, embeddings, the KPI
hero), composed into a
:class:`DataProfileReport` that renders exactly the sections it is given. Build one
explicitly from the profiler functions, or via the convenience constructors
:func:`from_benchmark` / :func:`from_records` (and the ``[semantic]``-gated
:func:`from_embedder` on-ramp).

A leaf, import-light package: numpy + stdlib + ``core.metrics`` + the shared
render scaffold (:mod:`langres.report._report_html`). It *consumes* precomputed
embeddings (an :class:`EmbeddingSource`); it never generates them, so it carries
no ``[semantic]`` dependency (``from_embedder`` imports sentence-transformers
lazily inside its body). ``tests/test_import_budget.py`` locks the budget: a bare
``import langres`` -- and importing this package -- pulls no torch / faiss /
sentence-transformers / litellm.
"""

from langres.data.data_profile.base import DataProfileReport, ProfileSection
from langres.data.data_profile.builders import (
    from_benchmark,
    from_embedder,
    from_records,
)
from langres.data.data_profile.corpus_field import (
    CorpusFieldSection,
    FieldStat,
    profile_corpus_fields,
)
from langres.data.data_profile.embedding_section import (
    EmbeddingComparisonSection,
    EmbeddingSection,
    profile_embedding,
    profile_embedding_comparison,
)
from langres.data.data_profile.embedding_source import (
    ArraySource,
    EmbeddingSource,
    NpySource,
    cosine_signal,
)
from langres.data.data_profile.failure_mode import (
    FailureModeSection,
    FailureReason,
    FailureSlice,
    profile_failure_mode,
)
from langres.data.data_profile.failure_pairs import (
    FailurePair,
    FailurePairs,
    MatcherAnswer,
    failure_pairs,
)
from langres.data.data_profile.hero import HeroSection, build_hero
from langres.data.data_profile.label_structure import (
    LabelStructureSection,
    profile_label_structure,
)
from langres.data.data_profile.mining_readiness import (
    MiningReadinessSection,
    profile_mining_readiness,
)
from langres.data.data_profile.separability import (
    SeparabilitySection,
    SimilaritySignal,
    profile_separability,
    string_signal,
)
from langres.data.data_profile.vocabulary import (
    TokenOverlap,
    VocabularyOverlapSection,
    profile_vocabulary_overlap,
    tokenize,
)

__all__ = [
    # Seam
    "ProfileSection",
    "DataProfileReport",
    # Sections
    "HeroSection",
    "LabelStructureSection",
    "MiningReadinessSection",
    "FailureModeSection",
    "FailureSlice",
    "FailureReason",
    "CorpusFieldSection",
    "FieldStat",
    "SeparabilitySection",
    "VocabularyOverlapSection",
    "TokenOverlap",
    "EmbeddingSection",
    "EmbeddingComparisonSection",
    # The wrong pairs themselves
    "failure_pairs",
    "FailurePairs",
    "FailurePair",
    "MatcherAnswer",
    # Profiler functions
    "build_hero",
    "profile_label_structure",
    "profile_mining_readiness",
    "profile_failure_mode",
    "profile_corpus_fields",
    "profile_separability",
    "profile_vocabulary_overlap",
    "tokenize",
    "profile_embedding",
    "profile_embedding_comparison",
    # Signals + embedding sources
    "SimilaritySignal",
    "string_signal",
    "cosine_signal",
    "EmbeddingSource",
    "ArraySource",
    "NpySource",
    # Convenience constructors
    "from_benchmark",
    "from_records",
    "from_embedder",
]
