"""Help for code written against langres 0.3: removed names and a dead spend guard.

A stdlib-only leaf, like :mod:`langres._version`: ``langres``, ``langres.core``
and ``langres.architectures`` all read it, so it must import none of them.
The user-facing version of these tables is "Upgrading from 0.3" in CHANGELOG.md.
"""

import os
import warnings

_NOTES = "https://github.com/fxd24/langres/blob/main/CHANGELOG.md#upgrading-from-03"

#: ``package -> {0.3 name: where it lives now}``. Every target is a dotted path
#: that imports today; ``tests/test_upgrade.py`` resolves each one.
MOVED: dict[str, dict[str, str]] = {
    "langres": {
        "JudgeAbstainedError": "langres.MatcherAbstainedError",
    },
    "langres.core": {
        "AllPairsBlocker": "langres.core.blockers.AllPairsBlocker",
        "AnchorStore": "langres.curation.anchor_store.AnchorStore",
        "CandidateStats": "langres.metrics.debugging.CandidateStats",
        "Canonicalizer": "langres.curation.canonicalizer.Canonicalizer",
        "CascadeJudge": "langres.core.matchers.CascadeMatcher",
        "ClusterDelta": "langres.curation.anchor_store.ClusterDelta",
        "ClusterStats": "langres.metrics.debugging.ClusterStats",
        "CompositeBlocker": "langres.core.blockers.CompositeBlocker",
        "CorrelationClusterer": "langres.core.clusterers.CorrelationClusterer",
        "EmbeddingProvider": "langres.core.embeddings.EmbeddingProvider",
        "EmbeddingScoreJudge": "langres.core.matchers.EmbeddingScoreMatcher",
        "ErrorExample": "langres.metrics.debugging.ErrorExample",
        "FAISSIndex": "langres.core.indexes.FAISSIndex",
        "FakeEmbedder": "langres.core.embeddings.FakeEmbedder",
        "FakeHybridVectorIndex": "langres.core.indexes.FakeHybridVectorIndex",
        "FakeSparseEmbedder": "langres.core.embeddings.FakeSparseEmbedder",
        "FakeVectorIndex": "langres.core.indexes.FakeVectorIndex",
        "FastEmbedSparseEmbedder": "langres.core.embeddings.FastEmbedSparseEmbedder",
        "FellegiSunterJudge": "langres.core.matchers.fellegi_sunter.FellegiSunterMatcher",
        "GLinkerAdapter": "langres.core.adapters.glinker.GLinkerAdapter",
        "GroupwiseModule": "langres.core.GroupwiseMatcher",
        "JudgeAbstainedError": "langres.core.MatcherAbstainedError",
        "KeyBlocker": "langres.core.blockers.KeyBlocker",
        "LLMJudge": "langres.core.matchers.LLMMatcher",
        "LoggingModule": "langres.core.LoggingMatcher",
        "Module": "langres.core.Matcher",
        "PipelineDebugger": "langres.metrics.debugging.PipelineDebugger",
        "QdrantHybridIndex": "langres.core.indexes.QdrantHybridIndex",
        "RandomForestJudge": "langres.core.matchers.random_forest_judge.RandomForestMatcher",
        "ScoreStats": "langres.metrics.debugging.ScoreStats",
        "SelectJudge": "langres.core.matchers.select_judge.SelectMatcher",
        "SentenceTransformerEmbedder": "langres.core.embeddings.SentenceTransformerEmbedder",
        "SparseEmbeddingProvider": "langres.core.embeddings.SparseEmbeddingProvider",
        "StringComparator": "langres.core.comparators.StringComparator",
        "VectorBlocker": "langres.core.blockers.VectorBlocker",
        "VectorIndex": "langres.core.indexes.VectorIndex",
        "WeightedAverageJudge": "langres.core.matchers.WeightedAverageMatcher",
        "optimizers": "langres.autoresearch.blocker_optimizer",
    },
}

#: 0.3 root names with no one-to-one successor, and what to do instead.
REPLACED: dict[str, str] = {
    "dedupe": (
        "Name a model and call its method: `from langres.architectures import FuzzyString`, "
        "then `FuzzyString().dedupe(records)` ($0, offline). For an LLM, use "
        "`VectorLLMCascade(llm=...)` (paid)."
    ),
    "link": (
        "Name a model and call its method: `from langres.architectures import FuzzyString`, "
        "then `FuzzyString().compare(left, right)` ($0, offline). For an LLM, use "
        "`VectorLLMCascade(llm=...)` (paid)."
    ),
    "NoJudgeAvailableError": (
        "It has no replacement: langres no longer picks a model from your API keys, so "
        "nothing raises it. Delete the `except` clause."
    ),
}


def missing_attribute(module: str, name: str) -> AttributeError | ImportError:
    """The error a package's ``__getattr__`` raises for a name it does not have.

    A name 0.3 exported gets an ``ImportError`` naming its replacement. It cannot
    be an ``AttributeError``: ``from langres import link`` discards that error's
    text. It cannot be both, because the two built-in classes do not combine. The
    cost is that ``hasattr(langres, "link")`` raises instead of returning False,
    as it already does for a name whose extra is not installed.
    """
    if module == "langres" and name in REPLACED:
        hint = REPLACED[name]
    elif name in MOVED.get(module, {}):
        owner, _, new_name = MOVED[module][name].rpartition(".")
        hint = f"Use `from {owner} import {new_name}`."
    else:
        return AttributeError(f"module {module!r} has no attribute {name!r}")
    return ImportError(
        f"{module}.{name} was removed in langres 0.4. {hint} See {_NOTES}", name=module
    )


#: The spellings 0.3 read as true (pydantic's bool parsing, any case).
_TRUE = frozenset({"1", "true", "t", "yes", "y", "on"})
_offline_warned = False


def warn_offline_flag_ignored(*, stacklevel: int = 3) -> None:
    """Warn once per process if ``LANGRES_OFFLINE`` is on; call when building a paid model.

    Reads the process environment only. 0.3 also read a ``.env`` file, but
    constructing an architecture must not open one. The default ``stacklevel``
    points at the caller of the ``__init__`` that calls this.
    """
    global _offline_warned
    # 0.3 matched the variable's name case-insensitively too.
    value = next((v for k, v in os.environ.items() if k.upper() == "LANGRES_OFFLINE"), "")
    if _offline_warned or value.lower() not in _TRUE:
        return
    _offline_warned = True
    warnings.warn(
        "LANGRES_OFFLINE is set, but langres 0.4 ignores it: it no longer blocks spending. "
        "This model makes paid API calls when you run it, under its budget_usd cap. To stay at $0, "
        f"use langres.architectures.FuzzyString. See {_NOTES}",
        UserWarning,
        stacklevel=stacklevel,
    )
