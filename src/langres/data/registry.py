"""Import-light benchmark registry (a static manifest) + method listing (Wave B).

A discoverability + serialization seam over the dataset loaders: a static
``name -> BenchmarkEntry`` manifest of lightweight *metadata* (task, domain,
loadable, and where the loader lives) with **no loader import at module scope**.
This keeps discovery core-only. Individual linkage loaders also defer their
legacy vector-blocker factory until it is called, so loading/splitting benchmark
records does not import a vector backend.

Therefore:

- :func:`list_benchmarks` returns metadata **without importing any loader** (no
  faiss / sentence-transformers pulled into ``sys.modules``).
- :func:`get_benchmark` imports **only the selected** module lazily and returns a
  ready benchmark instance, raising an actionable ``pip install langres[semantic]``
  error if the extra is missing (mirrors ``langres.core.registry``) and a
  ``difflib`` "did you mean" on an unknown name. A ``loadable=False`` entry (an
  external-only dataset that must be fetched manually) raises a clear
  external-only error instead.
- :func:`list_methods` surfaces ``ALL_METHODS`` by reading the import-light
  ``langres._method_names`` leaf (no heavy deps), **not** ``langres.methods``
  (which pulls the heavy stack at module scope) — so listing method names is
  safe in a core-only / partial-extras install.

This module lives in ``langres.data``, is kept **off** ``langres/__init__``'s
eager import path, and is **not** wired into ``langres.core.benchmark`` — that
would close the ``core -> data -> core`` import cycle the harness was built to
avoid. It imports nothing heavier than the stdlib at module scope.
"""

from __future__ import annotations

import difflib
import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from langres.data.benchmark import Benchmark

#: The evaluation task shape: cross-source ``linkage`` (two record sets, matches
#: are all cross-source) or single-source ``dedup`` (one record set partitioned
#: into entities — what ``dedupe()`` does).
#:
#: **This is descriptive metadata, not scoring dispatch.** Nothing in
#: :mod:`langres.benchmarks.runner` reads it, and there is no bipartite metric
#: path to select: both task values get the same pair and cluster tracks.
#: Its consumers are discovery (:func:`list_benchmarks`) and the research
#: profiler, which scopes its ``large-component`` caveat to ``linkage`` because a
#: big cluster means something different in a dedup corpus. Set it truthfully so
#: those readers are not misled — not because a metric switch depends on it.
BenchmarkTask = Literal["linkage", "dedup"]

#: Optional-dependency package -> the extra that ships it, for actionable errors.
_EXTRA_FOR_MODULE: dict[str, str] = {
    "faiss": "semantic",
    "qdrant_client": "semantic",
    "sentence_transformers": "semantic",
    "torch": "semantic",
    "litellm": "llm",
    "dspy": "llm",
    "sklearn": "trained",
    "scikit_learn": "trained",
}


class UnknownBenchmark(KeyError):
    """Raised when a benchmark ``name`` is not in the manifest.

    Carries the available names and a ``difflib`` did-you-mean suggestion so a
    typo produces an actionable error (mirrors ``core.registry.UnknownComponentType``).
    """


class ExternalBenchmarkError(RuntimeError):
    """Raised when :func:`get_benchmark` is asked for a ``loadable=False`` entry.

    An external-only dataset (e.g. a license-restricted corpus that must never be
    vendored) has no importable loader; the message points at where to fetch it.
    """


@dataclass(frozen=True)
class BenchmarkEntry:
    """Lightweight, import-free metadata describing one registered benchmark.

    Attributes:
        name: Stable registry key (e.g. ``"amazon_google"``).
        task: The evaluation task shape (``"linkage"`` / ``"dedup"``).
        domain: Free-text entity domain (e.g. ``"product"``, ``"person"``).
        loadable: Whether the dataset ships in-repo and can be auto-loaded. A
            ``False`` entry is external-only (fetch manually); :func:`get_benchmark`
            raises :class:`ExternalBenchmarkError` for it.
        module_path: Importable module holding the loader (e.g.
            ``"langres.data.amazon_google"``).
        loader_symbol: Attribute in ``module_path`` that is (or builds) the
            benchmark — a ``Benchmark`` **class** (instantiated with ``()``) or an
            already-built instance.
        fetch_hint: For ``loadable=False`` entries, where/how to obtain the data;
            surfaced in the external-only error. ``None`` for loadable entries.
        license: The licence of the data as its source states it, or ``"not stated"``.
        source_url: The page that states it or, if none does, where the data comes from.
            Every entry in this module sets both.
    """

    name: str
    task: BenchmarkTask
    domain: str
    loadable: bool
    module_path: str
    loader_symbol: str
    fetch_hint: str | None = None
    license: str = "not stated"
    source_url: str = ""


#: The static manifest. Populated by :func:`register` at module import; the
#: orchestrator owns these entries centrally (one ``register(...)`` line each) so
#: parallel dataset agents never collide editing a shared dict literal.
_BENCHMARKS: dict[str, BenchmarkEntry] = {}


def register(entry: BenchmarkEntry) -> None:
    """Add ``entry`` to the manifest.

    Args:
        entry: The benchmark metadata to register.

    Raises:
        ValueError: If a benchmark with the same ``name`` is already registered.
    """
    if entry.name in _BENCHMARKS:
        raise ValueError(f"Benchmark {entry.name!r} is already registered")
    _BENCHMARKS[entry.name] = entry


def list_benchmarks() -> list[BenchmarkEntry]:
    """Return every registered benchmark's metadata (import-free), name-sorted.

    Imports **no** loader module: safe in a core-only environment and guaranteed
    not to pull faiss / sentence-transformers into ``sys.modules``.
    """
    return sorted(_BENCHMARKS.values(), key=lambda e: e.name)


def list_methods() -> list[str]:
    """Return the resolution method names the registry can race (``ALL_METHODS``).

    Reads the import-light ``langres._method_names`` leaf (zero heavy deps) — the
    single source of truth these names share with ``langres.methods`` dispatch —
    **not** ``langres.methods`` itself (which pulls faiss / sentence-transformers
    / scikit-learn at module scope). So listing method names is safe in a
    core-only / partial-extras install.
    """
    from langres._method_names import ALL_METHODS

    return list(ALL_METHODS)


def _get_entry(name: str) -> BenchmarkEntry:
    """Look up a manifest entry by name, or raise an actionable error."""
    try:
        return _BENCHMARKS[name]
    except KeyError:
        available = sorted(_BENCHMARKS)
        suggestions = difflib.get_close_matches(name, available, n=3)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise UnknownBenchmark(
            f"Unknown benchmark {name!r}.{hint} "
            f"Available: {', '.join(available) or '(none registered)'}"
        ) from None


def get_benchmark(name: str) -> Benchmark[Any]:
    """Load and return the registered benchmark named ``name``.

    Imports only the selected loader module (lazily), then returns its
    ``loader_symbol`` — instantiating it if it is a class, or returning it as-is if
    it is already a benchmark instance.

    Args:
        name: A registered benchmark name (see :func:`list_benchmarks`).

    Returns:
        A ready benchmark conforming to :class:`~langres.core.benchmark.Benchmark`.

    Raises:
        UnknownBenchmark: If ``name`` is not registered (with a did-you-mean hint).
        ExternalBenchmarkError: If the entry is ``loadable=False`` (external-only).
        ImportError: If the loader needs an optional extra that is not installed
            (with a ``pip install langres[<extra>]`` hint).
    """
    entry = _get_entry(name)
    if not entry.loadable:
        source = f" ({entry.source_url})" if entry.source_url else ""
        raise ExternalBenchmarkError(
            f"Benchmark {name!r} is external-only and cannot be auto-loaded; "
            f"fetch it manually: {entry.fetch_hint or entry.module_path} "
            f"Licence of the data: {entry.license}{source}."
        )
    try:
        module = importlib.import_module(entry.module_path)
    except ModuleNotFoundError as exc:
        extra = _EXTRA_FOR_MODULE.get(exc.name or "")
        if extra is not None:
            raise ImportError(
                f"Benchmark {name!r} needs the [{extra}] extra "
                f"(missing package {exc.name!r}). Install it: pip install langres[{extra}]"
            ) from exc
        raise
    obj = getattr(module, entry.loader_symbol)
    # ``obj`` is a Benchmark class (instantiate) or an already-built instance.
    return cast("Benchmark[Any]", obj() if isinstance(obj, type) else obj)


# ---------------------------------------------------------------------------
# The static manifest: the existing four vendored benchmarks + the tiny fixture.
# All ship in-repo (loadable=True). External-only entries (e.g. OpenSanctions,
# loadable=False) are added by Wave C using the seam above.
# ---------------------------------------------------------------------------

register(
    BenchmarkEntry(
        name="fodors_zagat",
        task="linkage",
        domain="restaurant",
        loadable=True,
        module_path="langres.data.er_benchmarks",
        loader_symbol="FodorsZagatBenchmark",
        license="not stated",
        source_url="https://github.com/qcri/DeepER",
    )
)
register(
    BenchmarkEntry(
        name="amazon_google",
        task="linkage",
        domain="product",
        loadable=True,
        module_path="langres.data.amazon_google",
        loader_symbol="AmazonGoogleBenchmark",
        license="CC BY 4.0",
        source_url="https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution",
    )
)
register(
    BenchmarkEntry(
        name="abt_buy",
        task="linkage",
        domain="product",
        loadable=True,
        module_path="langres.data.abt_buy",
        loader_symbol="AbtBuyBenchmark",
        license="CC BY 4.0",
        source_url="https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution",
    )
)
register(
    BenchmarkEntry(
        name="febrl_person",
        task="linkage",
        domain="person",
        loadable=True,
        module_path="langres.data.febrl_person",
        loader_symbol="FebrlPersonBenchmark",
        license="ANUOS License 1.1",
        source_url="https://github.com/J535D165/recordlinkage",
    )
)
register(
    BenchmarkEntry(
        name="tiny_fixture",
        task="linkage",
        domain="product",
        loadable=True,
        module_path="langres.data.tiny_fixture",
        loader_symbol="TinyFixtureBenchmark",
        license="Apache-2.0",
        source_url="https://github.com/fxd24/langres",
    )
)

# ---------------------------------------------------------------------------
# Wave C/D: the four DeepMatcher-style loaders (bibliographic + product) plus
# the external-only OpenSanctions entry (loadable=False; never vendored because
# CC-BY-NC is incompatible with langres's Apache-2.0 license). Its fetch_hint
# points at the source data + the published matcher baselines.
# ---------------------------------------------------------------------------

register(
    BenchmarkEntry(
        name="dblp_acm",
        task="linkage",
        domain="bibliographic",
        loadable=True,
        module_path="langres.data.dblp_acm",
        loader_symbol="DblpAcmBenchmark",
        license="CC BY 4.0",
        source_url="https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution",
    )
)
register(
    BenchmarkEntry(
        name="dblp_scholar",
        task="linkage",
        domain="bibliographic",
        loadable=True,
        module_path="langres.data.dblp_scholar",
        loader_symbol="DblpScholarBenchmark",
        license="CC BY 4.0",
        source_url="https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution",
    )
)
register(
    BenchmarkEntry(
        name="walmart_amazon",
        task="linkage",
        domain="product",
        loadable=True,
        module_path="langres.data.walmart_amazon",
        loader_symbol="WalmartAmazonBenchmark",
        license="not stated",
        source_url="https://huggingface.co/datasets/matchbench/Walmart-Amazon",
    )
)
register(
    BenchmarkEntry(
        name="wdc_computers",
        task="linkage",
        domain="product",
        loadable=True,
        module_path="langres.data.wdc_computers",
        loader_symbol="WdcComputersBenchmark",
        license="not stated",
        source_url="https://huggingface.co/datasets/matchbench/WDC-computers",
    )
)
# ---------------------------------------------------------------------------
# The single-source DEDUPLICATION benchmark. Every entry above is a cross-source
# linkage task, which left ``dedupe()`` — langres's primary shipped verb — with
# nothing to be measured on. FEBRL3 is the classic intra-source dedup dataset:
# one 5000-record table (no ``source`` field to partition candidates by),
# clusters of size 1–6, gold given as entity membership rather than as the
# transitive closure of a pair file. Same generator and licence clearance as the
# ``febrl_person`` FEBRL4 linkage entry above.
# ---------------------------------------------------------------------------

register(
    BenchmarkEntry(
        name="febrl_dedup",
        task="dedup",
        domain="person",
        loadable=True,
        module_path="langres.data.febrl_dedup",
        loader_symbol="FebrlDedupBenchmark",
        license="ANUOS License 1.1",
        source_url="https://github.com/J535D165/recordlinkage",
    )
)

register(
    BenchmarkEntry(
        name="opensanctions",
        task="linkage",
        domain="person/org",
        loadable=False,
        module_path="",
        loader_symbol="",
        license="CC BY-NC 4.0",
        source_url="https://www.opensanctions.org/licensing/",
        fetch_hint=(
            "OpenSanctions is CC-BY-NC 4.0 — incompatible with langres's Apache-2.0 "
            "license, so it is never vendored. Fetch the entity-matching data from "
            "https://www.opensanctions.org/docs/ and compare against the published "
            "matcher baselines (rule-based F1 91.33, GPT-4o 98.95, "
            "DeepSeek-R1-Distill-14B 98.23, Llama-3.1-8B 95.94)."
        ),
    )
)

# GeoER has labelled pairs but no entity clusters, and joining its matches into
# clusters contradicts some of its own labels. It can therefore not satisfy the
# ``Benchmark`` protocol; the entry only says that it exists and how to get it.
register(
    BenchmarkEntry(
        name="geoer",
        task="linkage",
        domain="place",
        loadable=False,
        module_path="",
        loader_symbol="",
        license="not stated",
        source_url="https://github.com/PasqualeTurin/Geo-ER",
        fetch_hint=(
            "GeoER (github.com/PasqualeTurin/Geo-ER) has no licence, so it is never "
            "vendored, and it labels pairs, not entities. "
            "examples/research/geoer_baselines.py downloads it; "
            "langres.data.geoer.load_geoer reads the pairs."
        ),
    )
)

# One entry for all 24 datasets. They too have labelled pairs but no entities.
register(
    BenchmarkEntry(
        name="magellan_784",
        task="linkage",
        domain="mixed",
        loadable=False,
        module_path="",
        loader_symbol="",
        license="not stated",
        source_url="https://sites.google.com/site/anhaidgroup/useful-stuff/the-magellan-data-repository",
        fetch_hint=(
            "The 784 collection of the Magellan Data Repository (24 small datasets) states "
            "no licence, so it is never vendored, and it labels pairs, not entities. "
            "examples/research/magellan_784_audit.py downloads it; "
            "langres.data.magellan_784.load_magellan_784 reads the pairs."
        ),
    )
)

# One entry for the three FlexER datasets: pairs with several labels each, no entities.
register(
    BenchmarkEntry(
        name="flexer",
        task="linkage",
        domain="product",
        loadable=False,
        module_path="",
        loader_symbol="",
        license="Apache-2.0 (repository; data not mentioned)",
        source_url="https://github.com/BarGenossar/FlexER",
        fetch_hint=(
            "FlexER has one label per meaning of 'the same' for each pair, not entities, and "
            "its licence does not mention the data, which comes from web shops, so it is "
            "never vendored. examples/research/flexer_audit.py downloads it; "
            "langres.data.flexer.load_flexer reads the pairs."
        ),
    )
)

register(
    BenchmarkEntry(
        name="billiger",
        task="linkage",
        domain="product",
        loadable=False,
        module_path="",
        loader_symbol="",
        license="not stated",
        source_url="https://github.com/wbsg-uni-mannheim/billiger-de-products",
        fetch_hint=(
            "Billiger.de Products is released with the permission of solute GmbH but states no "
            "licence, so it is never vendored, and its test set labels pairs, not entities. "
            "examples/research/billiger_audit.py downloads it; "
            "langres.data.billiger.load_billiger reads the pairs."
        ),
    )
)
