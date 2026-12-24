"""Pytest configuration and shared fixtures for langres tests."""

import os
from collections.abc import Iterable
from typing import Any

import pytest

# W0.4 SPEND-SAFETY: the handful of @pytest.mark.integration tests that make a
# real, billed OpenRouter call must never run by accident. A key alone used to
# be enough to trigger them -- and litellm's import-time load_dotenv() side
# effect (fixed in W0.4, see tests/test_import_budget.py) could populate that
# key from an unrelated .env even when the developer never intended a paid
# run, which is exactly how this already cost real spend once. Both gates now
# require this explicit opt-in on TOP OF a key being present.
PAID_TESTS_ENABLED = (
    bool(os.getenv("OPENROUTER_API_KEY")) and os.getenv("LANGRES_RUN_PAID_TESTS") == "1"
)
PAID_TEST_SKIP_REASON = (
    "requires OPENROUTER_API_KEY AND LANGRES_RUN_PAID_TESTS=1 (explicit "
    "opt-in for a real, billed OpenRouter call)"
)


def pairs_from_candidates(candidates: Iterable[Any]) -> set[frozenset[str]]:
    """Canonical (order-independent) pair-id set from an ``ERCandidate`` stream.

    Shared by the ``stream()`` vs ``stream_groups()`` pairs-equivalence property
    tests (CEO #14) so both the default derived grouping and VectorBlocker's
    native grouping compare against the same extraction logic.
    """
    return {frozenset([c.left.id, c.right.id]) for c in candidates}


def pairs_from_groups(groups: Iterable[Any]) -> set[frozenset[str]]:
    """Canonical (order-independent) pair-id set from an ``ERCandidateGroup`` stream.

    Flattens each group into (anchor, member) edges. Used opposite
    :func:`pairs_from_candidates` in the pairs-equivalence property tests.
    """
    return {frozenset([group.anchor.id, member.id]) for group in groups for member in group.members}


def edge_list_from_groups(groups: Iterable[Any]) -> list[frozenset[str]]:
    """Canonical (anchor, member) edges from an ``ERCandidateGroup`` stream, AS A LIST.

    Unlike :func:`pairs_from_groups` (which returns a ``set`` and so silently
    collapses a pair that appears in two different groups), this preserves
    duplicates -- use it to assert NO duplicate edge exists across groups
    (``len(edges) == len(set(edges))``), not just that the covered pair SET is
    correct.
    """
    return [frozenset([group.anchor.id, member.id]) for group in groups for member in group.members]


@pytest.fixture(scope="session")
def tiny_gpt2(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A folder with an untrained two-layer GPT-2 that knows eight colours. No download."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["[UNK]", "<end>", "N", "/", "A", "B", "COL", ",", ".", "<", ">", "p", "?"]
    words += "red blue green black white pink grey brown".split()
    words += "Record is Given the attributes of two records are they same".split()
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    folder = tmp_path_factory.mktemp("tiny-gpt2")
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", eos_token="<end>", model_max_length=128
    ).save_pretrained(folder)
    torch.manual_seed(0)
    config = transformers.GPT2Config(
        vocab_size=len(words), n_positions=128, n_embd=32, n_layer=2, n_head=2,
        bos_token_id=1, eos_token_id=1,
    )  # fmt: skip
    transformers.GPT2Model(config).save_pretrained(folder)
    return str(folder)
