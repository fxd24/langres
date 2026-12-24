"""Train a small language model to say whether two records are the same.

:class:`SequenceClassifierMatcher` puts a yes/no classification layer on a Hugging Face model
and trains all its weights on labelled pairs. It reads a pair as one text that holds the values
of both records, never the column names, so one trained matcher works on schemas it has not
seen. The text and the training numbers are those of AnyMatch (arXiv 2409.04073);
:mod:`langres.training.anymatch` builds the training pairs of that paper.

``torch`` and ``transformers`` (the ``[semantic]`` extra) are imported on first use, never when
this module is loaded.
"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Iterable, Iterator, Sequence
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast

from pydantic import BaseModel

from langres.core.matcher import Matcher, SchemaT
from langres.core.models import ERCandidate, PairwiseJudgement
from langres.core.registry import register

if TYPE_CHECKING:
    from langres.tracking.trackers import TrackerSpec
    from langres.training.finetune import LabeledCandidate

logger = logging.getLogger(__name__)

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
EPOCHS = 50
#: Stop after this many epochs without a better F1 on the pairs that were set aside.
PATIENCE = 6
BATCH = 32
#: Each record is cut after this many tokens, or earlier if the base model reads less.
RECORD_TOKENS = 256
#: A batch with more padded tokens than this is computed in parts; the result is the same.
#: The two values keep GPT-2 under 6 GB of GPU memory.
TRAIN_TOKENS = 4096
PREDICT_TOKENS = 16384
#: Candidates that ``forward`` holds in memory at a time.
PREDICT_CHUNK = 4096


def value_text(value: object) -> str:
    """A value as text without outer spaces; ``""`` for ``None``, NaN and blank values."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def record_text(record: BaseModel) -> str:
    """The values of a record in the order of its schema, without the ``id``.

    ``COL Bose QC 35 , COL N/A``: a missing value is written as ``N/A``.
    """
    fields = [name for name in type(record).model_fields if name != "id"]
    return " , ".join(f"COL {value_text(getattr(record, name)) or 'N/A'}" for name in fields)


def require_matches_and_non_matches(labels: Iterable[bool], what: str) -> None:
    """Raise if ``labels`` has only one kind; ``what`` starts the message."""
    kinds = {bool(label) for label in labels}
    if len(kinds) < 2:
        have = "no labels" if not kinds else "only matches" if True in kinds else "only non-matches"
        raise ValueError(
            f"{what}: {have}. A matcher learns from both kinds. If you recorded only matches, add "
            "pairs that were looked at and are different records."
        )


def set_aside(
    pairs: Sequence[LabeledCandidate], *, seed: int = 0
) -> tuple[list[LabeledCandidate], list[LabeledCandidate]]:
    """Take a tenth of the matches and a tenth of the non-matches out, to decide when to stop.

    Call it on the original labelled pairs, **before** choosing, balancing or copying them.
    A pair and its copies (same two ids, in either order) stay together. A kind with a single
    pair is not split.

    The same record can be on both sides, in different pairs, because real labels often connect
    most records. So the F1 on these pairs looks better than the matcher is on new records, and it
    can favour training for too long. Use it only to choose the epoch, never as a measure of
    quality; ``Resolver.fit(split=...)`` measures that on records that were not trained on.

    Returns:
        ``(rest, set_aside)``, both in input order.
    """
    groups: dict[frozenset[str], list[int]] = {}
    for i, (candidate, _) in enumerate(pairs):
        key = frozenset({str(candidate.left.id), str(candidate.right.id)})
        groups.setdefault(key, []).append(i)
    rng = random.Random(seed)
    held: set[int] = set()
    for kind in (True, False):
        members = [indices for indices in groups.values() if bool(pairs[indices[0]][1]) is kind]
        size = max(1, round(len(members) / 10)) if len(members) > 1 else 0
        held.update(i for indices in rng.sample(members, size) for i in indices)
    return (
        [pair for i, pair in enumerate(pairs) if i not in held],
        [pair for i, pair in enumerate(pairs) if i in held],
    )


@register("sequence_classifier")
class SequenceClassifierMatcher(Matcher[SchemaT]):
    """A yes/no classifier on the text of a pair, trained with :meth:`fit`.

    Override :meth:`question` to ask something else, for example to add a rule. A subclass needs
    its own ``@register`` name **and** the same ``type_name``; otherwise it is saved as this class.

    Example::

        matcher = SequenceClassifierMatcher("openai-community/gpt2")
        matcher.fit(candidates, labels)
        Resolver.from_schema(Product, matcher=matcher, threshold=0.5).save("my-matcher")
    """

    type_name: ClassVar[str] = "sequence_classifier"

    def __init__(self, base: str = "openai-community/gpt2") -> None:
        """Create an untrained matcher.

        Args:
            base: Hugging Face id or folder of the model to start from. Any model that
                ``AutoModelForSequenceClassification`` loads; tried with GPT-2 only.
        """
        self.base = base
        self._model: Any = None
        self._tokenizer: Any = None

    # --- text -------------------------------------------------------------------------

    def question(self, candidate: ERCandidate[SchemaT]) -> str:
        """The question that ends the text of a pair."""
        return "Given the attributes of the two records, are they the same?"

    def pair_text(self, candidate: ERCandidate[SchemaT]) -> str:
        """The text of a pair, as it is read in training and in use (long records are cut)."""
        return _render(
            record_text(candidate.left), record_text(candidate.right), self.question(candidate)
        )

    # --- training -----------------------------------------------------------------------

    def fit(
        self,
        candidates: Iterable[ERCandidate[SchemaT]],
        labels: Sequence[bool],
        *,
        valid: Sequence[LabeledCandidate] | None = None,
        seed: int = 0,
        tracker: TrackerSpec = None,
    ) -> None:
        """Train on labelled pairs and keep the epoch with the best F1 on ``valid``.

        That F1 only chooses the epoch. It is not a measure of quality, see :func:`set_aside`.

        Args:
            candidates: The pairs to learn from.
            labels: One label per candidate, in the same order.
            valid: Pairs that decide when to stop. By default :func:`set_aside` takes them out
                of ``candidates``. That is right for plain labelled pairs. If the pairs were
                chosen, balanced or copied, call :func:`set_aside` before that and pass ``valid``.
            seed: Fixes the new layer, the order of the batches, dropout and what is set aside.
                Sets torch's global seed.
            tracker: Shows the loss and that F1 after every epoch in an experiment tracker,
                for example ``"trackio"`` (see
                :func:`~langres.tracking.trackers.resolve_tracker`).

        Raises:
            ValueError: If the lengths differ, or if the pairs or ``valid`` do not contain both
                matches and non-matches.
            ImportError: Without the ``[semantic]`` extra.
        """
        materialized = list(candidates)
        if len(materialized) != len(labels):
            raise ValueError(
                f"fit received {len(materialized)} candidates but {len(labels)} labels; "
                "it needs one label per candidate, in the same order."
            )
        train: list[LabeledCandidate] = list(zip(materialized, labels, strict=True))
        require_matches_and_non_matches((y for _, y in train), "Cannot train")
        if valid is None:
            train, valid = set_aside(train, seed=seed)
        require_matches_and_non_matches(
            (y for _, y in valid),
            "Nothing to decide early stopping with (add labels or pass valid=)",
        )

        from langres.tracking.runs import RunContext, capture_run
        from langres.tracking.trackers import resolve_tracker

        backend = resolve_tracker(tracker)
        torch, transformers = _import_backend()
        device = _device(torch)
        torch.manual_seed(seed)
        tokenizer = transformers.AutoTokenizer.from_pretrained(self.base)
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            self.base, num_labels=2
        )
        pad = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id
        model.config.pad_token_id = pad
        model.float().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        limit = _max_tokens(tokenizer, model)
        ids = _token_ids(self, tokenizer, limit, [c for c, _ in train])
        targets = [int(y) for _, y in train]
        valid_ids = _token_ids(self, tokenizer, limit, [c for c, _ in valid])
        valid_labels = [bool(y) for _, y in valid]

        best_f1, best_epoch, best_weights = -1.0, -1, None
        context = RunContext(
            experiment="train-matcher",
            dataset_name=f"{len(train)} labelled pairs",
            method=self.type_name,
            seeds={"fit": seed},
            tags={"base": self.base},
        )
        with capture_run(context, tracker=backend) as run:
            for epoch in range(EPOCHS):
                model.train()
                loss = 0.0
                for batch in _batches([len(i) for i in ids], random.Random(f"{seed}-{epoch}")):
                    loss += _train_step(
                        model, optimizer, [ids[i] for i in batch], [targets[i] for i in batch], pad
                    )
                loss /= len(ids)
                f1 = _f1(_predict(model, valid_ids, pad), valid_labels)
                logger.info(
                    "epoch %d: loss %.4f, F1 for early stopping (not quality) %.2f",
                    epoch,
                    loss,
                    f1,
                )
                run.log_metrics({"loss": loss, "early_stopping_f1": f1}, step=epoch)
                if f1 > best_f1:
                    best_f1, best_epoch = f1, epoch
                    best_weights = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                if epoch - best_epoch >= PATIENCE:
                    break
        if best_f1 == 0:
            logger.warning(
                "%s found none of the matches in valid; it needs more labelled pairs.",
                type(self).__name__,
            )
        model.load_state_dict(best_weights)
        self._model, self._tokenizer = model, tokenizer

    # --- scoring --------------------------------------------------------------------------

    def forward(self, candidates: Iterator[ERCandidate[SchemaT]]) -> Iterator[PairwiseJudgement]:
        """Score each candidate with the probability that both records are the same.

        Raises:
            ValueError: Before :meth:`fit` or loading.
        """
        if self._model is None:
            raise ValueError(f"{type(self).__name__} is not trained yet: call fit() first.")
        limit = _max_tokens(self._tokenizer, self._model)
        for chunk in batched(candidates, PREDICT_CHUNK):
            ids = _token_ids(self, self._tokenizer, limit, chunk)
            probabilities = _predict(self._model, ids, self._model.config.pad_token_id)
            for candidate, probability in zip(chunk, probabilities, strict=True):
                yield PairwiseJudgement(
                    left_id=candidate.left.id,  # type: ignore[attr-defined]
                    right_id=candidate.right.id,  # type: ignore[attr-defined]
                    score=probability,
                    score_type="calibrated_prob",
                    decision_step=self.type_name,
                    provenance={"base": self.base},
                )

    # --- saving ------------------------------------------------------------------------------

    @property
    def config(self) -> dict[str, object]:
        """What the constructor needs. The weights are saved by :meth:`save_state`."""
        return {"base": self.base}

    @classmethod
    def from_config(cls, config: dict[str, object]) -> SequenceClassifierMatcher[SchemaT]:
        """Create an untrained matcher from :attr:`config`."""
        return cls(base=cast("str", config["base"]))

    def save_state(self, state_dir: Path) -> None:
        """Write the trained weights and the tokenizer; nothing if untrained."""
        if self._model is None:
            return
        self._model.save_pretrained(state_dir)
        self._tokenizer.save_pretrained(state_dir)

    def load_state(self, state_dir: Path) -> None:
        """Read what :meth:`save_state` wrote. Needs no network and never reads a pickle file."""
        torch, transformers = _import_backend()
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            state_dir, local_files_only=True
        )
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            state_dir, local_files_only=True, use_safetensors=True
        )
        self._model = model.float().to(_device(torch))


def _render(left: str, right: str, question: str) -> str:
    return f"Record A is <p>{left} </p>. Record B is <p>{right} </p>. {question}"


def _import_backend() -> tuple[Any, Any]:
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "SequenceClassifierMatcher needs torch and transformers: pip install 'langres[semantic]'"
        ) from exc
    return torch, transformers


def _device(torch: Any) -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _max_tokens(tokenizer: Any, model: Any) -> int:
    """The longest text that the model reads."""
    limit = getattr(model.config, "max_position_embeddings", None) or tokenizer.model_max_length
    return int(min(limit, tokenizer.model_max_length))


def _token_ids(
    matcher: SequenceClassifierMatcher[Any],
    tokenizer: Any,
    limit: int,
    candidates: Sequence[ERCandidate[Any]],
) -> list[list[int]]:
    """Token ids of each pair. Records are cut so that the question always fits."""
    questions = [matcher.question(c) for c in candidates]
    empty = tokenizer([_render("", "", q) for q in set(questions)])["input_ids"]
    # 8 spare tokens: a cut text can take a few more tokens when it is read again.
    room = max(1, min(RECORD_TOKENS, (limit - max(map(len, empty))) // 2 - 8))
    sides = [record_text(record) for c in candidates for record in (c.left, c.right)]
    for i, ids in enumerate(tokenizer(sides, add_special_tokens=False, verbose=False)["input_ids"]):
        if len(ids) > room:
            sides[i] = tokenizer.decode(ids[:room])
    texts = [
        _render(left, right, question)
        for left, right, question in zip(sides[::2], sides[1::2], questions, strict=True)
    ]
    return cast("list[list[int]]", tokenizer(texts, truncation=True, max_length=limit)["input_ids"])


def _batches(lengths: list[int], rng: random.Random) -> list[list[int]]:
    """Random batches of texts with similar length, in random order."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    out: list[list[int]] = []
    for block in batched(order, BATCH * 50):
        out += map(list, batched(sorted(block, key=lambda i: lengths[i]), BATCH))
    rng.shuffle(out)
    return out


def _parts(batch: Sequence[int], lengths: Sequence[int], limit: int) -> Iterator[tuple[int, ...]]:
    """Cut a batch so that each part has at most ``limit`` tokens once padded."""
    return batched(batch, max(1, limit // max(lengths[i] for i in batch)))


def _tensors(ids: Sequence[list[int]], pad: int, device: Any) -> dict[str, Any]:
    import torch

    width = max(map(len, ids))
    return {
        "input_ids": torch.tensor([i + [pad] * (width - len(i)) for i in ids], device=device),
        "attention_mask": torch.tensor(
            [[1] * len(i) + [0] * (width - len(i)) for i in ids], device=device
        ),
    }


def _autocast(device: Any) -> Any:
    """Half precision on CUDA only."""
    import torch

    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def _train_step(
    model: Any, optimizer: Any, ids: list[list[int]], labels: list[int], pad: int
) -> float:
    """One optimiser step on one batch. Returns the summed loss of its pairs."""
    import torch

    total = 0.0
    for part in _parts(range(len(ids)), [len(i) for i in ids], TRAIN_TOKENS):
        with _autocast(model.device):
            loss = model(
                **_tensors([ids[i] for i in part], pad, model.device),
                labels=torch.tensor([labels[i] for i in part], device=model.device),
            ).loss
        (loss * len(part) / len(ids)).backward()
        total += loss.item() * len(part)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return total


def _predict(model: Any, ids: list[list[int]], pad: int) -> list[float]:
    """Probability of a match for each text, in input order."""
    import torch

    model.eval()
    out = [0.0] * len(ids)
    lengths = [len(i) for i in ids]
    order = sorted(range(len(ids)), key=lambda i: lengths[i])
    with torch.inference_mode(), _autocast(model.device):
        for batch in batched(order, 128):
            for part in _parts(batch, lengths, PREDICT_TOKENS):
                logits = model(**_tensors([ids[i] for i in part], pad, model.device)).logits
                for i, p in zip(part, logits.float().softmax(-1)[:, 1].tolist(), strict=True):
                    out[i] = p
    return out


def _f1(probabilities: Sequence[float], labels: Sequence[bool]) -> float:
    """F1 in percent; a pair is a match from a probability of 0.5."""
    guesses = [p >= 0.5 for p in probabilities]
    hits = sum(1 for g, y in zip(guesses, labels, strict=True) if g and y)
    return 200 * hits / (sum(guesses) + sum(labels)) if hits else 0.0
