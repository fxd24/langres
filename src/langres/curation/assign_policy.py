"""How one new record is placed: link, new entity, or a question for a person.

:class:`AssignPolicy` switches :class:`~langres.curation.anchor_store.AnchorStore` to
these rules. :func:`decide` holds the rules and nothing else: it reads judgements and
returns a decision, without storing or scoring anything.
"""

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from langres.core.models import PairwiseJudgement, predicted_match
from langres.curation.entity_log import Evidence


class AssignPolicy(BaseModel):
    """Turns on growing, best-match, reviewable assignment. See ``AnchorStore.assign``.

    Attributes:
        review_from: Scores from here up to the match threshold are "unsure": the record
            goes to review instead of starting a new entity. ``None`` leaves that band
            out; an abstention or a keep-apart conflict still goes to review.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    review_from: float | None = Field(default=None, ge=0.0, le=1.0)


class Decision(NamedTuple):
    """What to do with a record. ``entity_id`` is set for a ``link`` only."""

    type: Literal["new", "link", "review"]
    entity_id: str | None
    evidence: Evidence
    reasoning: str


def decide(
    judged: Iterable[tuple[str, str, PairwiseJudgement | None]],
    *,
    threshold: float,
    review_from: float | None,
    entities: Sequence[str],
    are_apart: Callable[[Sequence[str]], bool],
) -> Decision:
    """Choose from the comparisons of one new record with stored records.

    An entity is a *possible* match if one of its records matched, scored in the review
    band, or got no verdict. Then, in this order:

    1. Two possible entities that must be kept apart: ``review``.
    2. At least one match: ``link`` to the best score, the oldest entity on a tie. An
       abstention elsewhere does not change that; its entity is listed as a candidate.
    3. A possible entity but no match: ``review``.
    4. Otherwise ``new``. So an abstention never becomes ``new``.

    Args:
        judged: Stored record id, its entity, and the judgement; ``None`` if the matcher
            returned nothing for the pair, which counts as an abstention.
        threshold: The match threshold.
        review_from: See :class:`AssignPolicy`.
        entities: All entities, oldest first, to settle ties.
        are_apart: Whether two of the given entities must not be merged.
    """
    matched: dict[str, float] = {}  # entity -> best score among its matches
    unsure: set[str] = set()
    scores: dict[str, float] = {}  # entity -> best score of any of its records
    matched_record_ids: list[str] = []
    for record_id, entity_id, judgement in judged:
        score = None if judgement is None else judgement.score
        verdict = None if judgement is None else predicted_match(judgement, threshold)
        if score is not None:
            scores[entity_id] = max(score, scores.get(entity_id, 0.0))
        if verdict is True:
            matched_record_ids.append(record_id)
            # A plain "yes" has no score; it ranks before any scored match.
            rank = math.inf if score is None else score
            matched[entity_id] = max(rank, matched.get(entity_id, 0.0))
        elif verdict is None:
            unsure.add(entity_id)
        elif judgement is not None and judgement.decision is None and score is not None:
            if review_from is not None and score >= review_from:
                unsure.add(entity_id)

    age = {entity_id: position for position, entity_id in enumerate(entities)}

    def order(entity_id: str) -> tuple[bool, float, bool, float, int]:
        return (
            entity_id not in matched,
            -matched.get(entity_id, 0.0),
            entity_id not in unsure,
            -scores.get(entity_id, -1.0),
            age[entity_id],
        )

    possible = sorted(matched.keys() | unsure, key=order)
    if not possible:
        best = max(scores.values(), default=None)
        return Decision(
            "new", None, Evidence(score=best, threshold=threshold), "no stored record matched"
        )

    ranked = sorted(matched.keys() | unsure | scores.keys(), key=order)
    runner_up = ranked[1] if len(ranked) > 1 else None
    evidence = Evidence(
        matched_record_ids=tuple(matched_record_ids),
        candidate_entity_ids=tuple(possible),
        score=scores.get(possible[0]),
        threshold=threshold,
        runner_up_entity_id=runner_up,
        runner_up_score=None if runner_up is None else scores.get(runner_up),
    )
    if len(possible) > 1 and are_apart(possible):
        return Decision("review", None, evidence, "possible matches must be kept apart")
    if matched:
        reasoning = f"best match among {len(matched)} matching entities"
        return Decision("link", possible[0], evidence, reasoning)
    return Decision("review", None, evidence, "possible match, but no clear one")
