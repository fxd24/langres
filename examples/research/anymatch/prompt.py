"""The AnyMatch text format. Standard library only: the GPU box imports this file alone."""

from __future__ import annotations

from collections.abc import Sequence

MISSING = "N/A"


def serialize_record(values: Sequence[str | None]) -> str:
    """Join attribute values as ``COL v1 , COL v2``. An empty value becomes ``N/A``."""
    return " , ".join(f"COL {(v or '').strip() or MISSING}" for v in values)


def render_pair(left: str, right: str) -> str:
    """Put two serialized records into the question that the classifier reads."""
    return (
        f"Record A is <p>{left} </p>. Record B is <p>{right} </p>. "
        "Given the attributes of the two records, are they the same?"
    )
