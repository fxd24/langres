"""Embedding-backed retrieval as the first Source in an explicit topology."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Generic, TypeVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from langres.core.blockers.all_pairs import register_schema_idempotent, schema_to_factory
from langres.core.comparators import StringComparator
from langres.core.indexes.qdrant_dense_index import QdrantDenseIndex
from langres.core.model_ref import to_config
from langres.core.op import Records, Source
from langres.core.pairs import PairRow, Pairs
from langres.core.registry import (
    OpSerializer,
    register_op_serializer,
    schema_from_config,
    schema_to_config,
)
from langres.resources.base import Embedder, require_unique_ids

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class Retrieve(Source[SchemaT], Generic[SchemaT]):
    """Retrieve each record's nearest neighbours with one Embedder resource.

    Retrieval owns candidate generation and its heuristic cosine score. It does
    not decide whether that score is used for a top-k prune, a final threshold,
    or input to a downstream Rerank/LLM stage; following Select operations own
    those roles.
    """

    def __init__(
        self,
        resource: Embedder,
        *,
        schema: type[SchemaT],
        k: int = 20,
        text_field: str | None = None,
        source_field: str | None = None,
    ) -> None:
        if k <= 0:
            raise ValueError("Retrieve.k must be positive")
        if text_field is not None and text_field not in schema.model_fields:
            raise ValueError(
                f"Retrieve text_field {text_field!r} is not declared by {schema.__name__}"
            )
        if source_field is not None and source_field not in schema.model_fields:
            raise ValueError(
                f"Retrieve source_field {source_field!r} is not declared by {schema.__name__}"
            )
        self.resource = resource
        self._schema = schema
        self._schema_name = register_schema_idempotent(schema)
        self.k = k
        self.text_field = text_field
        self.source_field = source_field
        self._index = QdrantDenseIndex()
        self._factory = schema_to_factory(schema)
        self._default_fields = (
            ()
            if text_field is not None
            else tuple(spec.name for spec in StringComparator.from_schema(schema).feature_specs)
        )

    @property
    def schema(self) -> type[BaseModel]:
        """The declarative entity schema used to normalize retrieval records."""
        return self._schema

    @property
    def config(self) -> dict[str, object]:
        """Safe scalar topology parameters; the Embedder is a nested resource."""
        return {
            **schema_to_config(self._schema_name, key="schema_name"),
            "k": self.k,
            "text_field": self.text_field,
            "source_field": self.source_field,
        }

    @classmethod
    def from_config(
        cls,
        resource: Embedder,
        config: dict[str, object],
    ) -> "Retrieve[Any]":
        """Rebuild around a validated Embedder resource."""
        schema = schema_from_config(config, key="schema_name")
        text_field = config["text_field"]
        source_field = config.get("source_field")
        return Retrieve(
            resource,
            schema=schema,
            k=int(config["k"]),  # type: ignore[call-overload]
            text_field=str(text_field) if text_field is not None else None,
            source_field=str(source_field) if source_field is not None else None,
        )

    def _text(self, entity: SchemaT) -> str:
        if self.text_field is not None:
            return str(getattr(entity, self.text_field))
        return " ".join(
            str(getattr(entity, field))
            for field in self._default_fields
            if getattr(entity, field, None)
        )

    def forward(self, records: Records) -> Pairs[SchemaT]:
        """Embed records once and emit the union of their top-k cosine neighbours."""
        entities = [self._factory(record) for record in records]
        ids = [str(entity.id) for entity in entities]  # type: ignore[attr-defined]
        # ``ERModel.compare(a, a)`` deliberately permits a self-comparison. Only
        # equal entities may share the stable id here: distinct records with one
        # id would collapse in the id-keyed store and make downstream resources
        # compare one of them to itself.
        is_self_compare = len(entities) == 2 and ids[0] == ids[1] and entities[0] == entities[1]
        if not is_self_compare:
            require_unique_ids(ids, field="record ids", operation="Retrieve")
        store = dict(zip(ids, entities, strict=True))
        if len(entities) < 2:
            return Pairs(store=store, rows=[])

        batch = self.resource.embed([self._text(entity) for entity in entities])
        if batch.model_ref != self.resource.model_ref:
            raise ValueError(
                "Embedder returned a batch with a different model_ref from the resource"
            )
        vectors = np.asarray(batch.vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(entities):
            raise ValueError(
                "Embedder must return one 2D vector row per retrieval record; "
                f"got shape {vectors.shape} for {len(entities)} records"
            )
        groups = (
            [str(getattr(entity, self.source_field)) for entity in entities]
            if self.source_field is not None
            else None
        )
        similarities, neighbours = self._index.search_all(vectors, k=self.k, groups=groups)

        selected: dict[tuple[str, str], tuple[str, str, float]] = {}
        for index, row in enumerate(similarities):
            for column, neighbour in enumerate(neighbours[index]):
                if neighbour < 0:
                    continue
                first_id, second_id = ids[index], ids[int(neighbour)]
                pair = (first_id, second_id) if first_id <= second_id else (second_id, first_id)
                score = float(np.clip(row[column], 0.0, 1.0))
                prior = selected.get(pair)
                selected[pair] = (
                    prior[0] if prior is not None else first_id,
                    prior[1] if prior is not None else second_id,
                    max(score, prior[2] if prior is not None else 0.0),
                )

        provenance = {
            "retrieve": {
                "model_ref": to_config(batch.model_ref),
                "runtime": self.resource.runtime_config.model_dump(mode="json"),
                "embedding": (
                    batch.facts.model_dump(mode="json") if batch.facts is not None else None
                ),
            }
        }
        rows: list[PairRow[SchemaT]] = [
            PairRow(
                left_id=left_id,
                right_id=right_id,
                blocker_name="retrieve",
                score=score,
                score_type="heuristic",
                decision_step="retrieve",
                provenance=provenance,
            )
            for _, (left_id, right_id, score) in sorted(selected.items())
        ]
        return Pairs(store=store, rows=rows)


class _RetrieveParams(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_name: str = Field(min_length=1)
    schema_fields: list[str] | None = None
    k: int = Field(gt=0)
    text_field: str | None = None
    source_field: str | None = None


def _dump_retrieve(stage: object) -> tuple[dict[str, object], object | None]:
    if not isinstance(stage, Retrieve):
        raise TypeError("retrieve serializer requires an exact Retrieve operation")
    return stage.config, stage.resource


def _load_retrieve(
    params: dict[str, object],
    component: object | None,
    _state_dir: Path,
) -> Retrieve[Any]:
    if not isinstance(component, Embedder):
        raise TypeError("OpSpec role 'retrieve' requires an Embedder resource")
    return Retrieve.from_config(component, params)


def _validate_retrieve(params: dict[str, object]) -> dict[str, object]:
    validated = _RetrieveParams.model_validate(params).model_dump()
    if validated["schema_fields"] is None:  # only an inferred schema has this entry
        del validated["schema_fields"]
    return validated


register_op_serializer(
    OpSerializer(
        role="retrieve",
        op_type=Retrieve,
        dump=_dump_retrieve,
        load=_load_retrieve,
        component_slot="resource",
        validate_params=_validate_retrieve,
    )
)

__all__ = ["Retrieve"]
