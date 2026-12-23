"""One merged record per entity, where each value came from, and undoing a wrong merge.

Run it ($0, offline)::

    uv run python examples/golden_records.py

``print`` is allowed in examples (this is demonstration, not library code).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from langres.curation.canonicalizer import Canonicalizer
from langres.curation.entity_log import EntityLog, Evidence, Move
from langres.curation.golden_records import GoldenRecords

RECORDS: list[dict[str, Any]] = [
    {"id": "crm-1", "name": "Acme Corporation", "phone": "555-0100", "city": None, "seen": 2023},
    {"id": "web-1", "name": "Acme Corp", "phone": "555-0111", "city": "Springfield", "seen": 2026},
    {
        "id": "crm-2",
        "name": "Acme Catering and Events",
        "phone": "555-0177",
        "city": "Ogdenville",
        "seen": 2024,
    },
]

# What `FuzzyString(threshold=...).dedupe(RECORDS)` or any other model returns.
CLUSTERS = [{"crm-1", "web-1"}]


def run_demo(path: Path) -> dict[str, Any]:
    """Merge, undo and reload; returns the merged records the test checks."""
    rules = Canonicalizer(
        default_strategy="longest",
        field_strategies={"phone": "most_recent", "seen": "most_recent"},
        timestamp_field="seen",
    )
    GoldenRecords.from_clusters(RECORDS, CLUSTERS, rules).log.save(path)
    golden = GoldenRecords(EntityLog(path), rules)  # from here on, every change is on disk
    before = golden.get("e0")

    # Somebody merges the caterer into the corporation by mistake ...
    wrong = golden.merge("e0", "e1")
    merged = golden.get("e0")
    # ... and a new record is linked because it matched the caterer.
    golden.log.append(
        "link",
        [Move(record_id="web-2", before=None, after="e0")],
        records={"web-2": {"id": "web-2", "name": "Acme Catering Ltd", "seen": 2026}},
        evidence=Evidence(matched_record_ids=("crm-2",), score=0.93, threshold=0.8),
    )

    golden.undo(wrong.seq)
    try:
        golden.merge("e0", "e1")
        refused = ""
    except ValueError as error:
        refused = str(error)

    reopened = GoldenRecords(EntityLog(path), rules)
    return {
        "before": before,
        "merged": merged,
        "after": reopened.get("e0"),
        "caterer": reopened.get("e1"),
        "refused": refused,
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        results = run_demo(Path(folder) / "entities.jsonl")
    print("Merged record of e0, and where each value came from:")
    for field, source in results["before"].provenance.items():
        value = results["before"].record[field]
        print(f"  {field:6} {value!s:18} {source.record_id} ({source.rule})")
    print(f"\nAfter the wrong merge the name is {results['merged'].record['name']!r}.")
    print(f"After the undo e0 is as before: {results['after'] == results['before']}")
    print(f"The later record went with the caterer: {results['caterer'].member_ids}")
    print(f"The same merge again is refused: {results['refused']}")


if __name__ == "__main__":
    main()
