"""The golden-records example runs and shows what it says ($0)."""

from __future__ import annotations

from pathlib import Path

from examples.golden_records import run_demo


def test_wrong_merge_is_undone_and_stays_undone(tmp_path: Path) -> None:
    results = run_demo(tmp_path / "entities.jsonl")
    before, merged = results["before"], results["merged"]
    assert before.record["phone"] == "555-0111"
    assert before.provenance["phone"].record_id == "web-1"
    assert merged.member_ids == ("crm-1", "web-1", "crm-2")
    assert merged.record["name"] == "Acme Catering and Events" != before.record["name"]
    assert results["after"] == before
    assert results["caterer"].member_ids == ("crm-2", "web-2")
    assert "kept apart" in results["refused"]
