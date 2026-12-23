"""Survivorship correctness for :class:`~langres.curation.canonicalizer.Canonicalizer`.

Per-strategy "known winner" cases, the enrichment loop, edge cases (all-null,
single-record identity, tie-break determinism), config validation, and a
config save/load round-trip (in-process + a fresh subprocess — the M2 lesson).
"""

import json
import random
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

from langres.curation.canonicalizer import Canonicalizer
from langres.curation.canonicalizer import (
    DEFAULT_STRATEGY,
    FieldContext,
    _is_missing,
)


# ----------------------------------------------------------------------------
# Per-strategy correctness: a group with a KNOWN winner per field.
# ----------------------------------------------------------------------------


def test_most_complete_prefers_richest_source_record() -> None:
    """The value comes from the record carrying the most non-missing fields."""
    records = [
        {"id": "1", "name": "Ann", "phone": None, "city": None},  # completeness 1
        {"id": "2", "name": "Ann Lee", "phone": "555", "city": "NY"},  # completeness 3
    ]
    golden = Canonicalizer(default_strategy="most_complete").canonicalize(records)
    assert golden["name"] == "Ann Lee"  # richer record wins even though both present


def test_most_complete_fills_gap_from_sparser_record() -> None:
    """A field only the sparser record has is still taken (present beats absent)."""
    records = [
        {"id": "1", "name": "Ann Lee", "phone": "555"},  # no email
        {"id": "2", "name": "Ann", "email": "a@x.io"},  # only email holder
    ]
    golden = Canonicalizer().canonicalize(records)
    assert golden["email"] == "a@x.io"
    assert golden["phone"] == "555"


def test_longest_picks_longest_string() -> None:
    records = [{"id": "1", "name": "Bob"}, {"id": "2", "name": "Robert William"}]
    golden = Canonicalizer(field_strategies={"name": "longest"}).canonicalize(records)
    assert golden["name"] == "Robert William"


def test_most_frequent_picks_mode() -> None:
    records = [
        {"id": "1", "phone": "111"},
        {"id": "2", "phone": "222"},
        {"id": "3", "phone": "222"},
    ]
    golden = Canonicalizer(field_strategies={"phone": "most_frequent"}).canonicalize(records)
    assert golden["phone"] == "222"


def test_most_frequent_handles_unhashable_values() -> None:
    """A list/dict-valued field (multi-valued phones/emails) must not crash the mode."""
    records = [
        {"id": "1", "phones": ["a", "b"]},
        {"id": "2", "phones": ["a", "b"]},
        {"id": "3", "phones": ["c"]},
    ]
    golden = Canonicalizer(field_strategies={"phones": "most_frequent"}).canonicalize(records)
    assert golden["phones"] == ["a", "b"]  # most frequent WHOLE value, returned intact


def test_first_and_source_priority_are_first_non_missing() -> None:
    records = [{"id": "1", "name": None}, {"id": "2", "name": "Real"}, {"id": "3", "name": "Other"}]
    assert Canonicalizer(default_strategy="first").canonicalize(records)["name"] == "Real"
    assert Canonicalizer(default_strategy="source_priority").canonicalize(records)["name"] == "Real"


def test_most_recent_picks_latest_timestamp() -> None:
    records = [
        {"id": "1", "name": "Old Name", "updated_at": "2020-01-01"},
        {"id": "2", "name": "New Name", "updated_at": "2023-06-15"},
        {"id": "3", "name": "Undated", "updated_at": None},  # ignored (no timestamp)
    ]
    canon = Canonicalizer(default_strategy="most_recent", timestamp_field="updated_at")
    assert canon.canonicalize(records)["name"] == "New Name"


def test_most_recent_returns_none_when_no_record_is_dated() -> None:
    records = [{"id": "1", "name": "A", "ts": None}, {"id": "2", "name": "B", "ts": None}]
    canon = Canonicalizer(default_strategy="most_recent", timestamp_field="ts")
    assert canon.canonicalize(records)["name"] is None


# ----------------------------------------------------------------------------
# The enrichment loop.
# ----------------------------------------------------------------------------


def test_enrich_fills_missing_field_from_mention() -> None:
    """A sparse mention enriches the golden record: fills a field it lacked."""
    golden = {"id": "e0", "name": "Acme Corporation", "address": "123 Main St", "website": None}
    mention = {"id": "m9", "name": "Acme Corp", "website": "acme.com"}
    canon = Canonicalizer()
    enriched = canon.enrich(golden, mention)
    assert enriched["website"] == "acme.com"  # gap filled
    assert enriched["name"] == "Acme Corporation"  # richer golden retained
    assert enriched["address"] == "123 Main St"
    assert enriched["id"] == "e0"  # master id preserved


def test_enrich_is_canonicalize_over_two_records() -> None:
    """enrich(g, m) is exactly canonicalize([g, m]) with g's id kept."""
    golden = {"id": "e0", "name": "A", "phone": "555"}
    mention = {"id": "m1", "name": "A Inc", "phone": None, "email": "a@x.io"}
    canon = Canonicalizer()
    assert canon.enrich(golden, mention) == canon.canonicalize([golden, mention], entity_id="e0")


def test_enrich_can_restamp_entity_id() -> None:
    golden = {"id": "e0", "name": "A"}
    assert Canonicalizer().enrich(golden, {"id": "m1", "name": "A"}, entity_id="e7")["id"] == "e7"


# ----------------------------------------------------------------------------
# Edge cases.
# ----------------------------------------------------------------------------


def test_single_record_group_is_identity() -> None:
    record = {"id": "1", "name": "Solo", "phone": "555", "email": None}
    assert Canonicalizer().canonicalize([record]) == record


def test_single_record_preserves_missing_looking_fields_verbatim() -> None:
    """A singleton is copied, not survivorship'd: an empty-string field stays "" (not None).

    AnchorStore mints a size-1 entity for every unique record, so a real record
    with an empty field must not be silently nulled by canonicalize.
    """
    record = {"id": "1", "name": "Solo", "note": "", "tags": []}
    golden = Canonicalizer().canonicalize([record])
    assert golden == record  # verbatim copy — "" and [] preserved, not coerced to None
    restamped = Canonicalizer().canonicalize([record], entity_id="e9")
    assert restamped["id"] == "e9"
    assert restamped["note"] == "" and restamped["tags"] == []


def test_all_null_field_resolves_to_none() -> None:
    records = [{"id": "1", "name": "A", "fax": None}, {"id": "2", "name": "B", "fax": ""}]
    golden = Canonicalizer().canonicalize(records)
    assert "fax" in golden and golden["fax"] is None


def test_longest_and_most_frequent_return_none_when_all_missing() -> None:
    """A field null across the whole group resolves to None under any strategy."""
    records = [{"id": "1", "name": "A", "x": None}, {"id": "2", "name": "B", "x": ""}]
    assert Canonicalizer(field_strategies={"x": "longest"}).canonicalize(records)["x"] is None
    assert Canonicalizer(field_strategies={"x": "most_frequent"}).canonicalize(records)["x"] is None


def test_empty_group_raises() -> None:
    with pytest.raises(ValueError, match="at least one record"):
        Canonicalizer().canonicalize([])


def test_entity_id_stamps_master_id() -> None:
    golden = Canonicalizer().canonicalize([{"id": "1", "name": "A"}], entity_id="master-7")
    assert golden["id"] == "master-7"


def test_default_entity_id_is_first_record_id() -> None:
    golden = Canonicalizer().canonicalize([{"id": "first", "name": "A"}, {"id": "second"}])
    assert golden["id"] == "first"


def test_records_without_id_field_produce_idless_golden() -> None:
    """A group carrying no id field yields a golden without one (no crash)."""
    golden = Canonicalizer().canonicalize([{"name": "A"}, {"name": "A Inc", "city": "NY"}])
    assert "id" not in golden and golden["name"] == "A Inc"


def test_id_field_is_not_survivorshipped() -> None:
    """The id is stamped, never chosen by the (e.g. longest) attribute strategy."""
    records = [{"id": "short", "name": "A"}, {"id": "much-longer-id", "name": "A"}]
    golden = Canonicalizer(default_strategy="longest").canonicalize(records)
    assert golden["id"] == "short"  # first record's id, not the longest string


def test_custom_id_field() -> None:
    records = [{"pk": "p1", "name": "A"}, {"pk": "p2", "name": "A Inc", "city": "NY"}]
    golden = Canonicalizer(id_field="pk").canonicalize(records)
    assert golden["pk"] == "p1" and golden["name"] == "A Inc"


def test_zero_and_false_are_present_values() -> None:
    """0 / False are real values, not missing — a later None must not overwrite them."""
    records = [{"id": "1", "count": 0, "active": False}, {"id": "2", "count": None}]
    golden = Canonicalizer(default_strategy="first").canonicalize(records)
    assert golden["count"] == 0
    assert golden["active"] is False


def test_tie_break_is_deterministic_first_seen() -> None:
    """Equal-length / equal-frequency ties resolve to the first-seen value."""
    records = [{"id": "1", "name": "Bob"}, {"id": "2", "name": "Ann"}]  # both length 3
    assert (
        Canonicalizer(field_strategies={"name": "longest"}).canonicalize(records)["name"] == "Bob"
    )
    freq = [{"id": "1", "v": "x"}, {"id": "2", "v": "y"}]  # each once
    assert Canonicalizer(field_strategies={"v": "most_frequent"}).canonicalize(freq)["v"] == "x"


# ----------------------------------------------------------------------------
# Helpers / validation.
# ----------------------------------------------------------------------------


def test_is_missing_semantics() -> None:
    assert _is_missing(None)
    assert _is_missing("")
    assert _is_missing("   ")
    assert not _is_missing(0)
    assert not _is_missing(False)
    assert not _is_missing("x")


def test_field_context_present_skips_missing_and_absent() -> None:
    ctx = FieldContext(
        field="name",
        records=[{"name": "A"}, {"name": None}, {}, {"name": "B"}],
        id_field="id",
        timestamp_field=None,
    )
    assert ctx.present() == [(0, "A"), (3, "B")]


def test_unknown_strategy_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown survivorship strategy"):
        Canonicalizer(default_strategy="bogus")
    with pytest.raises(ValueError, match="Unknown survivorship strategy"):
        Canonicalizer(field_strategies={"name": "bogus"})


def test_most_recent_without_timestamp_field_rejected() -> None:
    with pytest.raises(ValueError, match="needs a `timestamp_field`"):
        Canonicalizer(default_strategy="most_recent")


# ----------------------------------------------------------------------------
# Config round-trip (config-registry seam; no pickle).
# ----------------------------------------------------------------------------


def test_config_round_trip_in_process() -> None:
    canon = Canonicalizer(
        default_strategy="longest",
        field_strategies={"phone": "most_frequent", "updated": "most_recent"},
        id_field="pk",
        timestamp_field="updated",
    )
    rebuilt = Canonicalizer.from_config(canon.config)
    assert rebuilt.config == canon.config


def test_default_config_shape() -> None:
    assert Canonicalizer().config == {
        "default_strategy": DEFAULT_STRATEGY,
        "field_strategies": {},
        "id_field": "id",
        "timestamp_field": None,
    }


def test_save_load_round_trip(tmp_path: Path) -> None:
    canon = Canonicalizer(default_strategy="most_frequent", field_strategies={"name": "longest"})
    canon.save(tmp_path / "canon")
    reloaded = Canonicalizer.load(tmp_path / "canon")
    records = [{"id": "1", "name": "AB", "v": "x"}, {"id": "2", "name": "ABC", "v": "x"}]
    assert reloaded.canonicalize(records) == canon.canonicalize(records)


def test_load_rejects_incompatible_version(tmp_path: Path) -> None:
    path = tmp_path / "canon"
    Canonicalizer().save(path)
    manifest = path / "canonicalizer.json"
    doc = json.loads(manifest.read_text())
    doc["version"] = "999"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="differs from supported"):
        Canonicalizer.load(path)


def test_registry_resolves_canonicalizer() -> None:
    from langres.core.registry import get_component

    assert get_component("canonicalizer") is Canonicalizer


def test_fresh_process_config_round_trip(tmp_path: Path) -> None:
    """Save here; load + canonicalize in a CLEAN subprocess -> identical golden."""
    canon = Canonicalizer(default_strategy="longest", field_strategies={"phone": "most_frequent"})
    path = tmp_path / "canon"
    canon.save(path)
    records = [
        {"id": "1", "name": "Bob", "phone": "222"},
        {"id": "2", "name": "Robert William", "phone": "222"},
        {"id": "3", "name": "Rob", "phone": "111"},
    ]
    reference = canon.canonicalize(records, entity_id="e0")

    script = (
        "import json, sys\n"
        "from langres.curation.canonicalizer import Canonicalizer\n"
        f"canon = Canonicalizer.load({str(path)!r})\n"
        f"records = {records!r}\n"
        "golden = canon.canonicalize(records, entity_id='e0')\n"
        "sys.stdout.write(json.dumps(golden))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert json.loads(proc.stdout) == reference


# ----------------------------------------------------------------------------
# merge(): the same values, and where each came from
# ----------------------------------------------------------------------------

RULES = ["most_complete", "longest", "most_frequent", "most_recent", "first", "source_priority"]


def random_records(rng: random.Random, n: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"r{i}",
            "ts": rng.choice([None, 1, 2, 3]),
            "name": rng.choice([None, "", "X", "YY", "ZZ"]),
            "phones": rng.choice([None, [], ["1"], ["2"]]),
            "city": rng.choice([None, "Bern"]),
        }
        for i in range(n)
    ]


def test_merge_names_the_source_record_and_the_rule() -> None:
    canon = Canonicalizer(field_strategies={"phone": "most_recent"}, timestamp_field="seen")
    merged = canon.merge(
        {
            "crm-1": {"id": "1", "name": "Ann Lee", "phone": "111", "seen": 1},
            "web-7": {"id": "7", "name": "Ann", "phone": "222", "seen": 2, "fax": None},
        },
        entity_id="e0",
    )
    assert merged.entity_id == "e0"
    assert merged.member_ids == ("crm-1", "web-7")
    assert merged.record == {"id": "e0", "name": "Ann Lee", "phone": "222", "seen": 1, "fax": None}
    phone = merged.provenance["phone"]
    assert (phone.record_id, phone.rule) == ("web-7", "most_recent")
    assert [(c.record_id, c.value) for c in phone.candidates] == [
        ("crm-1", "111"),
        ("web-7", "222"),
    ]
    assert merged.provenance["name"].rule == "most_complete"
    fax = merged.provenance["fax"]
    assert (fax.record_id, fax.candidates) == (None, ())
    assert "id" not in merged.provenance


@pytest.mark.parametrize("rule", RULES)
def test_merge_gives_the_values_of_canonicalize(rule: str) -> None:
    rng = random.Random(0)
    canon = Canonicalizer(default_strategy=rule, timestamp_field="ts")
    for _ in range(300):
        rows = random_records(rng, rng.randint(1, 5))
        by_id = {r["id"]: r for r in rows}
        merged = canon.merge(by_id, entity_id="e0")
        assert merged.record == canon.canonicalize(rows, entity_id="e0")
        assert merged.provenance.keys() == merged.record.keys() - {"id"}
        for field, source in merged.provenance.items():
            if source.record_id is None:
                assert merged.record[field] is None
            else:
                assert by_id[source.record_id][field] == merged.record[field]


def test_a_lone_record_is_copied_and_says_so() -> None:
    merged = Canonicalizer().merge({"r1": {"id": "1", "name": "", "tags": []}}, entity_id="e0")
    assert merged.record == {"id": "e0", "name": "", "tags": []}
    assert {(s.record_id, s.rule) for s in merged.provenance.values()} == {("r1", "only_record")}
    assert merged.provenance["name"].candidates == ()


def test_a_record_without_content_stays_a_member_but_supplies_nothing() -> None:
    canon = Canonicalizer()
    merged = canon.merge({"r1": None, "r2": {"name": "B"}, "r3": None}, entity_id="e0")
    assert merged.member_ids == ("r1", "r2", "r3")
    assert merged.record == {"id": "e0", "name": "B"}
    assert merged.provenance["name"].record_id == "r2"

    empty = canon.merge({"r1": None}, entity_id="e0")
    assert (empty.record, empty.provenance) == ({"id": "e0"}, {})


def test_merge_needs_a_member() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Canonicalizer().merge({}, entity_id="e0")


# ----------------------------------------------------------------------------
# enrich(): adding records one at a time must equal merging them together
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("rule", RULES)
def test_enrich_with_members_equals_one_batch_merge(rule: str) -> None:
    rng = random.Random(1)
    canon = Canonicalizer(default_strategy=rule, timestamp_field="ts")
    for _ in range(200):
        rows = random_records(rng, rng.randint(2, 6))
        golden = canon.canonicalize(rows[:1], entity_id="e0")
        for i, row in enumerate(rows[1:], start=1):
            golden = canon.enrich(golden, row, members=rows[:i])
        assert golden == canon.canonicalize(rows, entity_id="e0")


@pytest.mark.parametrize("rule", RULES)
def test_enrich_without_members_is_right_or_warns(rule: str) -> None:
    """The known limit of folding: it never gives a different answer silently."""
    rng = random.Random(2)
    canon = Canonicalizer(default_strategy=rule, timestamp_field="ts")
    wrong = 0
    for _ in range(500):
        rows = random_records(rng, rng.randint(3, 5))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            golden = canon.enrich(canon.canonicalize(rows[:-1]), rows[-1])
        if golden != canon.canonicalize(rows):
            wrong += 1
            assert caught
    assert (wrong > 0) == (rule in ("most_complete", "most_frequent", "most_recent"))


def test_enrich_warning_names_fields_but_no_values() -> None:
    golden = {"id": "e0", "name": "Ann Lee", "city": "Bern", "zip": "3000"}
    mention = {"id": "9", "name": "Bob", "city": "Bern", "zip": None, "phone": "1"}
    with pytest.warns(UserWarning, match=r"\['name'\].*members=") as caught:
        Canonicalizer().enrich(golden, mention)
    assert "Bob" not in str(caught[0].message)
    assert caught[0].filename == __file__


def test_enrich_keeps_the_golden_id_and_refuses_empty_members() -> None:
    canon = Canonicalizer()
    golden = {"id": "e0", "name": "Ann"}
    mention = {"id": "2", "name": "Ann", "city": "Bern"}
    member = {"id": "1", "name": "Ann"}
    assert canon.enrich(golden, mention, members=[member])["id"] == "e0"
    assert canon.enrich(golden, mention, members=[member], entity_id="e7")["id"] == "e7"
    with pytest.raises(ValueError, match="members"):
        canon.enrich(golden, mention, members=[])


def test_no_record_is_named_as_the_source_of_none() -> None:
    merged = Canonicalizer().merge({"r1": {"id": "r1", "name": "A", "phone": None}}, entity_id="e0")
    assert merged.provenance["name"].record_id == "r1"
    assert merged.record["phone"] is None
    assert merged.provenance["phone"].record_id is None


def test_enrich_accepts_values_whose_keys_cannot_be_sorted() -> None:
    golden = {"id": "e0", "meta": {1: "one", "two": 2}}
    with pytest.warns(UserWarning, match="meta"):
        result = Canonicalizer().enrich(golden, {"id": "r2", "meta": {"three": 3}})
    assert result == golden
