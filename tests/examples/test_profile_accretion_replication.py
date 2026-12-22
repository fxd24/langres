"""Tests for the profile-accretion reproduction. All records and scores are invented."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from examples.research import profile_accretion_replication as replication
from examples.research.profile_accretion_replication import (
    EXPECTED,
    AlwaysNew,
    Check,
    ReplayLinker,
    ReplicationError,
    StringLinker,
    View,
    accretion_metrics,
    check_prompts,
    estimate_cost,
    fetch,
    render_report,
    replay_view,
    source_constants,
    unexpected,
)
from langres.data.profile_accretion import StreamBlock, StreamRecord, render_user_prompt

NAME = "data/derived/e2e.csv"


# --- Download ---------------------------------------------------------------------


def test_fetch_stops_after_three_failed_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fail(url: str, timeout: float) -> None:
        calls.append(url)
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(ReplicationError, match="3 attempts"):
        fetch(tmp_path, NAME)
    assert len(calls) == 3


def test_fetch_keeps_nothing_on_a_checksum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def altered(url: str, timeout: float) -> io.BytesIO:
        calls.append(url)
        return io.BytesIO(b"altered")

    monkeypatch.setattr("urllib.request.urlopen", altered)
    with pytest.raises(ReplicationError) as error:
        fetch(tmp_path, NAME)
    assert replication.FILES[NAME] in str(error.value)
    assert replication._sha256(b"altered") in str(error.value)
    assert len(calls) == 1
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_fetch_checks_the_cached_copy_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(replication.FILES, NAME, replication._sha256(b"good"))
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: io.BytesIO(b"good"))
    path = fetch(tmp_path, NAME)
    assert path.read_bytes() == b"good"
    path.write_bytes(b"edited")
    with pytest.raises(ReplicationError, match="checksum mismatch"):
        fetch(tmp_path, NAME)


# --- Replay -----------------------------------------------------------------------


def _row(i: int, cluster: int, scores: dict[int, float], best: float) -> dict[str, Any]:
    """An archived decision; every invented entity has one member before it is joined."""
    return {
        "block": "b",
        "i": i,
        "siren": "1",
        "cluster": cluster,
        "joined": best > 0.5,
        "size_before": int(best > 0.5),
        "p_best": best,
        "n_cand": len(scores),
        "cand_scores": {str(k): v for k, v in scores.items()},
    }


def _replay(third: dict[str, Any], text: str = "Acme Works | Oz") -> tuple[int, Check]:
    """Two entities with the same name exist; ``third`` is the decision under test."""
    check = Check("online decisions")
    linker = ReplayLinker([_row(0, 0, {}, 0.0), _row(1, 1, {0: 0.1}, 0.1), third], "m", check)
    linker("Acme Works | Oz")
    linker("Acme Works | Ur")
    check.counts.clear()
    return linker(text), check


def test_replay_joins_the_best_scoring_candidate() -> None:
    chosen, check = _replay(_row(2, 0, {1: 0.2, 0: 0.9}, 0.90001))
    assert chosen == 0 and check.counts == {"verified": 1}


def test_replay_marks_rounded_ties_as_ambiguous_and_follows_the_archive() -> None:
    chosen, check = _replay(_row(2, 0, {1: 0.9, 0: 0.9}, 0.90001))
    assert chosen == 0 and check.counts == {"ambiguous": 1}


@pytest.mark.parametrize(("best", "cluster"), [(0.5, 2), (0.50001, 0)])
def test_replay_joins_strictly_above_one_half_of_the_unrounded_score(
    best: float, cluster: int
) -> None:
    chosen, check = _replay(_row(2, cluster, {1: 0.2, 0: 0.5}, best))
    assert chosen == cluster and check.counts == {"verified": 1}


@pytest.mark.parametrize(
    "row",
    [
        _row(2, 0, {0: 0.9}, 0.9),  # a candidate has no archived score
        _row(2, 0, {1: 0.2, 0: 0.9}, 0.8),  # the best score was altered
        _row(2, 1, {1: 0.2, 0: 0.9}, 0.9),  # the archive chose a lower score
    ],
)
def test_replay_reports_inconsistent_rows_without_record_text(row: dict[str, Any]) -> None:
    _, check = _replay(row)
    assert check.counts == {"mismatch": 1}
    assert "record 2" in check.mismatches[0] and "Acme" not in check.mismatches[0]


@pytest.mark.parametrize("change", [{"joined": False}, {"size_before": 2}, {"n_cand": 1}])
def test_replay_compares_the_archived_state_of_each_decision(change: dict[str, Any]) -> None:
    _, check = _replay({**_row(2, 0, {1: 0.2, 0: 0.9}, 0.9), **change})
    assert check.counts == {"mismatch": 1}


def test_replay_ignores_entities_with_dissimilar_names() -> None:
    chosen, check = _replay(_row(2, 2, {}, 0.0), text="Zyx | Oz")
    assert chosen == 2 and check.counts == {"verified": 1}


def test_replay_view_rejects_missing_and_unknown_rows() -> None:
    block = StreamBlock(name="b", records=(StreamRecord(text="Acme | Oz", entity="1"),))
    check = Check("online decisions")
    score, sizes = replay_view([block], [_row(0, 0, {}, 0.0)], "m", check)
    assert score.clusters == 1 and sizes == []
    with pytest.raises(ReplicationError, match="do not match"):
        replay_view([block], [], "m", check)
    with pytest.raises(ReplicationError, match="unknown blocks"):
        replay_view(
            [block], [_row(0, 0, {}, 0.0), {**_row(0, 0, {}, 0.0), "block": "x"}], "m", check
        )


# --- Prompts, controlled profiles, status counts ------------------------------------


def test_prompt_mismatch_shows_the_row_and_hashes_only() -> None:
    items = [
        {
            "siren": "1",
            "members": ["Acme | Oz", "Acme SA | Oz"],
            "queries": {"pos": {"text": "ACME | Oz"}},
        }
    ]
    good = {
        "kind": "set",
        "siren": "1",
        "q": "pos",
        "k": 2,
        "members": [],
        "query": "",
        "prompt": render_user_prompt(["Acme | Oz", "Acme SA | Oz"], "ACME | Oz"),
    }
    check = Check("user prompts")
    check_prompts(items, [good, {**good, "prompt": good["prompt"] + " "}], check)
    assert check.counts == {"verified": 1, "mismatch": 1}
    assert (
        check.mismatches[0].startswith("prompt row 1: ")
        and "cme" not in check.mismatches[0].lower()
    )


def test_source_constants_reads_literals_without_running_the_file() -> None:
    source = 'import missing_module\nSYS = ("a" "b")\nMAXM = 16\nX = missing_module.y\n'
    assert source_constants(source) == {"SYS": "ab", "MAXM": 16}


def _trials() -> list[dict[str, Any]]:
    return [
        {"siren": str(n), "q": q, "kind": "set", "x": 2, "p_yes": p}
        for n in range(266)
        for q, p in (("pos", 0.9), ("negA", 0.5), ("negB", 0.6 if n < 133 else 0.1))
    ]


def test_accretion_metrics_counts_each_trial_with_a_strict_threshold() -> None:
    metrics = accretion_metrics(_trials(), 2)
    assert metrics == {"fmr": 0.25, "recall": 1.0, "auc": 1.0}


def test_accretion_metrics_rejects_missing_and_repeated_trials() -> None:
    trials = _trials()
    for broken in (trials[:-1], [*trials[:-1], trials[0]]):
        with pytest.raises(ReplicationError, match="798 distinct trials"):
            accretion_metrics(broken, 2)


def _results(checks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "source_commit": "0" * 40,
        "blocks": 0,
        "records": 0,
        "checks": checks,
        "baselines": [],
        "cost_estimate": [],
        "prices_per_1m_input": {"a/b": 1.0},
    }


def _expected_checks() -> list[dict[str, Any]]:
    checks = []
    for name, counts in EXPECTED.items():
        check = Check(name)
        check.counts.update(counts)
        checks.append(check.as_dict())
    return checks


@pytest.mark.parametrize("failure", ["none", "all skipped", "changed count", "missing check"])
def test_exit_status_needs_the_exact_expected_counts(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checks = _expected_checks()
    if failure == "all skipped":
        for check in checks:
            check.update(skipped=check["verified"] + check["skipped"], verified=0)
    elif failure == "changed count":
        checks[0].update(verified=checks[0]["verified"] - 1, ambiguous=checks[0]["ambiguous"] + 1)
    elif failure == "missing check":
        checks.pop()
    monkeypatch.setattr(replication, "run", lambda cache_dir: _results(checks))
    status = replication.main(["--results-dir", str(tmp_path)])
    assert status == (0 if failure == "none" else 1)


def test_an_unavailable_archive_exits_non_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(cache_dir: Path) -> None:
        raise ReplicationError("offline")

    monkeypatch.setattr(replication, "run", fail)
    assert replication.main(["--results-dir", str(tmp_path)]) == 1
    assert list(tmp_path.iterdir()) == []


# --- Baselines and cost ---------------------------------------------------------------


def test_always_new_never_links() -> None:
    linker = AlwaysNew()
    assert [linker("Acme | Oz") for _ in range(3)] == [0, 1, 2]


@pytest.mark.parametrize("view", replication.VIEWS)
def test_views_agree_when_only_founders_are_searchable(view: View) -> None:
    linker = StringLinker(view, "founders")
    texts = ["Acme Works | Oz 1", "Acme Works | Oz 1", "Zyx | Ur 9", "Acme Work | Oz 1"]
    assert [linker(text) for text in texts] == [0, 0, 1, 0]
    assert [len(members) for members in linker.clusters] == [1, 1]


def test_later_members_are_found_only_by_pairmax_and_profile() -> None:
    # The third record matches the second one, not the founder.
    texts = ["abcdefgh | Ozburg", "abcdefgh | Qqqqqqqqqqqq", "abcdefgh | Qqqqqqqqqqqq"]
    member = [("anchor", 0.0), ("pairmax", 1.0), ("profile", 1.0)]
    for view, location_similarity in member:
        linker = StringLinker(view, "all")  # type: ignore[arg-type]
        linker.clusters.append([_supplier(texts[0]), _supplier(texts[1])])
        score = linker._score(linker.clusters[0], _supplier(texts[2]))
        assert score == pytest.approx((1.0 + location_similarity) / 2, abs=0.1)


def test_profile_combines_fields_from_different_members() -> None:
    members = [_supplier("abcdefgh | Ozburg"), _supplier("zzzzzzzz | Qqqqqq")]
    record = _supplier("abcdefgh | Qqqqqq")
    assert StringLinker("profile", "all")._score(members, record) == 1.0
    assert StringLinker("pairmax", "all")._score(members, record) < 1.0


def test_string_linker_gives_ties_to_the_earliest_entity() -> None:
    linker = StringLinker("anchor", "all")
    linker.clusters += [[_supplier("Acme | Oz")], [_supplier("Acme | Oz")]]
    assert linker("Acme | Oz") == 0


def _supplier(text: str) -> replication.SupplierText:
    name, _, location = text.partition(" | ")
    return replication.SupplierText(name=name, location=location)


def test_cost_estimate_prices_views_by_what_they_show() -> None:
    sizes = {"anchor": [[1, 30]], "pairmax": [[1, 30]], "profile": [[1, 3]]}
    rows = estimate_cost(sizes, {1: 100.0, 2: 110.0, 4: 130.0, 8: 170.0, 16: 250.0})
    assert [(row["view"], row["calls"], row["input_tokens"]) for row in rows] == [
        ("anchor", 2, 200),
        ("pairmax", 17, 1700),
        ("profile", 2, 220),
        ("golden record", 2, 200),
    ]


# --- The committed results ------------------------------------------------------------


def test_committed_report_is_generated_from_passing_results() -> None:
    folder = Path(replication.__file__).parent / "results" / "profile_accretion"
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    assert unexpected(results["checks"]) == []
    assert (folder / "report.md").read_text(encoding="utf-8") == render_report(results)
