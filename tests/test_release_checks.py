"""Proof that each release check can fail (`tools/release_checks.py`).

A check nobody has seen fail is a hypothesis. Everything here runs without
GitHub or PyPI uploads: `gh` is replaced by canned answers, and the install
checks use a wheel and sdist built from this tree.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import doc_snippets
import pytest
import release_checks
import yaml
from release_checks import CouldNotCheck, Defect

REPO_ROOT = doc_snippets.REPO_ROOT
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
SHA = "a" * 40


# --- tag -------------------------------------------------------------------


@pytest.mark.parametrize("version", ["0.4.0", "0.4.0rc1"])
def test_a_version_tag_names_its_version(version: str) -> None:
    assert release_checks.version_from_ref(f"refs/tags/v{version}") == version


@pytest.mark.parametrize("ref", ["refs/heads/main", "refs/tags/latest", "refs/heads/v0.4.0", ""])
def test_anything_but_a_version_tag_is_refused(ref: str) -> None:
    with pytest.raises(Defect, match="needs a version tag"):
        release_checks.version_from_ref(ref)


# --- test-full on the exact commit -----------------------------------------


def _fake_gh(runs: list[dict[str, Any]], jobs: dict[int, list[dict[str, str]]]) -> Any:
    def gh(path: str) -> Any:
        if "/workflows/" in path:
            return {"workflow_runs": runs}
        return {"jobs": jobs[int(path.split("/runs/")[1].split("/")[0])]}

    return gh


def _run(run_id: int, *, event: str = "push", sha: str = SHA) -> dict[str, Any]:
    return {"id": run_id, "event": event, "head_sha": sha}


def _job(conclusion: str | None, name: str = "test-full (3.13)") -> dict[str, Any]:
    return {"name": name, "conclusion": conclusion}


def test_a_green_test_full_on_the_commit_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = {1: [_job("failure")], 2: [_job("success"), _job("failure", "docs-clean-install")]}
    monkeypatch.setattr(release_checks, "_gh", _fake_gh([_run(1), _run(2)], jobs))
    release_checks.require_test_full("o/r", SHA)


@pytest.mark.parametrize(
    ("runs", "jobs"),
    [
        pytest.param([], {}, id="never ran"),
        pytest.param([_run(1, sha="b" * 40)], {1: [_job("success")]}, id="another commit"),
        pytest.param([_run(1, event="pull_request")], {1: [_job("success")]}, id="pull request"),
        pytest.param([_run(1)], {1: [_job("failure")]}, id="failed"),
        pytest.param([_run(1)], {1: [_job("cancelled")]}, id="cancelled"),
        pytest.param([_run(1)], {1: [_job(None)]}, id="still running"),
        pytest.param([_run(1)], {1: [_job("success", "test")]}, id="only other jobs ran"),
        pytest.param(
            [_run(2), _run(1)], {1: [_job("success")], 2: [_job("failure")]}, id="newest failed"
        ),
    ],
)
def test_without_a_green_test_full_publishing_is_refused(
    runs: list[dict[str, Any]],
    jobs: dict[int, list[dict[str, str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(release_checks, "_gh", _fake_gh(runs, jobs))
    with pytest.raises(Defect, match="test-full"):
        release_checks.require_test_full("o/r", SHA)


# --- the uploaded files are the built files ----------------------------------


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    directory = tmp_path / "dist"
    directory.mkdir()
    (directory / "langres-0.4.0-py3-none-any.whl").write_bytes(b"wheel")
    (directory / "langres-0.4.0.tar.gz").write_bytes(b"sdist")
    return directory


def test_unchanged_files_pass(dist: Path) -> None:
    release_checks.check_hashes(dist, release_checks.record_hashes(dist))


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param(lambda d: (d / "langres-0.4.0.tar.gz").write_bytes(b"x"), id="changed"),
        pytest.param(lambda d: (d / "langres-0.4.0.tar.gz").unlink(), id="missing"),
        pytest.param(lambda d: (d / "extra-1.0.tar.gz").write_bytes(b"x"), id="added"),
    ],
)
def test_a_changed_file_stops_the_upload(
    dist: Path, tamper: Callable[[Path], Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXPECTED_HASHES", json.dumps(release_checks.record_hashes(dist)))
    tamper(dist)
    assert release_checks.main(["check-hashes", str(dist)]) == release_checks.EXIT_DEFECT


def test_an_empty_hash_record_does_not_pass(tmp_path: Path) -> None:
    with pytest.raises(Defect):
        release_checks.check_hashes(tmp_path, {})


def test_a_second_wheel_is_refused(dist: Path) -> None:
    (dist / "langres-0.3.0-py3-none-any.whl").write_bytes(b"old")
    with pytest.raises(Defect, match="expected one wheel"):
        release_checks.record_hashes(dist)


# --- installing the real wheel and sdist ---------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("release") / "dist"
    subprocess.run(
        ["uv", "build", "--out-dir", str(out)], cwd=REPO_ROOT, check=True, capture_output=True
    )
    return out


def _current_version(built: Path) -> str:
    return next(built.glob("*.whl")).name.split("-")[1]


def _docs(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    snippet = doc_snippets.Snippet("README.md", 1, "python", code, None)
    monkeypatch.setattr(doc_snippets, "collect", lambda: [snippet])


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_verify_install_accepts_a_good_build_and_rejects_bad_ones(
    kind: str, built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _docs(monkeypatch, "import langres\n")
    version = _current_version(built)
    release_checks.verify_install(kind, built, version, tmp_path)

    python = tmp_path / "venv" / "bin" / "python"
    with pytest.raises(Defect, match="package metadata says"):
        release_checks.check_identity(python, "9.9.9")

    _docs(monkeypatch, "from langres import no_such_name\n")
    with pytest.raises(Defect, match="no_such_name"):
        release_checks.check_docs(python)


def test_a_docs_check_that_cannot_run_is_not_a_defect(tmp_path: Path) -> None:
    """An environment without langres is not a clean install, so nothing was tested."""
    python = release_checks._create_venv(tmp_path)
    with pytest.raises(CouldNotCheck, match="NOT clean"):
        release_checks.check_docs(python)


def test_a_command_that_reports_another_version_is_a_defect(tmp_path: Path) -> None:
    """The 0.3.0 defect: right metadata, but `langres --version` said 0.2.0."""
    for name, says in (("python", "0.3.0"), ("langres", "langres 0.2.0")):
        script = tmp_path / name
        script.write_text(f"#!/bin/sh\necho '{says}'\n")
        script.chmod(0o755)
    with pytest.raises(Defect, match="langres --version says 'langres 0.2.0'"):
        release_checks.check_identity(tmp_path / "python", "0.3.0")


def test_a_package_without_the_langres_command_is_a_defect(tmp_path: Path) -> None:
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\necho 0.4.0\n")
    python.chmod(0o755)
    with pytest.raises(Defect, match="langres --version could not be run"):
        release_checks.check_identity(python, "0.4.0")


@pytest.mark.parametrize(
    ("docs_error", "reported"),
    [(Defect("example fails"), "example fails"), (CouldNotCheck("not clean"), "wrong version")],
)
def test_a_wrong_version_does_not_hide_the_docs_result(
    docs_error: Exception, reported: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(error: Exception) -> None:
        raise error

    monkeypatch.setattr(release_checks, "check_identity", lambda *a: fail(Defect("wrong version")))
    monkeypatch.setattr(release_checks, "check_docs", lambda *a: fail(docs_error))
    with pytest.raises(Defect, match="wrong version") as caught:
        release_checks.check_installed(Path("python"), "0.3.0")
    assert reported in str(caught.value)


# --- PyPI: a defect, or could not check? ------------------------------------------


def _uv_fails(monkeypatch: pytest.MonkeyPatch, stderr: str) -> None:
    result = subprocess.CompletedProcess([], 1, stdout="", stderr=stderr)
    monkeypatch.setattr(release_checks.subprocess, "run", lambda *a, **k: result)


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        # Real messages, recorded 2026-12-22: uv 0.13.5, then 0.11.32 (CI's pin).
        (
            "error: No solution found when resolving dependencies\n  cause: Because there is no "
            "version of langres==9.9.9 and you require langres==9.9.9, we can conclude that",
            CouldNotCheck,
        ),
        (
            "error: Request failed after 3 retries in 12.8s\n  cause: Failed to fetch: "
            "https://pypi.org/simple/langres/",
            CouldNotCheck,
        ),
        (
            "error: No solution found when resolving dependencies\n  cause: Because "
            "langres>=0.3.0 depends on numpy>=2.4.6 and you require numpy<2, we can conclude",
            Defect,
        ),
        (
            "  × No solution found when resolving dependencies:\n  ╰─▶ Because there is no version "
            "of langres==9.9.9 and you require langres==9.9.9, we can conclude that",
            CouldNotCheck,
        ),
        (
            "error: Failed to download and build `langres==1.0`\n  cause: `src` does not appear "
            "to be a Python project",
            Defect,
        ),
        (
            "error: Failed to download and build `langres==1.0`\n  cause: Failed to fetch: "
            "https://pypi.org/simple/hatchling/",
            CouldNotCheck,
        ),
        ("error: Failed to download `numpy==2.4.6`\n  cause: connection reset", CouldNotCheck),
        # Refused index access. The hints are uv's own templates, filled in by hand.
        (
            "error: No solution found when resolving dependencies\n  cause: Because numpy was not "
            "found in the package registry\nhint: An index URL (https://pypi.org/simple) could not "
            "be queried due to a lack of valid authentication credentials (403 Forbidden)",
            CouldNotCheck,
        ),
        (
            "error: No solution found when resolving dependencies\n  cause: Because numpy was not "
            "found in the package registry\nhint: An index (https://pypi.org/simple) returned a "
            "403 Forbidden error. Check that the index URL is correct",
            CouldNotCheck,
        ),
        ("error: Could not acquire lock", CouldNotCheck),
    ],
)
def test_install_failures_are_sorted(
    stderr: str, expected: type[Exception], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _uv_fails(monkeypatch, stderr)
    with pytest.raises(expected):
        release_checks._install(tmp_path / "python", "langres==9.9.9", options=[], cwd=tmp_path)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Fake time; `clock[0]` is the seconds slept so far."""
    now = [0.0]
    monkeypatch.setattr(release_checks.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        release_checks.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds)
    )
    return now


def test_index_delay_is_waited_out(clock: list[float]) -> None:
    def listed_after_five_minutes() -> str:
        if clock[0] < 300:
            raise CouldNotCheck("not listed")
        return "ok"

    assert release_checks._retry(listed_after_five_minutes) == "ok"


def test_waiting_stops_after_fifteen_minutes(clock: list[float]) -> None:
    def never() -> None:
        raise CouldNotCheck("not listed")

    with pytest.raises(CouldNotCheck):
        release_checks._retry(never)
    assert clock[0] == 15 * 60


def test_a_defect_is_not_retried(clock: list[float]) -> None:
    def broken() -> None:
        raise Defect("broken")

    with pytest.raises(Defect):
        release_checks._retry(broken)
    assert clock[0] == 0


def test_pypi_install_names_the_version_and_escapes_exclude_newer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, list[str], Path]] = []
    monkeypatch.setattr(release_checks, "_create_venv", lambda workdir: workdir / "python")
    monkeypatch.setattr(
        release_checks,
        "_install",
        lambda python, requirement, *, options, cwd: calls.append((requirement, options, cwd)),
    )
    monkeypatch.setattr(release_checks, "check_installed", lambda *a: None)

    release_checks.check_pypi("0.4.0rc1", tmp_path)

    ((requirement, options, cwd),) = calls
    assert requirement == "langres==0.4.0rc1"
    assert "--no-config" in options
    assert cwd == tmp_path


@pytest.mark.parametrize(
    ("error", "code", "outcome"),
    [
        (Defect("bad\nrelease"), release_checks.EXIT_DEFECT, "defect"),
        (CouldNotCheck("offline"), release_checks.EXIT_COULD_NOT_CHECK, "could-not-check"),
    ],
)
def test_the_two_outcomes_are_reported_differently(
    error: Exception, code: int, outcome: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The weekly workflow opens an issue only for the outcome `defect`."""

    def fail(*args: object) -> None:
        raise error

    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_REF", "refs/tags/v0.4.0")
    monkeypatch.setattr(release_checks, "check_pypi", fail)

    assert release_checks.main(["check-pypi"]) == code
    name, value, _ = output.read_text().split("\n", 2)
    assert name.startswith("outcome<<")
    assert value == outcome


# --- the one issue --------------------------------------------------------------


@pytest.mark.parametrize(
    ("author", "marker", "method"),
    [
        ("github-actions[bot]", True, "PATCH"),
        ("github-actions[bot]", False, "POST"),
        ("someone-else", True, "POST"),
    ],
)
def test_an_open_issue_is_updated_not_duplicated(
    author: str, marker: bool, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = release_checks._ISSUE_MARKER if marker else None
    writes: list[tuple[tuple[str, ...], str]] = []

    def gh(*args: str, stdin: str | None = None) -> Any:
        if stdin is None:
            return [[{"number": 7, "user": {"login": author}, "body": body}], []]
        writes.append((args, stdin))
        return {"html_url": "https://example.invalid/7"}

    monkeypatch.setattr(release_checks, "_gh", gh)
    release_checks.report_issue("o/r", "FAIL README.md:1", "https://example.invalid/run")

    ((args, payload),) = writes
    assert args[1] == method
    assert args[2] == ("repos/o/r/issues/7" if method == "PATCH" else "repos/o/r/issues")
    issue = json.loads(payload)
    assert "FAIL README.md:1" in issue["body"]
    # A wrong version is reported here too, so the fixed text must not blame the docs.
    fixed_text = issue["title"] + issue["body"].replace(release_checks._ISSUE_MARKER, "")
    assert "docs" not in fixed_text.lower()


# --- workflow wiring ---------------------------------------------------------------


def _jobs(workflow: str) -> dict[str, Any]:
    jobs: dict[str, Any] = yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"]
    return jobs


def _commands(job: dict[str, Any]) -> list[str]:
    return [step["run"] for step in job["steps"] if "run" in step]


def test_only_the_publish_job_can_upload_and_it_never_runs_the_package() -> None:
    jobs = _jobs("publish.yml")
    assert [n for n, job in jobs.items() if "id-token" in job["permissions"]] == ["publish"]
    assert jobs["publish"]["permissions"] == {
        "id-token": "write",
        "contents": "read",
        "actions": "read",
    }
    # The gate runs again here: a re-run or a late approval can reach this job
    # long after `build` saw a green test-full.
    assert _commands(jobs["publish"]) == [
        "python tools/release_checks.py check-hashes dist",
        "python tools/release_checks.py gate",
        "uv publish dist/*.whl dist/*.tar.gz",
    ]
    (gate,) = [s for s in jobs["publish"]["steps"] if s.get("run", "").endswith(" gate")]
    assert "GH_TOKEN" in gate["env"]


def test_nothing_is_published_before_the_gate_and_both_installs() -> None:
    jobs = _jobs("publish.yml")
    assert "python tools/release_checks.py gate" in _commands(jobs["build"])
    assert jobs["publish"]["needs"] == ["build", "verify"]
    assert jobs["verify"]["strategy"]["matrix"]["kind"] == ["wheel", "sdist"]
    # `if:` or `continue-on-error` could let a job start after a failed one.
    for job in jobs.values():
        assert "if" not in job
        assert "continue-on-error" not in job
        assert all("continue-on-error" not in step for step in job["steps"])


def test_only_the_job_that_runs_no_package_code_can_write_issues() -> None:
    jobs = _jobs("pypi-docs.yml")
    assert jobs["report"]["permissions"]["issues"] == "write"
    assert _commands(jobs["report"]) == ["python tools/release_checks.py report-issue"]
    assert "permissions" not in jobs["check"], "inherits the workflow's contents: read"


def test_make_publish_does_not_upload() -> None:
    env = {"PATH": os.environ["PATH"]}
    dry_run = subprocess.run(
        ["make", "-n", "publish"], cwd=REPO_ROOT, capture_output=True, text=True, env=env
    )
    assert "publish.yml" in dry_run.stdout
    assert "uv publish" not in dry_run.stdout
