"""Release checks: is this the version, the commit and the files we meant to publish?

`.github/workflows/publish.yml` and `.github/workflows/pypi-docs.yml` call this
file; the YAML only wires jobs and permissions together. Standard library only,
because the job that may upload to PyPI runs `check-hashes` and must not install
anything first.

    python tools/release_checks.py gate                    # tag + green test-full
    python tools/release_checks.py record-hashes dist      # after the one build
    python tools/release_checks.py check-hashes dist       # against $EXPECTED_HASHES
    python tools/release_checks.py verify-install wheel dist
    python tools/release_checks.py check-pypi [--latest]   # what users really get
    python tools/release_checks.py report-issue            # weekly check only

**Two kinds of red.** :class:`Defect` (exit 3) means the thing under test is
wrong. :class:`CouldNotCheck` (exit 4) means a network, an index or a tool got in
the way, so nothing is known about the release. Neither is ever green, but only
a defect is a reason to consider yanking, which is always a manual decision. A
crash of this script exits 1 and is deliberately neither.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import doc_snippets

EXIT_DEFECT = 3
EXIT_COULD_NOT_CHECK = 4

#: PyPI's index can lag an upload by several minutes.
INDEX_WAIT_SECONDS = 15 * 60
RETRY_DELAY_SECONDS = 30

_TAG_REF_RE = re.compile(r"refs/tags/v(?P<version>\d[0-9A-Za-z.]*)")
#: The last alternative is uv's hint that an index refused access (401/403). It
#: follows "No solution found", which on its own would mean a defect.
_NETWORK_ERROR_RE = re.compile(
    r"Failed to fetch|Failed to download(?! and build)|Request failed|error sending request"
    r"|An index (URL )?\(.*?\) (could not be queried|returned a )"
)
_DEFECT_RE = re.compile(r"No solution found|Failed to (download and )?build")
#: uv's wording when the index does not list the version (yet).
_NOT_LISTED_RE = re.compile(r"no versions? of langres\b|\blangres was not found")

_ISSUE_MARKER = "<!-- pypi-docs-check -->"
_ISSUE_TITLE = "The weekly check of the latest PyPI release fails"
_ISSUE_AUTHOR = "github-actions[bot]"


class Defect(Exception):
    """The release, or the documentation tested against it, is wrong."""


class CouldNotCheck(Exception):
    """The check did not reach a verdict. Says nothing about the release."""


def version_from_ref(ref: str) -> str:
    """The version a tag names (`refs/tags/v0.4.0rc1` -> `0.4.0rc1`)."""
    match = _TAG_REF_RE.fullmatch(ref)
    if match is None:
        raise Defect(
            f"publishing needs a version tag such as v0.4.0 or v0.4.0rc1, but this run is on "
            f"{ref!r}. For a manual run, choose the tag under 'Use workflow from'."
        )
    return match["version"]


def _gh(*args: str, stdin: str | None = None) -> Any:
    """Call `gh api` and return the parsed JSON."""
    proc = subprocess.run(["gh", "api", *args], input=stdin, capture_output=True, text=True)
    if proc.returncode != 0:
        raise CouldNotCheck(f"GitHub API call failed: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def require_test_full(repo: str, sha: str) -> None:
    """Require the newest `test-full` run on exactly ``sha`` to have succeeded.

    Pull request runs are ignored: `test-full` is skipped there, and a fork's
    pull request can change the workflow that reports it. The job is checked, not
    the run, because a run can be green while `test-full` never ran.
    """
    runs = _gh(f"repos/{repo}/actions/workflows/test.yml/runs?head_sha={sha}&per_page=100")
    eligible = [
        run
        for run in runs["workflow_runs"]
        if run["head_sha"] == sha and run["event"] in ("push", "workflow_dispatch")
    ]
    advice = "Run the Test workflow on this tag, wait for it to pass, then run this one again."
    if not eligible:
        raise Defect(f"test-full has never run on {sha}. {advice}")
    newest = max(eligible, key=lambda run: run["id"])
    jobs = _gh(f"repos/{repo}/actions/runs/{newest['id']}/jobs?per_page=100")["jobs"]
    # The matrix names the job "test-full (3.13)".
    results = [j["conclusion"] for j in jobs if j["name"].split(" ")[0] == "test-full"]
    if not results or any(result != "success" for result in results):
        raise Defect(f"test-full is not green on {sha} (run {newest['id']}: {results}). {advice}")


def _hashes(files: list[Path]) -> dict[str, str]:
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}


def record_hashes(dist: Path) -> dict[str, str]:
    """Hash the one wheel and the one sdist in ``dist``."""
    wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise Defect(f"expected one wheel and one sdist in {dist}, found {wheels + sdists}")
    return _hashes(wheels + sdists)


def check_hashes(dist: Path, expected: dict[str, str]) -> None:
    """Require ``dist`` to hold exactly the recorded files, unchanged."""
    actual = _hashes(sorted(dist.iterdir()))
    if not expected or actual != expected:
        raise Defect(f"files differ from the build.\nexpected: {expected}\nactual:   {actual}")


def _create_venv(workdir: Path) -> Path:
    """A new empty environment outside the repo; returns its interpreter."""
    venv = workdir / "venv"
    proc = subprocess.run(
        ["uv", "venv", "--no-config", "--python", sys.executable, str(venv)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise CouldNotCheck(f"could not create an environment:\n{proc.stderr}")
    return venv / "bin" / "python"


def _install(python: Path, requirement: str, *, options: list[str], cwd: Path) -> None:
    """Install ``requirement``, sorting a failure into defect or could-not-check."""
    proc = subprocess.run(
        ["uv", "pip", "install", "--python", str(python), *options, requirement],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={**os.environ, "UV_NO_WRAP": "1"},
    )
    if proc.returncode == 0:
        return
    message = f"installing {requirement} failed:\n{proc.stderr.strip()}"
    if _NETWORK_ERROR_RE.search(proc.stderr) or _NOT_LISTED_RE.search(proc.stderr):
        raise CouldNotCheck(message)
    if _DEFECT_RE.search(proc.stderr):
        raise Defect(message)
    raise CouldNotCheck(message)


def check_identity(python: Path, version: str) -> None:
    """Package metadata and `langres --version` must both say ``version``.

    0.3.0 on PyPI reports itself as 0.2.0; this is the check that would have
    stopped it. Importing the package here also makes a broken import a defect.
    """
    probe = "import langres, importlib.metadata as m; print(m.version('langres'))"
    for source, command, expected in (
        ("package metadata", [str(python), "-c", probe], version),
        ("langres --version", [str(python.parent / "langres"), "--version"], f"langres {version}"),
    ):
        try:
            proc = subprocess.run(
                command,
                cwd=python.parent,
                capture_output=True,
                text=True,
                env=doc_snippets._snippet_env(python),
            )
        except OSError as error:  # e.g. the package installs no `langres` command
            raise Defect(f"{source} could not be run: {error}") from error
        if proc.returncode != 0:
            raise Defect(f"{source} could not be read:\n{proc.stderr.strip()}")
        if proc.stdout.strip() != expected:
            raise Defect(f"{source} says {proc.stdout.strip()!r}, expected {expected!r}")


def check_docs(python: Path) -> None:
    """Run this checkout's user-facing docs against the installed package."""
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            code = doc_snippets.main(["--interpreter", str(python)])
    except doc_snippets.DirectiveError as error:
        raise CouldNotCheck(f"the docs check could not run: {error}") from error
    if code != 0:
        raise Defect(f"documented examples fail:\n{output.getvalue()}")
    sys.stdout.write(output.getvalue())


def check_installed(python: Path, version: str) -> None:
    """Check identity and docs, reporting every defect rather than the first."""
    defects: list[str] = []
    checks: list[Callable[[], None]] = [
        lambda: check_identity(python, version),
        lambda: check_docs(python),
    ]
    for check in checks:
        try:
            check()
        except Defect as error:
            defects.append(str(error))
        except CouldNotCheck:
            # A package that cannot be imported also stops the docs check.
            if not defects:
                raise
    if defects:
        raise Defect("\n\n".join(defects))


def verify_install(kind: str, dist: Path, version: str, workdir: Path) -> None:
    """Install the built wheel or sdist on its own, then check identity and docs."""
    (artifact,) = dist.glob("*.whl" if kind == "wheel" else "*.tar.gz")
    python = _create_venv(workdir)
    # cwd is the repo, so the 7-day `exclude-newer` quarantine covers dependencies.
    _install(python, str(artifact.resolve()), options=[], cwd=doc_snippets.REPO_ROOT)
    check_installed(python, version)


def latest_version() -> str:
    """The version a plain `pip install langres` resolves to."""
    try:
        with urllib.request.urlopen("https://pypi.org/pypi/langres/json", timeout=60) as response:
            return str(json.load(response)["info"]["version"])
    except (OSError, ValueError) as error:
        raise CouldNotCheck(f"could not read PyPI: {error}") from error


def _retry[T](attempt: Callable[[], T], *, wait: float = INDEX_WAIT_SECONDS) -> T:
    """Repeat ``attempt`` while it could not check. A defect ends it at once."""
    deadline = time.monotonic() + wait
    while True:
        try:
            return attempt()
        except CouldNotCheck as error:
            if time.monotonic() + RETRY_DELAY_SECONDS > deadline:
                raise
            sys.stdout.write(f"not yet, retrying in {RETRY_DELAY_SECONDS}s: {error}\n")
            sys.stdout.flush()
            time.sleep(RETRY_DELAY_SECONDS)


def check_pypi(version: str, workdir: Path) -> None:
    """Install exactly ``version`` from PyPI, then check identity and docs."""
    python = _create_venv(workdir)
    # `--no-config` and a cwd outside the repo: `[tool.uv] exclude-newer` in
    # pyproject.toml hides every release after its date, including this one.
    # `--refresh-package`: uv caches index pages, which would defeat retrying.
    options = ["--no-config", "--default-index", "https://pypi.org/simple"]
    options += ["--refresh-package", "langres"]
    _retry(lambda: _install(python, f"langres=={version}", options=options, cwd=workdir))
    check_installed(python, version)


def report_issue(repo: str, report: str, run_url: str) -> None:
    """Create the weekly check's issue, or update it if one is open."""
    body = (
        f"{_ISSUE_MARKER}\nThe weekly check of the latest release on PyPI, run from `main`, found "
        "the problem below. Often this means a release is due.\n\n"
        f"Latest run: {run_url}\n\n``````````text\n{report}\n``````````\n"
    )
    pages = _gh("--paginate", "--slurp", f"repos/{repo}/issues?state=open&per_page=100")
    # The author is checked because anyone can open an issue holding the marker.
    existing = [
        issue["number"]
        for page in pages
        for issue in page
        if issue["user"]["login"] == _ISSUE_AUTHOR and _ISSUE_MARKER in (issue["body"] or "")
    ]
    target = f"repos/{repo}/issues"
    method = "POST"
    if existing:
        target, method = f"{target}/{min(existing)}", "PATCH"
    payload = json.dumps({"title": _ISSUE_TITLE, "body": body})
    issue = _gh("--method", method, target, "--input", "-", stdin=payload)
    sys.stdout.write(f"{method} {issue['html_url']}\n")


def _write_output(name: str, value: str) -> None:
    """Set a GitHub Actions step output; does nothing outside Actions."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path is None:
        return
    # Random delimiter: `value` can hold output from the package under test.
    delimiter = uuid.uuid4().hex
    with open(path, "a", encoding="utf-8") as file:
        file.write(f"{name}<<{delimiter}\n{value}\n{delimiter}\n")


def _run(args: argparse.Namespace, workdir: Path) -> None:
    env = os.environ
    match args.command:
        case "gate":
            version_from_ref(env["GITHUB_REF"])
            head = ["git", "rev-parse", "HEAD"]
            sha = subprocess.run(head, check=True, capture_output=True, text=True).stdout.strip()
            require_test_full(env["GITHUB_REPOSITORY"], sha)
            _write_output("sha", sha)
        case "record-hashes":
            _write_output("hashes", json.dumps(record_hashes(args.dist)))
        case "check-hashes":
            check_hashes(args.dist, json.loads(env["EXPECTED_HASHES"]))
        case "verify-install":
            verify_install(args.kind, args.dist, version_from_ref(env["GITHUB_REF"]), workdir)
        case "check-pypi":
            version = _retry(latest_version) if args.latest else version_from_ref(env["GITHUB_REF"])
            check_pypi(version, workdir)
        case "report-issue":
            report_issue(env["GITHUB_REPOSITORY"], env["REPORT"], env["RUN_URL"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("gate")
    commands.add_parser("record-hashes").add_argument("dist", type=Path)
    commands.add_parser("check-hashes").add_argument("dist", type=Path)
    verify = commands.add_parser("verify-install")
    verify.add_argument("kind", choices=["wheel", "sdist"])
    verify.add_argument("dist", type=Path)
    commands.add_parser("check-pypi").add_argument("--latest", action="store_true")
    commands.add_parser("report-issue")
    args = parser.parse_args(argv)

    try:
        with tempfile.TemporaryDirectory(prefix="langres-release-") as tmp:
            _run(args, Path(tmp))
    except Defect as error:
        outcome, title, code, detail = "defect", "Check failed", EXIT_DEFECT, str(error)
    except CouldNotCheck as error:
        outcome, title, code = "could-not-check", "Could not check", EXIT_COULD_NOT_CHECK
        detail = f"This is not evidence of a bad release.\n{error}"
    else:
        sys.stdout.write(f"{args.command}: ok\n")
        return 0
    _write_output("outcome", outcome)
    # Becomes an environment variable and an issue body; both have size limits.
    _write_output("report", detail[-30_000:])
    sys.stdout.write(f"::error title={title}::{args.command}: {detail.splitlines()[0]}\n{detail}\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
