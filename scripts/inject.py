"""Apply each defect in a table, run the tests that must catch it, restore.

A test that passes proves nothing about itself. Each row of
`scripts/injections.toml` names one edit that breaks one behaviour and the
tests written to notice; this applies the edits one at a time and says, per
row, whether those tests did:

- CAUGHT: a named test failed on an assertion (or `pytest.fail`);
- WRONG FAILURE: a named test failed on something else - a NameError or
  SyntaxError means the injection broke the code, not the behaviour;
- MISSED: every named test ran and passed;
- ERROR: the row could not say - an anchor not found exactly once, no named
  test ran, a timeout, or a named test red after the restore.

Run with `uv run scripts/inject.py`, or `--label <text>` for the rows whose
label contains it. The exit status is 0 only if every selected row is
CAUGHT. A MISSED is a question about the injection before it is one about
the test: check the edit reaches the behaviour before weakening anything.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "scripts" / "injections.toml"
BACKUP_SUFFIX = ".inject-backup"

VerdictKind: TypeAlias = Literal["CAUGHT", "WRONG FAILURE", "MISSED", "ERROR"]

# How pytest words a failure that is the test's own judgement: a rewritten
# `assert`, an explicit `AssertionError`, and `pytest.fail` (which
# `pytest.raises` also uses for "DID NOT RAISE").
_ASSERTION_PREFIXES = ("assert", "AssertionError", "Failed:")


@dataclass(frozen=True)
class Injection:
    label: str
    file: str
    old: str
    new: str
    tests: list[str]


@dataclass(frozen=True)
class Verdict:
    kind: VerdictKind
    detail: str = ""


@dataclass(frozen=True)
class _Outcome:
    """One test case as the junit report records it."""

    test_id: str
    failure: str | None


def load_table(path: Path) -> list[Injection]:
    """Every row of the table, in order."""
    with path.open("rb") as table:
        document = tomllib.load(table)
    return [Injection(**row) for row in document["injection"]]


def run_injection(row: Injection, *, root: Path, timeout: float) -> Verdict:
    """Apply one row, judge it, and leave the file as it was found."""
    target = root / row.file
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    if backup.exists():
        return Verdict(
            "ERROR",
            f"{backup} exists: a run was killed before it restored {row.file}."
            " Compare the two and keep the original before running again.",
        )
    original = target.read_bytes()
    occurrences = original.decode("utf-8").count(row.old)
    if occurrences != 1:
        return Verdict(
            "ERROR", f"`old` occurs {occurrences} times in {row.file}; it must occur once"
        )
    injected = original.decode("utf-8").replace(row.old, row.new).encode("utf-8")

    _clear_bytecode(root)
    backup.write_bytes(original)
    try:
        target.write_bytes(injected)
        under_injection = _run_tests(row.tests, root=root, timeout=timeout)
    finally:
        target.write_bytes(original)
        backup.unlink()
    _clear_bytecode(root)

    if isinstance(under_injection, Verdict):
        return under_injection
    verdict = _judge(row.tests, under_injection)
    if verdict.kind == "ERROR":
        return verdict

    restored = _run_tests(row.tests, root=root, timeout=timeout)
    if isinstance(restored, Verdict):
        return Verdict("ERROR", f"after restore: {restored.detail}")
    red = [outcome.test_id for outcome in _named(row.tests, restored) if outcome.failure]
    if red or not _named(row.tests, restored):
        return Verdict("ERROR", f"named tests not green after restore: {', '.join(red)}")
    return verdict


def _judge(tests: list[str], outcomes: list[_Outcome]) -> Verdict:
    named = _named(tests, outcomes)
    if not named:
        return Verdict("ERROR", f"none of the named tests ran (skipped?): {', '.join(tests)}")
    failures = [outcome for outcome in named if outcome.failure is not None]
    if not failures:
        return Verdict("MISSED", f"{len(named)} named test(s) passed")
    for outcome in failures:
        assert outcome.failure is not None
        if outcome.failure.startswith(_ASSERTION_PREFIXES):
            return Verdict("CAUGHT", outcome.test_id)
    first = failures[0]
    assert first.failure is not None
    return Verdict("WRONG FAILURE", f"{first.test_id}: {first.failure.splitlines()[0]}")


def _named(tests: list[str], outcomes: list[_Outcome]) -> list[_Outcome]:
    """The outcomes a row asked about: a test, its parametrisations, or every
    test in a named file or class."""
    return [
        outcome
        for outcome in outcomes
        if any(
            outcome.test_id == test or outcome.test_id.startswith((test + "[", test + "::"))
            for test in tests
        )
    ]


def _run_tests(tests: list[str], *, root: Path, timeout: float) -> list[_Outcome] | Verdict:
    """Run pytest on `tests` under `root` and read back what each case did.

    The junit report rather than the terminal summary, which pytest
    truncates to the terminal's width. `xunit1` because it records each
    case's file, from which the test id is rebuilt.
    """
    with tempfile.TemporaryDirectory() as directory:
        report = Path(directory) / "report.xml"
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-o",
                    "junit_family=xunit1",
                    f"--junitxml={report}",
                    *tests,
                ],
                cwd=root,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Verdict("ERROR", f"pytest timed out after {timeout:g} s")
        if not report.exists():
            return Verdict("ERROR", "pytest wrote no report")
        return _read_report(report)


def _read_report(report: Path) -> list[_Outcome]:
    outcomes: list[_Outcome] = []
    for case in ElementTree.parse(report).iter("testcase"):
        file = case.get("file", "")
        classname = case.get("classname", "")
        name = case.get("name", "")
        # A test in a class has the class as the last part of `classname`.
        module = file.removesuffix(".py").replace("/", ".")
        owner = classname.removeprefix(module).lstrip(".")
        test_id = "::".join(part for part in (file, owner, name) if part)
        # Skipped is not run: a skipped test neither catches nor misses.
        if case.find("skipped") is not None:
            continue
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        failure = None if problem is None else (problem.get("message") or problem.text or "?")
        outcomes.append(_Outcome(test_id, failure))
    return outcomes


def _clear_bytecode(root: Path) -> None:
    """Remove every `__pycache__` outside hidden directories such as `.venv`.

    CPython trusts a `.pyc` whose recorded mtime (whole seconds) and size
    match the source, so a same-length edit reverted within a second would
    run from bytecode of the injected file.
    """
    for directory, subdirectories, _ in os.walk(root):
        subdirectories[:] = [name for name in subdirectories if not name.startswith(".")]
        if "__pycache__" in subdirectories:
            shutil.rmtree(Path(directory) / "__pycache__")
            subdirectories.remove("__pycache__")


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="", help="run only rows whose label contains this")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per pytest run")
    options = parser.parse_args(arguments)

    rows = [row for row in load_table(TABLE) if options.label in row.label]
    if not rows:
        print(f"error: no row's label contains {options.label!r}", file=sys.stderr)
        return 1
    caught = 0
    for row in rows:
        verdict = run_injection(row, root=ROOT, timeout=options.timeout)
        caught += verdict.kind == "CAUGHT"
        detail = f"  ({verdict.detail})" if verdict.kind != "CAUGHT" else ""
        print(f"{verdict.kind:<13} {row.label}{detail}", flush=True)
    print(f"{caught} of {len(rows)} caught")
    return 0 if caught == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
