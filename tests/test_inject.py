"""The injection harness, run against a small project built for each test.

The harness decides whether a test is trusted, so its own verdicts are
tested here on a project small enough that every outcome can be arranged:
a defect the test catches, one it misses, an injection that breaks the
code instead of the behaviour, and the ways a row can be wrong.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "inject.py"

MODULE = "def double(value: int) -> int:\n    return value * 2\n"

TESTS = """\
import pytest

from double import double


def test_doubles():
    assert double(2) == 4


def test_doubles_zero():
    assert double(0) == 0


def test_is_slow():
    import time
    time.sleep(30)


@pytest.mark.skip(reason="arranged")
def test_is_skipped():
    assert double(1) == 2


class TestInAClass:
    def test_doubles_one(self):
        assert double(1) == 2
"""


def _load_harness() -> ModuleType:
    """`scripts/` is not a package, so the script is loaded from its path."""
    spec = importlib.util.spec_from_file_location("inject", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["inject"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def harness() -> ModuleType:
    return _load_harness()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "double.py").write_text(MODULE, encoding="utf-8")
    (tmp_path / "test_double.py").write_text(TESTS, encoding="utf-8")
    return tmp_path


def _row(harness: ModuleType, old: str, new: str, tests: list[str]) -> object:
    return harness.Injection(label="a row", file="double.py", old=old, new=new, tests=tests)


def _verdict(harness: ModuleType, project: Path, row: object, timeout: float = 60) -> object:
    return harness.run_injection(row, root=project, timeout=timeout)


def test_a_defect_the_named_test_catches_is_caught(harness: ModuleType, project: Path) -> None:
    row = _row(harness, "value * 2", "value * 3", ["test_double.py::test_doubles"])

    assert _verdict(harness, project, row).kind == "CAUGHT"


def test_a_defect_the_named_test_does_not_see_is_missed(harness: ModuleType, project: Path) -> None:
    """Zero doubled and tripled is still zero."""
    row = _row(harness, "value * 2", "value * 3", ["test_double.py::test_doubles_zero"])

    assert _verdict(harness, project, row).kind == "MISSED"


def test_an_injection_that_breaks_the_code_is_not_a_catch(
    harness: ModuleType, project: Path
) -> None:
    """A NameError fails the test without saying anything about the
    behaviour the test is for."""
    row = _row(harness, "value * 2", "valeu * 2", ["test_double.py::test_doubles"])

    verdict = _verdict(harness, project, row)

    assert verdict.kind == "WRONG FAILURE"
    assert "NameError" in verdict.detail


def test_an_anchor_that_occurs_twice_is_refused_unwritten(
    harness: ModuleType, project: Path
) -> None:
    (project / "double.py").write_text(MODULE + "# value * 2\n", encoding="utf-8")
    before = (project / "double.py").read_bytes()
    row = _row(harness, "value * 2", "value * 3", ["test_double.py::test_doubles"])

    verdict = _verdict(harness, project, row)

    assert verdict.kind == "ERROR"
    assert "2 times" in verdict.detail
    assert (project / "double.py").read_bytes() == before


def test_an_anchor_that_is_absent_is_refused(harness: ModuleType, project: Path) -> None:
    row = _row(harness, "value * 7", "value * 3", ["test_double.py::test_doubles"])

    verdict = _verdict(harness, project, row)

    assert verdict.kind == "ERROR"
    assert "0 times" in verdict.detail


def test_a_misspelt_test_id_is_an_error_not_a_miss(harness: ModuleType, project: Path) -> None:
    """pytest exits non-zero for an id it cannot find, which a harness reading
    only the exit code would call a catch."""
    row = _row(harness, "value * 2", "value * 3", ["test_double.py::test_doubels"])

    assert _verdict(harness, project, row).kind == "ERROR"


def test_a_skipped_test_is_an_error_not_a_miss(harness: ModuleType, project: Path) -> None:
    """A skipped test ran nothing, so it can neither catch nor miss."""
    row = _row(harness, "value * 2", "value * 3", ["test_double.py::test_is_skipped"])

    verdict = _verdict(harness, project, row)

    assert verdict.kind == "ERROR"
    assert "none of the named tests ran" in verdict.detail


@pytest.mark.parametrize(
    "test_id",
    ["test_double.py::TestInAClass::test_doubles_one", "test_double.py::TestInAClass"],
)
def test_a_test_in_a_class_or_a_whole_class_can_be_named(
    harness: ModuleType, project: Path, test_id: str
) -> None:
    row = _row(harness, "value * 2", "value * 3", [test_id])

    assert _verdict(harness, project, row).kind == "CAUGHT"


def test_a_test_that_fails_without_the_injection_is_an_error(
    harness: ModuleType, project: Path
) -> None:
    """The restore check: a named test that is red on the restored code makes
    the catch meaningless."""
    (project / "test_double.py").write_text(
        TESTS.replace("double(0) == 0", "double(0) == 1"), encoding="utf-8"
    )
    row = _row(harness, "value * 2", "value * 3", ["test_double.py::test_doubles_zero"])

    verdict = _verdict(harness, project, row)

    assert verdict.kind == "ERROR"
    assert "after restore" in verdict.detail


@pytest.mark.parametrize(
    ("new", "tests", "timeout"),
    [
        pytest.param("value * 3", ["test_double.py::test_doubles"], 60, id="caught"),
        pytest.param("value * 3", ["test_double.py::test_doubles_zero"], 60, id="missed"),
        pytest.param("valeu * 2", ["test_double.py::test_doubles"], 60, id="wrong-failure"),
        pytest.param("value * 3", ["test_double.py::test_is_slow"], 2, id="timeout"),
    ],
)
def test_the_file_is_restored_byte_for_byte(
    harness: ModuleType, project: Path, new: str, tests: list[str], timeout: float
) -> None:
    before = (project / "double.py").read_bytes()
    row = _row(harness, "value * 2", new, tests)

    _verdict(harness, project, row, timeout=timeout)

    assert (project / "double.py").read_bytes() == before
    assert not (project / "double.py.inject-backup").exists()


def test_a_timeout_is_an_error(harness: ModuleType, project: Path) -> None:
    row = _row(harness, "value * 2", "value * 3", ["test_double.py::test_is_slow"])

    verdict = _verdict(harness, project, row, timeout=2)

    assert verdict.kind == "ERROR"
    assert "timed out" in verdict.detail


def test_a_backup_left_by_a_killed_run_stops_the_next(harness: ModuleType, project: Path) -> None:
    """A killed run leaves the original beside the damage; writing over the
    damage again would lose which file is the original."""
    (project / "double.py.inject-backup").write_text(MODULE, encoding="utf-8")
    row = _row(harness, "value * 2", "value * 3", ["test_double.py::test_doubles"])

    verdict = _verdict(harness, project, row)

    assert verdict.kind == "ERROR"
    assert "inject-backup" in verdict.detail


def test_bytecode_is_cleared_and_not_written(harness: ModuleType, project: Path) -> None:
    """A same-length edit reverted within a second is otherwise run from a
    stale `.pyc`: CPython checks only whole-second mtime and size."""
    cache = project / "__pycache__"
    cache.mkdir()
    (cache / "double.cpython-311.pyc").write_bytes(b"stale")
    row = _row(harness, "value * 2", "value * 3", ["test_double.py::test_doubles"])

    _verdict(harness, project, row)

    assert not cache.exists()


def test_the_table_in_the_repository_parses(harness: ModuleType) -> None:
    """Every row names a file that exists and at least one test."""
    rows = harness.load_table(SCRIPT.parent / "injections.toml")

    assert rows
    for row in rows:
        assert (SCRIPT.parent.parent / row.file).is_file(), row.label
        assert row.tests, row.label
