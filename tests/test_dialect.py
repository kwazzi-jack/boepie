"""boepie runs under the workspace's interpreter, so it is written for its floor.

The floor is 3.12 (Brian, 2026-12-10; concern #25 set 3.11). Parsing with
`feature_version` rejects newer syntax - a type-parameter default (3.13), a
t-string or an unparenthesised `except A, B` (3.14) - on whatever
interpreter runs the suite, so a newer CI job still catches it.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import tomlkit

REPOSITORY = Path(__file__).resolve().parent.parent
FLOOR = (3, 12)
# Nothing runs 3.15, and python-casacore has no wheel for it (concern #32).
CEILING = (3, 15)


def _python_files() -> list[Path]:
    return sorted(
        path
        for directory in ("src", "tests", "scripts")
        if (REPOSITORY / directory).is_dir()
        for path in (REPOSITORY / directory).rglob("*.py")
    )


def test_every_python_file_parses_at_the_floor() -> None:
    files = _python_files()
    assert len(files) > 20, f"found only {len(files)} files to check"

    failures: list[str] = []
    for path in files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=FLOOR)
        except SyntaxError as error:
            failures.append(f"{path.relative_to(REPOSITORY)}:{error.lineno}: {error.msg}")
    assert not failures, "\n".join(failures)


def test_the_local_interpreter_and_the_declared_floor_agree() -> None:
    pinned = (REPOSITORY / ".python-version").read_text(encoding="utf-8").strip()
    document = tomlkit.parse((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8")).unwrap()
    project = document["project"]
    assert isinstance(project, dict)
    requires = str(project["requires-python"])

    floor = ".".join(str(part) for part in FLOOR)
    ceiling = ".".join(str(part) for part in CEILING)
    assert pinned == floor
    assert re.fullmatch(rf">={re.escape(floor)},<{re.escape(ceiling)}", requires.replace(" ", ""))
