"""Facts about the repository itself, asked of git rather than assumed."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parent.parent


def _ignored(relative_path: str) -> bool:
    # `check-ignore` exits 0 when the path is ignored and 1 when it is not;
    # any other code is git failing, which must not read as either answer.
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", relative_path],
        cwd=REPOSITORY,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    return result.returncode == 0


@pytest.mark.parametrize(
    "relative_path",
    ["src/boepie/pack/stimela.ken.yml", ".github/workflows/tests.yml", ".pre-commit-config.yaml"],
)
def test_yaml_boepie_ships_is_not_ignored(relative_path: str) -> None:
    assert not _ignored(relative_path)


@pytest.mark.parametrize("relative_path", ["recipe.yml", "library.bib"])
def test_a_scratch_file_at_the_root_is_still_ignored(relative_path: str) -> None:
    assert _ignored(relative_path)
