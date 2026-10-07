"""Whether kennis holds boepie's stimela pack, asked through `kennis pack list`.

The pack subcommands are kennis's interface for this, and boepie uses only
them: it never reads kennis's store, settings or corpus. One bounded call,
read in two parts:

- **the exit code** says whether kennis could answer at all. kennis exits
  1 when there is no corpus (`kennis corpus init`), and a kennis too old to
  have `pack` exits 2 through click;
- **the id column** says what is held. `pack list` prints one row per pack,
  `  <id>  <version>, <n> file(s)`, with the id padded and leading because
  it is "the column you copy out of" (kennis's `display.row`), and each
  description on following lines indented past that column.

The column is a layout meant for a person, not a published format. A
change in kennis reads here as "not held", which errs towards the agent
searching nothing rather than searching what is not there.
`tests/test_kennis_pack.py` pins the layout boepie relies on, and kennis pins
the same layout with its own test (kennis concern #401), so a change there
fails in kennis before it reaches boepie.

Never imports `pipeline/` or fastmcp, so the global install can use it for
the status report as well as the server.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Final, TypeAlias

# The id the pack declares in `pack.id`, and so the id `pack list` shows.
# Not `boepie`: the pack describes stimela, and kennis names a pack's file
# after its id, which the plan calls `stimela.ken.yml`.
PACK_ID: Final = "stimela"

# Measured at about one second for kennis 0.5.0. Every server start pays
# it before the handshake completes, so the bound is generous enough for a
# slow disk and short enough that a hung kennis cannot hold a session.
_TIMEOUT_SECONDS = 10.0

# A row, not a description: two spaces, then the id at the margin of the
# column. A continuation line is indented past the id column, so its third
# character is a space and it cannot match.
_PACK_ROW = re.compile(r"^  (?P<pack_id>\S+)\s+(?P<version>[^\s,]+),")
_ESCAPE_SEQUENCE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@dataclass(frozen=True)
class KennisNotInstalled:
    """No `kennis` on the PATH this process was given."""


@dataclass(frozen=True)
class KennisCannotAnswer:
    """kennis ran and could not say what it holds.

    `reason` is kennis's own error line - no corpus, no `pack` command, a
    timeout - for the status report. The model is told only that nothing can
    be searched.
    """

    reason: str


@dataclass(frozen=True)
class PackNotHeld:
    """kennis answered, and the stimela pack is not among its packs."""


@dataclass(frozen=True)
class PackHeld:
    """kennis holds the stimela pack, at the version it lists."""

    version: str


KennisHolding: TypeAlias = KennisNotInstalled | KennisCannotAnswer | PackNotHeld | PackHeld


def _find_kennis() -> str | None:
    return shutil.which("kennis")


def read_kennis_holding() -> KennisHolding:
    """Ask kennis, once, whether it holds the stimela pack."""
    executable = _find_kennis()
    if executable is None:
        return KennisNotInstalled()
    # No colour and no wrapping, whatever the client's environment says:
    # the row is matched as text.
    environment = {**os.environ, "NO_COLOR": "1", "COLUMNS": "1000"}
    try:
        result = subprocess.run(
            [executable, "pack", "list"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return KennisCannotAnswer(f"kennis did not answer within {_TIMEOUT_SECONDS:g} s")
    except OSError as error:
        return KennisCannotAnswer(f"kennis could not be run: {error}")
    if result.returncode != 0:
        return KennisCannotAnswer(_error_line(result.stderr, result.returncode))
    for line in _ESCAPE_SEQUENCE.sub("", result.stdout).splitlines():
        row = _PACK_ROW.match(line)
        if row is not None and row["pack_id"] == PACK_ID:
            return PackHeld(row["version"])
    return PackNotHeld()


def _error_line(stderr: str, returncode: int) -> str:
    """The line that says what went wrong.

    kennis writes its own `error:` line first and hints after it; click
    writes usage first and its `Error:` line last. The first line that is an
    error serves both.
    """
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    for line in lines:
        if line.lower().startswith("error:"):
            return line
    return lines[-1] if lines else f"kennis exited with status {returncode}"
