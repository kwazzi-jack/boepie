"""Whether kennis holds boepie's stimela pack, asked through `kennis pack list`.

The pack subcommands are kennis's interface for this, and boepie uses only
them: it never reads kennis's store, settings or corpus. One bounded call
of `kennis pack list --json` (kennis 0.6.1 and later), read in two parts:

- **the exit code** says whether kennis could answer at all. kennis exits
  1 when there is no corpus (`kennis corpus init`), and a kennis without
  `--json` exits 2 through click. Either way the `error:` line is on
  stderr and stdout is empty;
- **the document** on stdout says what is held. Only `format_version`,
  `packs[].id` and `packs[].version` are read. kennis raises the version
  when a field is removed or changes meaning and adds fields without
  raising it, so another version is refused and an unknown field is
  ignored.

A document that cannot be read is kennis unable to answer, not the pack
missing: the status report can then say which, where the old reading of
the id column could only fall through to "not held".

Never imports `pipeline/` or fastmcp, so the global install can use it for
the status report as well as the server.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from typing import Final, TypeAlias

from pydantic import BaseModel, ValidationError

# The id the pack declares in `pack.id`, and so the id `pack list` shows.
# Not `boepie`: the pack describes stimela, and kennis names a pack's file
# after its id, which the plan calls `stimela.ken.yml`.
PACK_ID: Final = "radio-data-reduction"
# The pack file's `pack.name`; `tests/test_pack.py` holds the two to it.
PACK_NAME: Final = "Radio interferometry data reduction"

# Measured at 0.33 s for kennis 0.6.1. Every server start pays
# it before the handshake completes, so the bound is generous enough for a
# slow disk and short enough that a hung kennis cannot hold a session.
_TIMEOUT_SECONDS = 10.0

# The `format_version` of `pack list --json` this module reads.
_FORMAT_VERSION: Final = 1


class _FormatVersion(BaseModel):
    format_version: int


class _ListedPack(BaseModel):
    id: str
    version: str


class _PackList(BaseModel):
    """The part of the document boepie reads. Every other field kennis
    prints is ignored, pydantic's default for an unknown field."""

    packs: list[_ListedPack]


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
    try:
        result = subprocess.run(
            [executable, "pack", "list", "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return KennisCannotAnswer(f"kennis did not answer within {_TIMEOUT_SECONDS:g} s")
    except OSError as error:
        return KennisCannotAnswer(f"kennis could not be run: {error}")
    if result.returncode != 0:
        return KennisCannotAnswer(_error_line(result.stderr, result.returncode))
    return _holding_in(result.stdout)


def _holding_in(document: str) -> KennisHolding:
    """What a `pack list --json` document says about the stimela pack."""
    try:
        # The version first and alone: a document of another version need
        # not have the shape the rest of this parse expects.
        format_version = _FormatVersion.model_validate_json(document).format_version
        if format_version != _FORMAT_VERSION:
            return KennisCannotAnswer(
                f"kennis's pack list could not be read: it is format_version"
                f" {format_version}, and boepie reads {_FORMAT_VERSION}"
            )
        listing = _PackList.model_validate_json(document)
    except ValidationError as error:
        return KennisCannotAnswer(
            f"kennis's pack list could not be read: {error.error_count()} problem(s),"
            f" the first {error.errors()[0]['msg']!r}"
        )
    for pack in listing.packs:
        if pack.id == PACK_ID:
            return PackHeld(pack.version)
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
