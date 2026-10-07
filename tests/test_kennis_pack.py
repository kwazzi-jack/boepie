"""Asking kennis whether it holds boepie's pack, through `kennis pack list`.

boepie never reads kennis's files: the pack subcommands are the interface.
These tests put a fake `kennis` executable in front of the code, printing
what kennis 0.5.0 prints, so the format boepie relies on is pinned here.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from boepie.kennis_pack import (
    PACK_ID,
    KennisCannotAnswer,
    KennisNotInstalled,
    PackHeld,
    PackNotHeld,
    read_kennis_holding,
)

# Verbatim from kennis 0.5.0 on 2026-10-07, with the stimela pack added in
# the same layout: the id column padded to the longest id.
LISTING_WITH_THE_PACK = """\
  alpha    2.0.0, 1 file
           Alpha
  stimela  0.3.0, 12 files
           stimela pipelines - Radio interferometry data reduction, with stimela.
"""

LISTING_WITHOUT_THE_PACK = """\
  alpha   2.0.0, 1 file
          Alpha
  boepie  0.1.0, 1 file
          stimela pipelines - Radio interferometry data reduction with stimela.
"""


def _fake_kennis(
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stdout: str = "",
    stderr: str = "",
    exit_code: int = 0,
) -> Path:
    """A `kennis` that prints `stdout` and `stderr` and exits with `exit_code`.

    A generated fixture, so it carries the `#!` line an executable needs;
    the output goes through files so no quoting can change it.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "stdout.txt").write_text(stdout, encoding="utf-8")
    (directory / "stderr.txt").write_text(stderr, encoding="utf-8")
    executable = directory / "kennis"
    executable.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" > "{directory}/argv.txt"\n'
        f'cat "{directory}/stdout.txt"\n'
        f'cat "{directory}/stderr.txt" >&2\n'
        f"exit {exit_code}\n",
        encoding="utf-8",
    )
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr("boepie.kennis_pack._find_kennis", lambda: str(executable))
    return directory


def test_no_kennis_on_the_path_is_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("boepie.kennis_pack._find_kennis", lambda: None)

    assert read_kennis_holding() == KennisNotInstalled()


def test_the_question_asked_is_pack_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _fake_kennis(tmp_path / "bin", monkeypatch, stdout=LISTING_WITH_THE_PACK)

    read_kennis_holding()

    assert (directory / "argv.txt").read_text(encoding="utf-8") == "pack list\n"


def test_a_listed_pack_is_held_at_its_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=LISTING_WITH_THE_PACK)

    assert read_kennis_holding() == PackHeld("0.3.0")


def test_another_pack_is_not_boepies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real store on the machine this was written on holds a leftover
    test pack with id `boepie`, described with the word stimela. Neither is
    the stimela pack."""
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=LISTING_WITHOUT_THE_PACK)

    assert read_kennis_holding() == PackNotHeld()


def test_a_description_line_naming_the_pack_is_not_a_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A continuation line sits past the id column, so even one that starts
    with the pack id and a comma cannot be read as a row."""
    listing = "  alpha  2.0.0, 1 file\n         stimela 1.0, a description\n"
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=listing)

    assert read_kennis_holding() == PackNotHeld()


def test_an_empty_store_holds_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pack list` notes an empty store on stderr and lists nothing."""
    _fake_kennis(tmp_path / "bin", monkeypatch, stderr="note: no packs installed\n")

    assert read_kennis_holding() == PackNotHeld()


def test_colour_codes_do_not_hide_a_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listing = f"  \x1b[1m{PACK_ID}\x1b[0m  \x1b[2m0.3.0, 12 files\x1b[0m\n"
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=listing)

    assert read_kennis_holding() == PackHeld("0.3.0")


def test_no_corpus_is_kennis_unable_to_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_kennis(
        tmp_path / "bin",
        monkeypatch,
        stderr="error: there is no kennis corpus at /x\n  hint: run `kennis corpus init`\n",
        exit_code=1,
    )

    assert read_kennis_holding() == KennisCannotAnswer("error: there is no kennis corpus at /x")


def test_a_kennis_without_packs_is_unable_to_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """kennis 0.1.0, still the global install on this machine, has no `pack`."""
    _fake_kennis(
        tmp_path / "bin",
        monkeypatch,
        stderr="Usage: kennis [OPTIONS] COMMAND [ARGS]...\n\nError: No such command 'pack'.\n",
        exit_code=2,
    )

    assert read_kennis_holding() == KennisCannotAnswer("Error: No such command 'pack'.")


def test_a_kennis_that_never_answers_is_unable_to_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=LISTING_WITH_THE_PACK)
    monkeypatch.setattr("boepie.kennis_pack._TIMEOUT_SECONDS", 0.5)
    script = tmp_path / "bin" / "kennis"
    script.write_text("#!/bin/sh\nexec sleep 30\n", encoding="utf-8")

    holding = read_kennis_holding()

    assert isinstance(holding, KennisCannotAnswer)
    assert "did not answer" in holding.reason


def test_stdin_is_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A kennis waiting on input must see end of file, not hang the server
    or read the client's JSON-RPC stream.

    The process's own descriptor 0 is replaced by a pipe holding a line for
    the duration of the call. Without that, pytest's inherited stdin is
    already at end of file, and the fake reads nothing whether or not the
    code closes stdin: this test was seen to pass with `stdin=DEVNULL`
    removed before the pipe was added.
    """
    directory = _fake_kennis(tmp_path / "bin", monkeypatch)
    (directory / "kennis").write_text(
        f'#!/bin/sh\nif read line; then echo "  {PACK_ID}  9.9.9, 1 file"; fi\n', encoding="utf-8"
    )
    read_end, write_end = os.pipe()
    os.write(write_end, b"a line on the client's pipe\n")
    os.close(write_end)
    saved_stdin = os.dup(0)
    try:
        os.dup2(read_end, 0)
        holding = read_kennis_holding()
    finally:
        os.dup2(saved_stdin, 0)
        os.close(saved_stdin)
        os.close(read_end)

    assert holding == PackNotHeld()
