"""Asking kennis whether it holds boepie's pack, through `kennis pack list`.

boepie never reads kennis's files: the pack subcommands are the interface.
These tests put a fake `kennis` executable in front of the code, printing
the JSON document kennis 0.6.1 prints.
"""

from __future__ import annotations

import json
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


def _listed(pack_id: str, version: str) -> dict[str, object]:
    return {
        "id": pack_id,
        "version": version,
        "files": 1,
        "verified": True,
        "name": "stimela pipelines",
        "description": "Radio interferometry data reduction with stimela.",
    }


def _document(
    *packs: dict[str, object], unreadable: list[str] | None = None, format_version: int = 1
) -> str:
    """A `pack list --json` document in kennis 0.6.1's shape, indented as it
    prints it."""
    return json.dumps(
        {"format_version": format_version, "packs": list(packs), "unreadable": unreadable or []},
        indent=2,
    )


# The real store on the machine this was written on (kennis 0.6.1,
# 2026-10-08): a test pack and a leftover pack with id `boepie`.
LISTING_WITHOUT_THE_PACK = _document(_listed("alpha", "2.0.0"), _listed("boepie", "0.1.0"))
LISTING_WITH_THE_PACK = _document(_listed("alpha", "2.0.0"), _listed(PACK_ID, "0.3.0"))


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

    assert (directory / "argv.txt").read_text(encoding="utf-8") == "pack list --json\n"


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


def test_an_empty_store_holds_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=_document())

    assert read_kennis_holding() == PackNotHeld()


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
    (directory / "held.json").write_text(LISTING_WITH_THE_PACK, encoding="utf-8")
    (directory / "not-held.json").write_text(LISTING_WITHOUT_THE_PACK, encoding="utf-8")
    # A document either way, so only what the fake read decides the answer.
    (directory / "kennis").write_text(
        f"#!/bin/sh\nif read line; then cat '{directory}/held.json';"
        f" else cat '{directory}/not-held.json'; fi\n",
        encoding="utf-8",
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


def test_a_pack_that_fails_verification_is_still_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`verified` false means the store's files changed since install, which
    `pack status` reports. The files are still indexed, so still searchable."""
    damaged = {**_listed(PACK_ID, "0.3.0"), "verified": False}
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=_document(damaged))

    assert read_kennis_holding() == PackHeld("0.3.0")


def test_a_half_written_pack_is_not_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """kennis lists a directory without a state file that parses under
    `unreadable`, apart from the packs, because it is not one."""
    listing = _document(_listed("alpha", "2.0.0"), unreadable=[PACK_ID])
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=listing)

    assert read_kennis_holding() == PackNotHeld()


def test_a_field_boepie_does_not_read_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """kennis adds a field without raising `format_version`."""
    extended = json.loads(LISTING_WITH_THE_PACK)
    extended["store"] = "/somewhere"
    extended["packs"][1]["installed_at"] = "2026-10-08"
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=json.dumps(extended))

    assert read_kennis_holding() == PackHeld("0.3.0")


def test_another_format_version_is_kennis_unable_to_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raised version may keep the shape and change a meaning, so even a
    document that would parse is refused rather than misread."""
    listing = _document(_listed(PACK_ID, "0.3.0"), format_version=2)
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=listing)

    holding = read_kennis_holding()

    assert isinstance(holding, KennisCannotAnswer)
    assert "format_version 2" in holding.reason


@pytest.mark.parametrize(
    "stdout",
    [
        pytest.param("  radio-data-reduction  0.3.0, 12 files\n", id="rows"),
        pytest.param("", id="empty"),
        pytest.param('{"format_version": 1}', id="no-packs"),
        pytest.param(
            '{"format_version": 1, "packs": [{"id": "radio-data-reduction"}]}', id="no-version"
        ),
        pytest.param("[1, 2]", id="not-an-object"),
    ],
)
def test_a_document_boepie_cannot_read_is_kennis_unable_to_answer(
    stdout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not `PackNotHeld`: kennis answered, and boepie could not read what it
    said, which the status report should name."""
    _fake_kennis(tmp_path / "bin", monkeypatch, stdout=stdout)

    holding = read_kennis_holding()

    assert isinstance(holding, KennisCannotAnswer)
    assert "could not be read" in holding.reason


def test_a_kennis_without_json_is_unable_to_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """kennis 0.5.0 has `pack list` and no `--json`; click refuses the option."""
    _fake_kennis(
        tmp_path / "bin",
        monkeypatch,
        stderr="Usage: kennis pack list [OPTIONS]\nTry 'kennis pack list --help' for help.\n\n"
        "Error: No such option '--json'.\n",
        exit_code=2,
    )

    assert read_kennis_holding() == KennisCannotAnswer("Error: No such option '--json'.")
