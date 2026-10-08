"""The three checks pre-commit and CI run, as real processes on files they write.

Each check is a script with no other caller, so a check that passes without
looking at anything is invisible until the rule it enforces is broken.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        # A check that wanders off the paths it was given can print any byte;
        # the assertion should say so, not a decoding error.
        errors="replace",
        timeout=30,
        check=False,
    )


def _check_ascii(*paths: Path) -> subprocess.CompletedProcess[str]:
    return _run(["sh", str(SCRIPTS / "check_ascii.sh"), *map(str, paths)])


def test_a_non_ascii_byte_inside_a_directory_fails(tmp_path: Path) -> None:
    """CI passes directories, so the byte is one level down."""
    (tmp_path / "package").mkdir()
    (tmp_path / "package" / "clean.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "package" / "dirty.md").write_text("a \N{EM DASH} b\n", encoding="utf-8")

    result = _check_ascii(tmp_path)

    assert result.returncode == 1
    assert "dirty.md:1:" in result.stdout
    assert "clean.py" not in result.stdout


def test_a_single_file_is_named(tmp_path: Path) -> None:
    """pre-commit passes one changed file as one argument, and grep omits the
    file name unless it is asked for."""
    dirty = tmp_path / "dirty.md"
    dirty.write_text("a \N{EM DASH} b\n", encoding="utf-8")

    result = _check_ascii(dirty)

    assert result.returncode == 1
    assert result.stdout.startswith(f"{dirty}:1:")


def test_ascii_files_pass(tmp_path: Path) -> None:
    (tmp_path / "clean.py").write_text("x = 'a - b -> c'\n", encoding="utf-8")

    result = _check_ascii(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr


# A compiled module: a marshal header with NUL bytes, then a string constant
# in UTF-8. Valid UTF-8 matters: GNU grep's PCRE mode never matches an
# invalid byte, so a fixture of arbitrary high bytes passes with the guards
# removed (seen on 2026-10-08), while a real `.pyc` holding an em dash fails.
BYTECODE = b"\xa7\r\r\n\x00\x00\x00\x00" + "a \N{EM DASH} b".encode()


def test_compiled_bytecode_is_not_text(tmp_path: Path) -> None:
    """A recursive walk reaches `__pycache__`, and a `.pyc` header holds NUL
    bytes, which is what makes grep skip it as binary."""
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "module.cpython-311.pyc").write_bytes(BYTECODE)
    (tmp_path / "module.py").write_text("x = 1\n", encoding="utf-8")

    result = _check_ascii(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr


def test_a_binary_file_is_not_text(tmp_path: Path) -> None:
    """Outside `__pycache__` too: a font or an image is not checked."""
    (tmp_path / "font.woff2").write_bytes(BYTECODE)

    result = _check_ascii(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr


def test_no_paths_says_it_checked_nothing() -> None:
    """With no arguments, GNU grep `-r` searches the working directory and
    another grep reads an empty stdin; neither checks what was asked."""
    result = _check_ascii()

    assert result.returncode == 0
    assert "nothing to check" in result.stderr


def test_a_silenced_type_error_fails(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    # Assembled, so this file does not itself contain what the check refuses.
    silenced = "# type" + ": ignore[attr-defined]"
    source.write_text(f"value = compute()  {silenced}\n", encoding="utf-8")

    result = _run(["sh", str(SCRIPTS / "check_no_type_ignore.sh"), str(source)])

    assert result.returncode == 1
    assert "module.py:1:" in result.stdout


def test_a_file_without_one_passes(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text("value: int = 1\n", encoding="utf-8")

    result = _run(["sh", str(SCRIPTS / "check_no_type_ignore.sh"), str(source)])

    assert result.returncode == 0, result.stdout + result.stderr


def _check_message(tmp_path: Path, message: str) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(message, encoding="utf-8")
    return _run([sys.executable, str(SCRIPTS / "check_commit_message.py"), str(path)])


def test_a_one_line_message_with_git_commentary_passes(tmp_path: Path) -> None:
    message = "fix(server): read the json\n\n# Please enter the commit message\n#\n"

    result = _check_message(tmp_path, message)

    assert result.returncode == 0, result.stderr


def test_a_message_with_a_body_fails(tmp_path: Path) -> None:
    result = _check_message(tmp_path, "fix(server): read the json\n\nBecause kennis has it.\n")

    assert result.returncode == 1
    assert "Because kennis has it." in result.stderr


def test_a_message_with_a_trailer_fails(tmp_path: Path) -> None:
    message = "fix(server): read the json\n\nCo-Authored-By: someone <a@example.org>\n"

    result = _check_message(tmp_path, message)

    assert result.returncode == 1
    assert "Co-Authored-By" in result.stderr


def test_a_grep_failure_is_not_a_pass(tmp_path: Path) -> None:
    """grep exits 2 when it cannot read a path, or does not know an option,
    as BSD grep does not know `-P`. An `if grep` reads that as "no match",
    so the check passed without having looked; seen on 2026-10-08."""
    result = _check_ascii(tmp_path / "missing")

    assert result.returncode not in (0, 1)
    assert "grep failed" in result.stderr


def test_a_grep_failure_in_the_type_ignore_check_is_not_a_pass(tmp_path: Path) -> None:
    result = _run(["sh", str(SCRIPTS / "check_no_type_ignore.sh"), str(tmp_path / "missing.py")])

    assert result.returncode not in (0, 1)
    assert "grep failed" in result.stderr
