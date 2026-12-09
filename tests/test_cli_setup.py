"""`boepie setup`: register with Claude Code, and hand the pack to kennis.

No real agent and no real kennis runs. `claude` is answered by a stand-in for
`subprocess.run` that records what it was asked; every other command goes to
the real `subprocess.run`, which reaches only the fake `kennis` script a test
installs. The stand-in has to forward: `subprocess` is one module, so
replacing `run` for `mcp_config` replaces it for `kennis_pack` as well.
"""

from __future__ import annotations

import stat
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from boepie import cli
from boepie.kennis_pack import PACK_FILE
from boepie.mcp_config import server_command

REAL_RUN = subprocess.run


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    directory = tmp_path / "workspace"
    directory.mkdir()
    return directory


@pytest.fixture
def agent_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], str]]:
    """Every agent installed; `claude mcp get` says absent and `mcp add`
    succeeds. Returns the agent calls made, each with its cwd."""
    calls: list[tuple[list[str], str]] = []

    def run(argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        if argv[0] in ("claude", "copilot", "codex", "gemini", "code"):
            calls.append((list(argv), str(options.get("cwd"))))
            return subprocess.CompletedProcess(argv, 1 if argv[2] == "get" else 0, "", "")
        return REAL_RUN(argv, **options)

    monkeypatch.setattr("boepie.mcp_config.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("boepie.mcp_config.subprocess.run", run)
    return calls


def _recording_kennis(
    directory: Path, monkeypatch: pytest.MonkeyPatch, *, failing: str = ""
) -> Path:
    """A `kennis` that appends `cwd|argv` to calls.txt for every call, and
    exits 1 with an `error:` line when its first two arguments are `failing`."""
    directory.mkdir(parents=True, exist_ok=True)
    calls = directory / "calls.txt"
    executable = directory / "kennis"
    executable.write_text(
        "#!/bin/sh\n"
        f'printf "%s|%s\\n" "$(pwd -P)" "$*" >> "{calls}"\n'
        f'if [ "$1 $2" = "{failing}" ]; then echo "error: the store is read-only" >&2; exit 1; fi\n'
        'echo "Installed something"\n',
        encoding="utf-8",
    )
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr("boepie.kennis_pack._find_kennis", lambda: str(executable))
    return calls


def _kennis_calls(calls: Path) -> list[tuple[str, str]]:
    if not calls.exists():
        return []
    lines = calls.read_text(encoding="utf-8").splitlines()
    return [(cwd, argv) for cwd, _, argv in (line.partition("|") for line in lines)]


def _setup(workspace: Path) -> tuple[int, str]:
    result = CliRunner().invoke(cli.cli, ["setup", "--directory", str(workspace)])
    return result.exit_code, result.output


def test_setup_registers_claude_code_at_project_scope_and_no_other_agent(
    workspace: Path, agent_calls: list[tuple[list[str], str]]
) -> None:
    exit_code, output = _setup(workspace)

    assert exit_code == 0, output
    adds = [argv for argv, _ in agent_calls if argv[1:3] == ["mcp", "add"]]
    assert adds == [["claude", "mcp", "add", "boepie", "--scope", "project", *server_command()]]
    assert {agent for agent, *_ in (argv for argv, _ in agent_calls)} == {"claude"}
    assert not (workspace / ".vscode").exists()


def test_without_claude_code_setup_fails_and_says_why(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("boepie.mcp_config.shutil.which", lambda name: None)

    exit_code, output = _setup(workspace)

    assert exit_code != 0
    assert "Claude Code" in output and "not installed" in output
    assert list(workspace.iterdir()) == []


def test_without_kennis_the_pack_is_skipped_and_setup_succeeds(
    workspace: Path,
    agent_calls: list[tuple[list[str], str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("boepie.kennis_pack._find_kennis", lambda: None)

    exit_code, output = _setup(workspace)

    assert exit_code == 0, output
    assert "Skipped kennis" in output


def test_with_kennis_setup_installs_the_pack_and_nothing_else(
    workspace: Path,
    tmp_path: Path,
    agent_calls: list[tuple[list[str], str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One kennis command: the guides are notes, so nothing is declared for
    the project and no `.context/` is written."""
    calls = _recording_kennis(tmp_path / "bin", monkeypatch)

    exit_code, output = _setup(workspace)

    assert exit_code == 0, output
    assert PACK_FILE.is_file()
    assert _kennis_calls(calls) == [(str(workspace.resolve()), f"pack install {PACK_FILE}")]
    assert not (workspace / ".context").exists()


def test_after_the_install_setup_names_the_sync_that_brings_the_pack_in(
    workspace: Path,
    tmp_path: Path,
    agent_calls: list[tuple[list[str], str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _recording_kennis(tmp_path / "bin", monkeypatch)

    exit_code, output = _setup(workspace)

    assert exit_code == 0, output
    assert "kennis corpus sync" in output
    assert "kennis context" not in output


def test_a_failed_install_is_reported(
    workspace: Path,
    tmp_path: Path,
    agent_calls: list[tuple[list[str], str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _recording_kennis(tmp_path / "bin", monkeypatch, failing="pack install")

    exit_code, output = _setup(workspace)

    assert exit_code != 0
    assert "the store is read-only" in output
    assert "kennis corpus sync" not in output


def test_kennis_s_reason_and_hints_are_shown_from_whichever_stream_it_used(
    workspace: Path,
    tmp_path: Path,
    agent_calls: list[tuple[list[str], str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """kennis 0.14 printed `context packs`'s refusal on stdout, not stderr
    (concern #37); boepie reads both streams for any kennis command."""
    directory = tmp_path / "bin"
    directory.mkdir()
    executable = directory / "kennis"
    executable.write_text(
        "#!/bin/sh\n"
        'echo "error: no kennis corpus here"\n'
        'echo "  hint: run \\`kennis corpus init\\`"\n'
        "exit 1\n",
        encoding="utf-8",
    )
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr("boepie.kennis_pack._find_kennis", lambda: str(executable))

    exit_code, output = _setup(workspace)

    assert exit_code != 0
    assert "no kennis corpus here" in output
    assert "kennis corpus init" in output
