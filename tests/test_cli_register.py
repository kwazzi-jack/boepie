"""`boepie register`: point an agent at this boepie, or check that one is.

Every agent is reported present and none is spawned (`_agents_installed`), so
what the machine running the suite has installed cannot change what is
tested, and no test edits a real user's agent configuration.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

import pytest
from click.testing import CliRunner, Result

from boepie import cli


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _installed_except(*absent: str) -> Callable[[str], str | None]:
    """PATH lookup reporting every agent installed but the named ones."""
    return lambda name: None if name in absent else f"/usr/bin/{name}"


@pytest.fixture(autouse=True)
def _agents_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every agent present, and none of them actually spawned.

    Whether `claude` or `codex` happens to be installed on the machine
    running the suite must not change what these tests exercise, and no test
    may shell out to a real agent and edit that user's configuration - so
    spawning is an error rather than merely unstubbed.
    """

    def unexpected(argv: list[str], **_: object) -> NoReturn:
        raise AssertionError(f"a test spawned {argv}")

    # Only the agents boepie configures by writing a file. Every CLI-driven
    # one is absent by default, so a test cannot spawn a real agent by
    # forgetting to say otherwise - the guard above turns that into an error
    # rather than a config edit on the machine running the suite.
    monkeypatch.setattr(
        "boepie.mcp_config.shutil.which",
        _installed_except("claude", "codex", "gemini"),
    )
    monkeypatch.setattr("boepie.mcp_config.subprocess.run", unexpected)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    directory = tmp_path / "workspace"
    directory.mkdir()
    return directory


def _run(runner: CliRunner, workspace: Path, *extra: str) -> Result:
    return runner.invoke(cli.cli, ["register", "--directory", str(workspace), *extra])


def test_the_registered_command_is_the_running_installations_own(
    runner: CliRunner, workspace: Path
) -> None:
    """The whole point of the step: the config has to name the venv boepie
    and stimela share, not whichever boepie a PATH lookup would find."""
    _run(runner, workspace)

    config = json.loads((workspace / ".mcp.json").read_text(encoding="utf-8"))
    entry = config["mcpServers"]["boepie"]
    assert entry["command"] == cli.server_command()[0]
    assert entry["args"] == cli.server_command()[1:]
    assert Path(entry["command"]).is_absolute()


def test_a_default_run_registers_no_user_level_config(
    runner: CliRunner, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """codex and gemini edit configuration outside this workspace through
    another program, which is more than a default should do unasked."""
    spawned: list[str] = []
    monkeypatch.setattr(
        cli,
        "apply_target",
        lambda name, directory, command, force: (
            spawned.append(name) or cli.TargetResult(name, "skipped")
        ),
    )

    _run(runner, workspace)

    assert spawned == list(cli.DEFAULT_TARGETS)
    assert "codex" not in spawned and "gemini" not in spawned


def test_two_agents_reading_one_file_are_reported_once_each(
    runner: CliRunner, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code and Copilot CLI both read `.mcp.json`. Writing it twice
    would be a lie about what happened; saying nothing would hide that
    Copilot is covered."""
    import subprocess

    def fake_run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        # `mcp get` says absent, `mcp add` succeeds - see test_mcp_config.
        return subprocess.CompletedProcess(argv, 1 if argv[2] == "get" else 0, "", "")

    monkeypatch.setattr("boepie.mcp_config.shutil.which", _installed_except())
    monkeypatch.setattr("boepie.mcp_config.subprocess.run", fake_run)

    result = _run(runner, workspace)

    # One line names every agent that can now launch boepie, and the detail
    # lines name each file written - so one `.mcp.json` under two agent names
    # shows the sharing without needing a sentence to explain it away.
    assert "Registered boepie with claude, copilot, vscode" in result.output
    assert result.output.count(".mcp.json") == 1


def test_an_agent_that_is_not_installed_is_reported_not_configured(
    runner: CliRunner, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is written for a tool the user does not have - the report is a
    claim about what will now work, not a list of files touched."""
    monkeypatch.setattr("boepie.mcp_config.shutil.which", lambda name: None)

    result = _run(runner, workspace)

    assert result.exit_code == 0, result.output
    assert "not installed" in result.output
    assert not (workspace / ".mcp.json").exists()
    assert not (workspace / ".vscode").exists()


def test_naming_an_absent_agent_explicitly_still_reports_it_absent(
    runner: CliRunner, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Being told it is not there is the useful answer; writing config for it
    anyway is what asking would otherwise have to mean."""
    monkeypatch.setattr("boepie.mcp_config.shutil.which", _installed_except("gemini"))

    result = _run(runner, workspace, "--agents", "gemini")

    assert result.exit_code == 0, result.output
    assert "gemini" in result.output and "not installed" in result.output


def test_agents_that_were_not_asked_for_are_not_mentioned(
    runner: CliRunner, workspace: Path
) -> None:
    """A run used to close by naming every agent boepie knows and did not
    touch, each with a sentence about what it is, followed by a JSON block to
    paste. That is help text in the middle of a report: it made the tail of a
    successful run longer than the run, and none of it was about what
    happened. `--agents` and `--help` carry it instead."""
    result = _run(runner, workspace)

    assert result.exit_code == 0, result.output
    assert "not registered" not in result.output
    assert "codex" not in result.output
    assert "gemini" not in result.output
    assert '"boepie"' not in result.output


def test_a_definition_to_paste_appears_only_when_registration_fails(
    runner: CliRunner, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paste-in block is still the right answer to "boepie could not do
    this for me" - it is just no longer the answer to a question nobody
    asked. It appears when, and only when, a registration actually failed."""
    monkeypatch.setattr(
        cli,
        "apply_target",
        lambda name, directory, command, force: cli.TargetResult(
            name, "failed", None, "permission denied"
        ),
    )

    result = _run(runner, workspace)

    assert "could not register" in result.output
    assert "permission denied" in result.output
    assert '"boepie"' in result.output


# ---------------------------------------------------------------------------
# register: its own command, and able to check itself
# ---------------------------------------------------------------------------


def test_register_writes_the_workspace_configs(runner: CliRunner, workspace: Path) -> None:
    result = runner.invoke(cli.cli, ["register", "--directory", str(workspace)])

    assert result.exit_code == 0, result.output
    assert (workspace / ".mcp.json").is_file()
    assert (workspace / ".vscode" / "mcp.json").is_file()


def test_register_check_reports_an_unregistered_workspace_and_exits_non_zero(
    runner: CliRunner, workspace: Path
) -> None:
    """Usable as a precondition in a script, the way `black --check` is."""
    result = runner.invoke(cli.cli, ["register", "--check-only", "--directory", str(workspace)])

    assert result.exit_code != 0
    assert "not registered" in result.output
    assert "boepie register" in result.output
    # It changed nothing on its way to saying so.
    assert not (workspace / ".mcp.json").exists()


def test_register_check_passes_once_registered(runner: CliRunner, workspace: Path) -> None:
    runner.invoke(cli.cli, ["register", "--directory", str(workspace)])

    result = runner.invoke(cli.cli, ["register", "--check-only", "--directory", str(workspace)])

    assert result.exit_code == 0, result.output
    assert "points at this boepie" in result.output


def test_register_check_catches_a_registration_pointing_elsewhere(
    runner: CliRunner, workspace: Path
) -> None:
    """The failure this command exists for. boepie's pipeline tools drive
    stimela's config chain in-process, so a registration naming a boepie in
    another venv - one installed as an isolated tool, or left behind by a
    rebuilt environment - starts cleanly and then sees zero cabs. The agent
    lists no boepie tools and explains nothing.
    """
    runner.invoke(cli.cli, ["register", "--directory", str(workspace)])
    config_path = workspace / ".mcp.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["mcpServers"]["boepie"]["command"] = "/elsewhere/bin/boepie"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    result = runner.invoke(
        cli.cli,
        ["register", "--check-only", "--agents", "copilot", "--directory", str(workspace)],
    )

    assert result.exit_code != 0
    assert "points somewhere else" in result.output
    # Names the venv it actually points at, not only that it is wrong.
    assert "/elsewhere/bin/boepie" in result.output
    # And names --force, because plain `register` leaves an existing entry.
    assert "boepie register --force" in result.output


def test_register_check_does_not_claim_a_cli_only_agent_is_correct(
    runner: CliRunner, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """codex and gemini can be asked *whether* they know the server but not
    *what* they would launch, so `opaque` is its own answer. Calling it
    `current` would be the same unfounded claim `--check` exists to catch."""
    monkeypatch.setattr("boepie.mcp_config.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "boepie.mcp_config.subprocess.run",
        lambda *a, **k: __import__("subprocess").CompletedProcess(a[0], 0, "", ""),
    )

    result = runner.invoke(
        cli.cli,
        ["register", "--check-only", "--agents", "codex", "--directory", str(workspace)],
    )

    assert result.exit_code == 0, result.output
    assert "does not say with which boepie" in result.output
    assert "points at this boepie" not in result.output
