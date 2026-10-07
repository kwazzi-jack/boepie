"""Tests for the `boepie config` CLI commands (create, path, show, get, set).

Isolates BOEPIE_CONFIG_DIR to a tmp_path, mirroring how tests/test_settings.py
isolates the same env var - never touches a developer's real config file - and
clears the schema's own BOEPIE_* variables so a developer's environment cannot
change a result.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import tomlkit
from click.testing import CliRunner

from boepie import cli, settings


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def _isolated_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config_dir = tmp_path / "config"
    monkeypatch.setenv(settings.CONFIG_DIR_ENV_VAR, str(config_dir))
    for key in settings.known_keys():
        monkeypatch.delenv(settings.env_var_for(key), raising=False)
    return config_dir


# ---------------------------------------------------------------------------
# config init
# ---------------------------------------------------------------------------


def test_config_create_writes_a_full_default_file(
    runner: CliRunner, _isolated_config_dir: Path
) -> None:
    result = runner.invoke(cli.cli, ["config", "init"])

    assert result.exit_code == 0, result.output
    config_file = _isolated_config_dir / "config.toml"
    assert config_file.is_file()
    raw = config_file.read_text(encoding="utf-8")
    assert "[pipeline]" in raw
    assert 'sources = ["cultcargo::"]' in raw


def test_config_create_refuses_an_existing_file(runner: CliRunner) -> None:
    runner.invoke(cli.cli, ["config", "init"])
    settings.set_value("pipeline.sources", ["otherlib::"])

    result = runner.invoke(cli.cli, ["config", "init"])

    assert result.exit_code != 0
    assert "--force" in result.output
    # The refusal has to actually protect the file.
    assert settings.get("pipeline.sources") == ["otherlib::"]


def test_config_create_force_overwrites(runner: CliRunner) -> None:
    runner.invoke(cli.cli, ["config", "init"])
    settings.set_value("pipeline.sources", ["otherlib::"])

    result = runner.invoke(cli.cli, ["config", "init", "--force"])

    assert result.exit_code == 0, result.output
    assert settings.get("pipeline.sources") == ["cultcargo::"]


def test_config_create_output_does_not_change_resolved_settings(runner: CliRunner) -> None:
    """Creating the file must be a no-op for behaviour - it only makes the
    defaults explicit."""
    before = settings.load().model_dump()

    result = runner.invoke(cli.cli, ["config", "init"])

    assert result.exit_code == 0, result.output
    assert settings.load().model_dump() == before


# ---------------------------------------------------------------------------
# config path
# ---------------------------------------------------------------------------


def test_config_path_prints_the_config_file_path(
    runner: CliRunner, _isolated_config_dir: Path
) -> None:
    result = runner.invoke(cli.cli, ["config", "path"])

    assert result.exit_code == 0, result.output
    assert str(_isolated_config_dir / "config.toml") in result.output


def test_config_path_warns_when_the_file_does_not_exist(runner: CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "path"])

    assert result.exit_code == 0, result.output
    assert "warning: no config file yet" in result.output
    assert "hint: run `boepie config init`" in result.output


def test_config_path_does_not_warn_once_the_file_exists(runner: CliRunner) -> None:
    runner.invoke(cli.cli, ["config", "init"])

    result = runner.invoke(cli.cli, ["config", "path"])

    assert "no config file yet" not in result.output


# ---------------------------------------------------------------------------
# config show
# ---------------------------------------------------------------------------


def test_config_show_prints_section_headers_and_defaults(runner: CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "show"])

    assert result.exit_code == 0, result.output
    # Regression guard: rich.Console.print() parses '[pipeline]' as markup
    # (an unknown style tag) unless the command disables it - this must
    # actually appear in the rendered output, not be silently swallowed.
    assert "[pipeline]" in result.output
    assert 'sources = ["cultcargo::"]' in result.output


def test_config_show_warns_when_no_file_backs_the_values(runner: CliRunner) -> None:
    """The complaint this answers: `config show` printing a full config gives
    no hint that nothing on disk backs it.

    A `warning:`, not a commented line inside the TOML: a comment among the
    settings reads as part of the config rather than as an answer to "why is
    none of this in my file".
    """
    result = runner.invoke(cli.cli, ["config", "show"])

    assert result.exit_code == 0, result.output
    assert "warning: no config file yet" in result.stderr
    assert "hint: run `boepie config init`" in result.stderr
    assert "# default" in result.stdout


def test_config_show_warns_after_the_settings_not_before_them(
    runner: CliRunner,
) -> None:
    """`config show` can print many lines, so a warning at the top is
    scrolled off by its own output. A terminal leaves the reader at the
    bottom, which is where the one line they have to act on belongs."""
    result = runner.invoke(cli.cli, ["config", "show"])

    assert result.exit_code == 0, result.output
    combined = result.output
    assert combined.index("[pipeline]") < combined.index("warning: no config file")


def test_config_show_keeps_the_warning_out_of_its_toml(runner: CliRunner) -> None:
    """stdout here is valid TOML by design, so `boepie config show >
    config.toml` has to stay parseable on a machine with no config file -
    which is exactly the machine most likely to run it."""
    result = runner.invoke(cli.cli, ["config", "show"])

    assert result.exit_code == 0, result.output
    assert "warning:" not in result.stdout
    assert "hint:" not in result.stdout
    assert tomlkit.parse(result.stdout)["pipeline"]["sources"] == ["cultcargo::"]


def test_config_show_no_sources_still_warns(runner: CliRunner) -> None:
    """`--sources` annotates where each value came from; whether a file backs
    any of them is a fact about the run, so turning the annotations off must
    not turn it off too."""
    result = runner.invoke(cli.cli, ["config", "show", "--no-sources"])

    assert result.exit_code == 0, result.output
    assert "warning: no config file yet" in result.stderr
    assert "#" not in result.stdout


def test_config_show_does_not_warn_once_the_file_exists(runner: CliRunner) -> None:
    runner.invoke(cli.cli, ["config", "init"])

    result = runner.invoke(cli.cli, ["config", "show"])

    assert "no config file yet" not in result.output


def test_config_show_marks_file_backed_values(runner: CliRunner) -> None:
    settings.set_value("pipeline.sources", ["otherlib::"])

    result = runner.invoke(cli.cli, ["config", "show"])

    assert result.exit_code == 0, result.output
    assert 'sources = ["otherlib::"]  # file' in result.output
    assert "No config file yet" not in result.output


def test_config_show_names_the_variable_behind_an_env_backed_value(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BOEPIE_PIPELINE_SOURCES", "fromenv::")

    result = runner.invoke(cli.cli, ["config", "show"])

    assert result.exit_code == 0, result.output
    assert 'sources = ["fromenv::"]  # BOEPIE_PIPELINE_SOURCES' in result.output


def test_config_show_no_sources_prints_plain_toml(runner: CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "show", "--no-sources"])

    assert result.exit_code == 0, result.output
    assert "#" not in result.output
    assert 'sources = ["cultcargo::"]' in result.output


# ---------------------------------------------------------------------------
# config get
# ---------------------------------------------------------------------------


def test_config_get_prints_the_resolved_value(runner: CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "get", "pipeline.sources"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "['cultcargo::']"


def test_config_get_source_reports_the_layer(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BOEPIE_PIPELINE_SOURCES", "fromenv::")

    result = runner.invoke(cli.cli, ["config", "get", "pipeline.sources", "--source"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == "['fromenv::'] (BOEPIE_PIPELINE_SOURCES)"


def test_config_get_rejects_an_unknown_key(runner: CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "get", "nonsense.key"])

    assert result.exit_code != 0
    assert "unknown config key" in result.output


# ---------------------------------------------------------------------------
# config set
# ---------------------------------------------------------------------------


def test_config_set_writes_and_get_reads_it_back(runner: CliRunner) -> None:
    set_result = runner.invoke(cli.cli, ["config", "set", "pipeline.sources", "a::,b::"])
    assert set_result.exit_code == 0, set_result.output

    get_result = runner.invoke(cli.cli, ["config", "get", "pipeline.sources"])
    assert get_result.output.strip() == "['a::', 'b::']"


def test_config_set_rejects_an_unknown_key(runner: CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "set", "nonsense.key", "1"])

    assert result.exit_code != 0
    assert "unknown config key" in result.output


def test_config_set_rejects_a_value_the_schema_refuses(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bad value must be caught before it reaches the file, or every
    later command fails on a file the user cannot easily connect to this.
    `pipeline.sources` accepts any list of strings, so the refusal is forced
    by a schema that rejects one."""

    def refuse(key: str, raw: str) -> list[str]:
        raise settings.ConfigError(f"{key}: refused")

    monkeypatch.setattr(settings, "parse_value", refuse)

    result = runner.invoke(cli.cli, ["config", "set", "pipeline.sources", "a::"])

    assert result.exit_code != 0
    assert "pipeline.sources: refused" in result.output
    assert not settings.config_file_exists()


def test_config_set_notes_that_it_created_the_file(runner: CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "set", "pipeline.sources", "a::"])

    assert result.exit_code == 0, result.output
    assert "boepie config init" in result.output


def test_config_set_warns_when_an_env_var_shadows_the_write(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Silently writing a value the environment overrides is exactly the
    confusion `config show`'s sources exist to prevent."""
    monkeypatch.setenv("BOEPIE_PIPELINE_SOURCES", "fromenv::")

    result = runner.invoke(cli.cli, ["config", "set", "pipeline.sources", "fromfile::"])

    assert result.exit_code == 0, result.output
    # Substrings chosen to survive rich's line wrapping of the prose between them.
    assert "BOEPIE_PIPELINE_SOURCES" in result.output
    assert "'fromenv::'" in result.output
    assert settings.get("pipeline.sources") == ["fromenv::"]


def test_config_set_preserves_a_bracketed_value_through_rich_markup(runner: CliRunner) -> None:
    """Regression guard for the same markup-escaping issue as config show:
    the confirmation message must not swallow a literal '[' in the value."""
    result = runner.invoke(cli.cli, ["config", "set", "pipeline.sources", "lib[extra]::"])

    assert result.exit_code == 0, result.output
    assert "lib[extra]::" in result.output
    assert settings.get("pipeline.sources") == ["lib[extra]::"]


# ---------------------------------------------------------------------------
# help / structure
# ---------------------------------------------------------------------------


def test_config_group_help_lists_subcommands(runner: CliRunner) -> None:
    result = runner.invoke(cli.cli, ["config", "--help"])

    assert result.exit_code == 0
    for subcommand in ("init", "path", "show", "get", "set"):
        assert subcommand in result.output


def test_top_level_help_lists_config(runner: CliRunner) -> None:
    result = runner.invoke(cli.cli, ["--help"])

    assert result.exit_code == 0
    assert "config" in result.output
