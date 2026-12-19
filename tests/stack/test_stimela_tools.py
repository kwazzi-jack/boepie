"""Tests for the stimela run tools: validate_recipe, run_recipe.

stimela_run is monkeypatched in all but the real runs at the end - these
are unit tests of the tools' formatting and input handling, not of stimela.
Assertions target the F5 sentinel vocabulary and the SCHEMA-OK disclosure
required by design/interface-spec.md section 3, not exact prose.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from fastmcp.tools import Tool

from boepie.stimela import recipe
from boepie.stimela.recipe import run_recipe, validate_recipe
from boepie.stimela.runner import RunResult


def _ok_result(stdout: str = "dry run was requested, exiting\n") -> RunResult:
    return RunResult(command=["stimela"], stdout=stdout, stderr="", returncode=0)


def _failed_result(stderr: str = "unknown cab 'bogus'\n") -> RunResult:
    return RunResult(command=["stimela"], stdout="", stderr=stderr, returncode=1)


@pytest.fixture
def recipe_file(tmp_path: Path) -> Path:
    path = tmp_path / "image.yml"
    path.write_text("test_recipe:\n  info: throwaway\n")
    return path


@pytest.fixture
def stimela_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every `stimela_run` call's keyword arguments; each call succeeds."""
    calls: list[dict[str, Any]] = []

    def _record(**arguments: Any) -> RunResult:
        calls.append(arguments)
        return _ok_result()

    monkeypatch.setattr(recipe, "stimela_run", _record)
    monkeypatch.setattr(recipe, "find_recipe_logs", lambda _: [])
    return calls


class _InstalledLibrary:
    """A loaded configuration holding one recipe written in a library file."""

    def __init__(self, file: Path) -> None:
        self.file = file

    def recipe_names_all(self) -> list[str]:
        return ["library_recipe", "included_recipe"]

    def recipe_source_file(self, name: str) -> Path | None:
        return self.file if name == "library_recipe" else None


# ---------------------------------------------------------------------------
# What validate_recipe and run_recipe hand to `stimela run`
# ---------------------------------------------------------------------------


def test_validate_recipe_passes_params_to_stimela_as_text(
    stimela_calls: list[dict[str, Any]], recipe_file: Path
):
    validate_recipe(
        recipe="test_recipe",
        source=str(recipe_file),
        params={"ms": "a.ms", "niter": 1000, "scale": 1.5, "flag": True},
    )

    (call,) = stimela_calls
    assert call["params"] == {"ms": "a.ms", "niter": "1000", "scale": "1.5", "flag": "true"}
    assert call["dry_run"] is True
    assert call["recipe_name"] == "test_recipe"


def test_a_library_source_is_handed_to_stimela_unchanged_and_runs_here(
    stimela_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.chdir(tmp_path)

    answer = validate_recipe(recipe="selfcal", source="mylib.recipes::selfcal.yml")

    assert len(stimela_calls) == 1, answer
    (call,) = stimela_calls
    assert call["recipe_yml"] == "mylib.recipes::selfcal.yml"
    assert call["cwd"] == str(tmp_path)
    assert answer.startswith("SCHEMA-OK")


def test_without_a_source_an_installed_recipe_is_found_and_runs_here(
    stimela_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    library_file = tmp_path / "site-packages" / "mylib" / "recipes" / "selfcal.yml"
    working = tmp_path / "work"
    working.mkdir()
    monkeypatch.chdir(working)
    monkeypatch.setattr(recipe, "loaded_config", lambda: _InstalledLibrary(library_file))

    run_recipe(recipe="library_recipe")

    (call,) = stimela_calls
    assert call["recipe_yml"] == str(library_file)
    assert call["recipe_name"] == "library_recipe"
    assert call["cwd"] == str(working)


def test_without_a_source_an_unknown_recipe_is_one_line_naming_list_recipes(
    stimela_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(recipe, "loaded_config", lambda: _InstalledLibrary(tmp_path / "x.yml"))

    answer = validate_recipe(recipe="nope")

    assert answer.startswith("Error:")
    assert "\n" not in answer
    assert "list_recipes" in answer
    assert stimela_calls == []


def test_without_a_source_a_recipe_with_no_file_of_its_own_asks_for_the_source(
    stimela_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(recipe, "loaded_config", lambda: _InstalledLibrary(tmp_path / "x.yml"))

    answer = run_recipe(recipe="included_recipe")

    assert answer.startswith("Error:")
    assert "source" in answer
    assert stimela_calls == []


def test_neither_a_recipe_nor_a_source_is_one_line_error(stimela_calls: list[dict[str, Any]]):
    answer = validate_recipe()
    assert answer.startswith("Error:")
    assert "\n" not in answer
    assert stimela_calls == []


def test_run_recipe_offers_exactly_stimela_s_three_backends():
    schema = Tool.from_function(run_recipe).parameters["properties"]["backend"]
    assert schema["enum"] == ["native", "singularity", "kube"]
    assert schema["default"] == "native"


# ---------------------------------------------------------------------------
# validate_recipe: sentinel vocabulary and the "not checked" disclosure
# ---------------------------------------------------------------------------


def test_validate_recipe_success_is_schema_ok_not_valid(
    monkeypatch: pytest.MonkeyPatch, recipe_file: Path
):
    monkeypatch.setattr(recipe, "stimela_run", lambda **_: _ok_result())
    monkeypatch.setattr(recipe, "find_recipe_logs", lambda _: [])

    result = validate_recipe(source=str(recipe_file))

    lines = result.splitlines()
    assert lines[0] == "SCHEMA-OK"
    assert "VALID" not in result


def test_validate_recipe_success_discloses_what_was_not_checked(
    monkeypatch: pytest.MonkeyPatch, recipe_file: Path
):
    monkeypatch.setattr(recipe, "stimela_run", lambda **_: _ok_result())
    monkeypatch.setattr(recipe, "find_recipe_logs", lambda _: [])

    result = validate_recipe(source=str(recipe_file))

    assert "checked: cab names, parameter names, required parameters" in result
    assert (
        "not checked: input file existence, {substitution} resolvability, "
        "container availability" in result
    )


def test_validate_recipe_failure_is_failed_not_invalid(
    monkeypatch: pytest.MonkeyPatch, recipe_file: Path
):
    monkeypatch.setattr(recipe, "stimela_run", lambda **_: _failed_result())
    monkeypatch.setattr(recipe, "find_recipe_logs", lambda _: [])

    result = validate_recipe(source=str(recipe_file))

    assert result.startswith("FAILED")
    assert "INVALID" not in result


def test_validate_recipe_source_kept_relative_as_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, recipe_file: Path
):
    monkeypatch.setattr(recipe, "stimela_run", lambda **_: _ok_result())
    monkeypatch.setattr(recipe, "find_recipe_logs", lambda _: [])
    monkeypatch.chdir(tmp_path)

    result = validate_recipe(source="image.yml")

    assert "source: image.yml" in result
    assert str(tmp_path) not in result


def test_validate_recipe_missing_file_is_one_line_error():
    result = validate_recipe(source="/no/such/recipe.yml")
    assert result.startswith("Error:")
    assert "\n" not in result


# ---------------------------------------------------------------------------
# run_recipe: sentinel vocabulary
# ---------------------------------------------------------------------------


def test_run_recipe_success_is_ok_not_success(monkeypatch: pytest.MonkeyPatch, recipe_file: Path):
    monkeypatch.setattr(recipe, "stimela_run", lambda **_: _ok_result("done\n"))
    monkeypatch.setattr(recipe, "find_recipe_logs", lambda _: [])

    result = run_recipe(source=str(recipe_file))

    assert result.splitlines()[0] == "OK"
    assert "SUCCESS" not in result


def test_run_recipe_failure_is_failed(monkeypatch: pytest.MonkeyPatch, recipe_file: Path):
    monkeypatch.setattr(recipe, "stimela_run", lambda **_: _failed_result())
    monkeypatch.setattr(recipe, "find_recipe_logs", lambda _: [])

    result = run_recipe(source=str(recipe_file))

    assert result.startswith("FAILED")


def test_run_recipe_missing_file_is_one_line_error():
    result = run_recipe(source="/no/such/recipe.yml")
    assert result.startswith("Error:")
    assert "\n" not in result


def test_run_recipe_reports_log_paths(monkeypatch: pytest.MonkeyPatch, recipe_file: Path):
    log_path = recipe_file.parent / "log-test.txt"
    monkeypatch.setattr(recipe, "stimela_run", lambda **_: _ok_result())
    monkeypatch.setattr(recipe, "find_recipe_logs", lambda _: [log_path])

    result = run_recipe(source=str(recipe_file))

    assert str(log_path) in result


# ---------------------------------------------------------------------------
# A real dry run with params (#23): stimela, not a stand-in, must accept them
# ---------------------------------------------------------------------------

_NEEDS_A_MESSAGE = (
    "cabs:\n"
    "  boepie-say:\n"
    "    command: echo\n"
    "    inputs:\n"
    "      message: {dtype: str, required: true, policies: {positional: true}}\n"
    "\n"
    "say-something:\n"
    "  info: one native step whose message the caller gives\n"
    "  inputs:\n"
    "    message: {dtype: str, required: true}\n"
    "  steps:\n"
    "    say:\n"
    "      cab: boepie-say\n"
    "      params: {message: =recipe.message}\n"
)


def test_a_real_dry_run_fails_without_a_required_param_and_passes_with_it(tmp_path: Path):
    source = tmp_path / "say.yml"
    source.write_text(_NEEDS_A_MESSAGE)

    without = validate_recipe(recipe="say-something", source=str(source))
    given = validate_recipe(recipe="say-something", source=str(source), params={"message": "hello"})

    assert without.startswith("FAILED"), without[:300]
    assert given.startswith("SCHEMA-OK"), given[:600]


# ---------------------------------------------------------------------------
# Centring padding (GitHub #28)
#
# stimela runs 2000 columns wide so log lines do not wrap, and rich centres
# its profiling tables in that width: every table line arrived with about a
# thousand leading spaces.
# ---------------------------------------------------------------------------

_PADDING = " " * 993


def test_a_centred_block_is_moved_to_the_left_margin_keeping_its_alignment():
    text = "\n".join(
        [
            "2026-12-15 17:00:00 STIMELA INFO: running step say",
            "        an indented continuation line",
            _PADDING + "    caption over the tables    " + _PADDING,
            _PADDING + "+-----+ +----+",
            _PADDING + "| a   | | b  |",
            "2026-12-15 17:00:01 STIMELA INFO: done",
        ]
    )

    assert recipe._clean_lines(text) == [
        "2026-12-15 17:00:00 STIMELA INFO: running step say",
        "        an indented continuation line",
        "    caption over the tables",
        "+-----+ +----+",
        "| a   | | b  |",
        "2026-12-15 17:00:01 STIMELA INFO: done",
    ]


@pytest.mark.xfail(
    sys.version_info >= (3, 14),
    reason=(
        "stimela 2.2.0rc1 cannot run a recipe on Python 3.14: asyncio.get_event_loop() "
        "raises in xrun_asyncio (caracal-pipeline/stimela#619, fixed on master by #620, "
        "unreleased). Strict, so a fixed stimela turns this into a failure to remove."
    ),
    strict=True,
)
def test_a_real_run_answers_without_centring_padding(tmp_path: Path):
    recipe = tmp_path / "echo.yml"
    recipe.write_text(
        "cabs:\n"
        "  boepie-say:\n"
        "    command: echo\n"
        "    inputs:\n"
        "      message: {dtype: str, required: true, policies: {positional: true}}\n"
        "\n"
        "say-hello:\n"
        "  info: one native step\n"
        "  steps:\n"
        "    say:\n"
        "      cab: boepie-say\n"
        "      params: {message: hello}\n"
    )

    output = run_recipe(recipe="say-hello", source=str(recipe), backend="native")

    lines = output.splitlines()
    assert output.startswith("OK"), output[:300]
    assert max(len(line) - len(line.lstrip(" ")) for line in lines) <= 100
    assert any(line.lstrip().startswith("\u2502 say-hello") for line in lines)
