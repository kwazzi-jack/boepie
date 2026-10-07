"""`boepie.config`: the environment variables the pipeline tools read.

There is no config file. A library that discovery cannot see is named in
`BOEPIE_PIPELINE_SOURCES`, until the workspace's `boepie.toml` gives it a
home.
"""

from __future__ import annotations

import pytest

from boepie.config import pipeline_sources_from


def test_without_the_variable_cult_cargo_is_configured() -> None:
    """So that discovery switched off still leaves a catalogue."""
    assert pipeline_sources_from({}) == ["cultcargo::"]


def test_the_variable_is_a_comma_separated_list() -> None:
    environment = {"BOEPIE_PIPELINE_SOURCES": "cultcargo::, otherlib.recipes::"}

    assert pipeline_sources_from(environment) == ["cultcargo::", "otherlib.recipes::"]


def test_empty_items_are_dropped() -> None:
    assert pipeline_sources_from({"BOEPIE_PIPELINE_SOURCES": "cultcargo::,, ,"}) == ["cultcargo::"]


def test_a_variable_naming_nothing_configures_nothing() -> None:
    """Set but empty is a choice - discovery alone - not a request for the
    default."""
    assert pipeline_sources_from({"BOEPIE_PIPELINE_SOURCES": ""}) == []


def test_an_empty_catalogue_names_the_variable_that_configures_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fix an agent is given must exist: there is no `boepie config`."""
    from boepie.pipeline import cabs

    class _Loaded:
        skipped_sources: tuple[str, ...] = ()

    monkeypatch.setattr(cabs, "loaded_config", _Loaded)
    monkeypatch.setattr(cabs, "list_cabs_with_info", lambda config: [])

    message = cabs.list_cabs()

    assert "BOEPIE_PIPELINE_SOURCES" in message
    assert "boepie config" not in message
