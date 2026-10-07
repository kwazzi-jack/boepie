"""Tests for `boepie.settings`: the config schema and its three layers.

Every test isolates BOEPIE_CONFIG_DIR to a tmp_path - never touches a
developer's real ~/.config/boepie - and clears any BOEPIE_* variable the
schema knows about, so a developer's own environment cannot change a result.

The schema holds one key, `pipeline.sources`, a list of strings. Properties
of the layering that need a scalar, a bounded or an enumerated field have no
subject until such a key exists.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from boepie import settings


@pytest.fixture(autouse=True)
def _isolated_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config_dir = tmp_path / "config"
    monkeypatch.setenv(settings.CONFIG_DIR_ENV_VAR, str(config_dir))
    for key in settings.known_keys():
        monkeypatch.delenv(settings.env_var_for(key), raising=False)
    return config_dir


def _write_config(config_dir: Path, text: str) -> None:
    config_dir.mkdir(parents=True)
    (config_dir / "config.toml").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


def test_config_path_is_config_dir_slash_config_toml(_isolated_config_dir: Path) -> None:
    assert settings.config_path() == _isolated_config_dir / "config.toml"


def test_config_dir_falls_back_to_platformdirs_without_the_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(settings.CONFIG_DIR_ENV_VAR, raising=False)
    assert settings.config_dir().name == "boepie"


def test_config_file_exists_tracks_the_file(_isolated_config_dir: Path) -> None:
    assert settings.config_file_exists() is False
    settings.create()
    assert settings.config_file_exists() is True


def test_env_var_for_derives_the_variable_name() -> None:
    assert settings.env_var_for("pipeline.sources") == "BOEPIE_PIPELINE_SOURCES"


# ---------------------------------------------------------------------------
# Layering: env > file > default
# ---------------------------------------------------------------------------


def test_the_default_applies_when_no_file_exists() -> None:
    assert settings.get("pipeline.sources") == ["cultcargo::"]


def test_a_file_overrides_the_default(_isolated_config_dir: Path) -> None:
    _write_config(_isolated_config_dir, '[pipeline]\nsources = ["otherlib::"]\n')

    assert settings.get("pipeline.sources") == ["otherlib::"]


def test_an_env_var_beats_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    settings.set_value("pipeline.sources", ["fromfile::"])
    monkeypatch.setenv("BOEPIE_PIPELINE_SOURCES", "fromenv::")

    assert settings.get("pipeline.sources") == ["fromenv::"]


def test_an_unrelated_boepie_env_var_is_not_absorbed_into_a_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BOEPIE_PIPELINE_DISCOVER is deliberately env-only and not part of the
    schema; pydantic-settings' delimiter-splitting source would read it as
    `pipeline.discover`."""
    monkeypatch.setenv("BOEPIE_PIPELINE_DISCOVER", "0")

    assert "discover" not in settings.load().pipeline.model_dump()
    assert settings.get("pipeline.sources") == ["cultcargo::"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_an_invalid_file_value_raises_config_error(_isolated_config_dir: Path) -> None:
    _write_config(_isolated_config_dir, "[pipeline]\nsources = 5\n")

    with pytest.raises(settings.ConfigError) as caught:
        settings.load()

    message = str(caught.value)
    assert "pipeline.sources" in message
    # The message has to name the file, since editing it is the only fix.
    assert str(settings.config_path()) in message


def test_a_malformed_toml_file_raises_config_error(_isolated_config_dir: Path) -> None:
    """A hand-edited file can have a syntax error, not just a bad value -
    `config init` writes a file expecting it to be edited by hand."""
    _write_config(_isolated_config_dir, '[pipeline\nsources = ["cultcargo::"]\n')

    with pytest.raises(settings.ConfigError, match="not valid TOML"):
        settings.load()


# ---------------------------------------------------------------------------
# parse_value / set_value
# ---------------------------------------------------------------------------


def test_parse_value_splits_a_list_setting() -> None:
    parsed = settings.parse_value("pipeline.sources", "cultcargo::,otherlib::")

    assert parsed == ["cultcargo::", "otherlib::"]


def test_set_value_creates_the_config_dir_and_file(_isolated_config_dir: Path) -> None:
    assert not _isolated_config_dir.exists()

    settings.set_value("pipeline.sources", ["otherlib::"])

    assert settings.config_path().is_file()
    assert settings.get("pipeline.sources") == ["otherlib::"]


def test_set_value_preserves_the_users_comments(_isolated_config_dir: Path) -> None:
    """The whole reason for tomlkit over a plain rewrite: a `set` must not
    clobber a user's own comments."""
    _write_config(_isolated_config_dir, '# my own note\n[pipeline]\nsources = ["a::"]\n')

    settings.set_value("pipeline.sources", ["b::"])

    raw = settings.config_path().read_text(encoding="utf-8")
    assert "# my own note" in raw
    assert settings.get("pipeline.sources") == ["b::"]


def test_set_value_overwrites_an_existing_key() -> None:
    settings.set_value("pipeline.sources", ["first::"])
    settings.set_value("pipeline.sources", ["second::"])

    assert settings.get("pipeline.sources") == ["second::"]


def test_set_value_keeps_the_generated_files_comments(_isolated_config_dir: Path) -> None:
    settings.create()

    settings.set_value("pipeline.sources", ["otherlib::"])

    raw = settings.config_path().read_text(encoding="utf-8")
    assert "# boepie configuration." in raw
    assert "# Which stimela libraries the cab and recipe tools read." in raw
    assert settings.get("pipeline.sources") == ["otherlib::"]


# ---------------------------------------------------------------------------
# create / render_default_config
# ---------------------------------------------------------------------------


def test_create_writes_every_known_key(_isolated_config_dir: Path) -> None:
    created = settings.create()

    raw = created.read_text(encoding="utf-8")
    for key in settings.known_keys():
        assert raw.count(f"\n{key.partition('.')[2]} = ") == 1, key
    assert "[pipeline]" in raw


def test_create_writes_values_equal_to_the_defaults(_isolated_config_dir: Path) -> None:
    """The generated file must be a no-op: loading it has to produce exactly
    what the built-in defaults produce, or `config init` would change
    boepie's behaviour just by existing."""
    before = settings.load().model_dump()

    settings.create()

    assert settings.load().model_dump() == before


def test_create_refuses_to_overwrite_without_force(_isolated_config_dir: Path) -> None:
    settings.create()
    settings.set_value("pipeline.sources", ["otherlib::"])

    with pytest.raises(FileExistsError):
        settings.create()

    assert settings.get("pipeline.sources") == ["otherlib::"]


def test_create_with_force_replaces_the_file(_isolated_config_dir: Path) -> None:
    settings.create()
    settings.set_value("pipeline.sources", ["otherlib::"])

    settings.create(force=True)

    assert settings.get("pipeline.sources") == ["cultcargo::"]


def test_render_default_config_documents_each_key(_isolated_config_dir: Path) -> None:
    rendered = settings.render_default_config()

    assert "# Precedence is: environment variable > this file > built-in default." in rendered
    # Every key's description is carried into the file as a comment, so the
    # file is the reference and there is no second place to keep in step.
    for key in settings.known_keys():
        description = settings.field_for(key).description
        assert description, key
        assert description.split()[0] in rendered, key


def test_a_generated_config_file_renders_a_list_setting_as_an_array(
    _isolated_config_dir: Path,
) -> None:
    settings.create()

    raw = settings.config_path().read_text(encoding="utf-8")
    assert 'sources = ["cultcargo::"]' in raw


# ---------------------------------------------------------------------------
# resolve_settings: the provenance behind `config show`
# ---------------------------------------------------------------------------


def test_resolve_settings_reports_default_when_nothing_is_set() -> None:
    by_key = {item.key: item for item in settings.resolve_settings()}

    assert by_key["pipeline.sources"].source == "default"
    assert by_key["pipeline.sources"].value == ["cultcargo::"]


def test_resolve_settings_reports_a_file_value_as_file() -> None:
    settings.set_value("pipeline.sources", ["otherlib::"])

    by_key = {item.key: item for item in settings.resolve_settings()}

    assert by_key["pipeline.sources"].source == "file"


def test_resolve_settings_reports_an_env_value_as_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.set_value("pipeline.sources", ["otherlib::"])
    monkeypatch.setenv("BOEPIE_PIPELINE_SOURCES", "fromenv::")

    by_key = {item.key: item for item in settings.resolve_settings()}

    assert by_key["pipeline.sources"].source == "env"
    assert by_key["pipeline.sources"].env_var == "BOEPIE_PIPELINE_SOURCES"


def test_resolve_settings_covers_every_known_key() -> None:
    assert [item.key for item in settings.resolve_settings()] == settings.known_keys()


# ---------------------------------------------------------------------------
# known_keys / field_for / list settings
# ---------------------------------------------------------------------------


def test_known_keys_are_exactly_the_pipeline_section() -> None:
    assert settings.known_keys() == ["pipeline.sources"]


def test_field_for_rejects_an_unknown_key() -> None:
    with pytest.raises(KeyError):
        settings.field_for("nonsense.key")


def test_is_list_setting_recognises_a_list() -> None:
    assert settings.is_list_setting("pipeline.sources")


def test_a_list_setting_splits_a_comma_separated_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BOEPIE_PIPELINE_SOURCES", "cultcargo::, otherlib.recipes::")

    assert settings.load().pipeline.sources == ["cultcargo::", "otherlib.recipes::"]


def test_a_list_setting_env_var_drops_empty_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BOEPIE_PIPELINE_SOURCES", "cultcargo::,,")

    assert settings.load().pipeline.sources == ["cultcargo::"]


def test_set_value_round_trips_a_list_setting(_isolated_config_dir: Path) -> None:
    settings.set_value("pipeline.sources", ["cultcargo::", "otherlib::"])

    assert settings.get("pipeline.sources") == ["cultcargo::", "otherlib::"]
    raw = settings.config_path().read_text(encoding="utf-8")
    assert "otherlib::" in raw
