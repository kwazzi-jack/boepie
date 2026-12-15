"""The GitHub issue forms ask for what a boepie report needs, in words boepie still uses.

GitHub reads the forms only from the default branch, so a broken form is
found by a user who cannot file an issue. These tests read them as GitHub
would: each file is one YAML mapping with a name, a description and a body
of fields with distinct ids.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from boepie import cli

TEMPLATES = Path(__file__).resolve().parents[1] / ".github" / "ISSUE_TEMPLATE"
FORMS = ("bug_report.yml", "feature_request.yml")


def _form(name: str) -> dict[str, Any]:
    document = yaml.safe_load((TEMPLATES / name).read_text(encoding="utf-8"))
    assert isinstance(document, dict), f"{name} is not a YAML mapping"
    return document


def _fields(name: str) -> list[dict[str, Any]]:
    body = _form(name).get("body")
    assert isinstance(body, list) and body, f"{name} has no body"
    return body


def _field_text(field: dict[str, Any]) -> str:
    attributes = field.get("attributes", {})
    return " ".join(str(attributes.get(key, "")) for key in ("label", "description", "value"))


def test_each_form_has_what_github_requires() -> None:
    for name in FORMS:
        form = _form(name)
        assert form.get("name") and form.get("description"), name
        ids = [field["id"] for field in _fields(name) if "id" in field]
        assert len(ids) == len(set(ids)), f"{name} repeats a field id"
        for field in _fields(name):
            assert field.get("type") in {"markdown", "textarea", "input", "dropdown", "checkboxes"}
            if field["type"] != "markdown":
                assert field.get("id"), f"{name} has a field without an id"


def test_both_forms_take_screenshots() -> None:
    for name in FORMS:
        assert any(
            field["type"] == "textarea"
            and "screenshot" in str(field["attributes"].get("label", "")).lower()
            for field in _fields(name)
        ), f"{name} has no screenshots field"


def test_the_bug_form_asks_for_the_version_and_the_runtime_report() -> None:
    texts = [_field_text(field) for field in _fields("bug_report.yml")]
    required = {
        field["id"]
        for field in _fields("bug_report.yml")
        if field.get("validations", {}).get("required")
    }
    assert any("boepie --version" in text for text in texts)
    assert any("boepie doctor" in text for text in texts)
    assert {"what-happened", "reproduce", "version"} <= required


def test_every_command_a_form_names_exists() -> None:
    commands = set(cli.cli.commands)
    named: set[str] = set()
    for path in TEMPLATES.glob("*.yml"):
        named |= set(re.findall(r"`boepie ([a-z][a-z-]*)", path.read_text(encoding="utf-8")))
    assert named, "the forms name no boepie command"
    assert named <= commands, f"the forms name commands boepie lacks: {sorted(named - commands)}"


def test_the_link_list_points_at_this_repository() -> None:
    config = yaml.safe_load((TEMPLATES / "config.yml").read_text(encoding="utf-8"))
    urls = [link["url"] for link in config["contact_links"]]
    assert urls and all(url.startswith("https://github.com/kwazzi-jack/boepie") for url in urls)
