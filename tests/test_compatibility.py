"""The compatibility table: known upstream problems, matched and advised, never refused.

The stack is the workspace's, and boepie's table may be out of date in
either direction, so a match adds advice to an answer and never replaces
it (plan, milestone 3). A version string alone cannot tell scabha's fixed
fork from the broken release - both call themselves 2.2.0rc4 (#42) - so a
match needs the install source too.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
from fastmcp import Client

from boepie.kennis_pack import KennisNotInstalled
from boepie.runtime.availability import (
    EXPECTED_PRERELEASES,
    STIMELA,
    TOOL_GROUPS,
    RequiredPackage,
    ToolGroup,
)
from boepie.runtime.compatibility import (
    KNOWN_PROBLEMS,
    FromDirectory,
    FromGit,
    FromIndex,
    InstalledPackage,
    InstalledVersion,
    KnownProblem,
    advice_text,
    installed_package,
    matching_problems,
    unexpected_prereleases,
)
from boepie.runtime.status import status_report
from boepie.server import create_server

ROOT = Path(__file__).resolve().parents[1]


def _fake_distribution(
    site: Path, name: str, version: str, direct_url: dict[str, object] | None
) -> None:
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    if direct_url is not None:
        (info / "direct_url.json").write_text(json.dumps(direct_url))


def test_a_distribution_without_a_direct_url_came_from_an_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_distribution(tmp_path, "boepie-test-indexed", "1.0", None)
    monkeypatch.syspath_prepend(str(tmp_path))

    assert installed_package("boepie-test-indexed") == InstalledPackage(
        "boepie-test-indexed", "1.0", FromIndex()
    )


def test_a_git_install_is_read_with_its_url_and_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_distribution(
        tmp_path,
        "boepie-test-forked",
        "2.2.0rc4",
        {
            "url": "https://github.com/someone/fork.git",
            "vcs_info": {"vcs": "git", "commit_id": "43af1f135b244a40dd52b7176c314f46a4535deb"},
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    found = installed_package("boepie-test-forked")

    assert found is not None
    assert found.source == FromGit(
        "https://github.com/someone/fork.git", "43af1f135b244a40dd52b7176c314f46a4535deb"
    )


def test_a_local_directory_install_is_read_as_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_distribution(
        tmp_path,
        "boepie-test-local",
        "0.1",
        {"url": "file:///home/someone/checkout", "dir_info": {"editable": True}},
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    found = installed_package("boepie-test-local")

    assert found is not None
    assert found.source == FromDirectory("file:///home/someone/checkout", editable=True)


def test_a_distribution_that_is_not_installed_is_none() -> None:
    assert installed_package("boepie-test-no-such-distribution") is None


def _lookup(*packages: InstalledPackage) -> Callable[[str], InstalledPackage | None]:
    table = {package.distribution: package for package in packages}
    return table.get


def test_the_released_scabha_and_cult_cargo_both_match() -> None:
    lookup = _lookup(
        InstalledPackage("scabha", "2.2.0rc4", FromIndex()),
        InstalledPackage("cult-cargo", "0.3.0rc0", FromIndex()),
    )

    matched = {match.problem.distribution for match in matching_problems(lookup)}

    assert matched == {"scabha", "cult-cargo"}


def test_the_forks_match_nothing_although_their_versions_are_the_released_ones() -> None:
    lookup = _lookup(
        InstalledPackage(
            "scabha", "2.2.0rc4", FromGit("https://github.com/x/scabha.git", "43af1f1")
        ),
        InstalledPackage(
            "cult-cargo", "0.3.0rc0", FromGit("https://github.com/x/cult-cargo.git", "875f3bc")
        ),
    )

    assert matching_problems(lookup) == ()


def test_a_version_outside_an_entry_matches_nothing() -> None:
    lookup = _lookup(InstalledPackage("scabha", "2.2.0", FromIndex()))

    assert matching_problems(lookup) == ()


def test_every_entry_says_what_fixes_it_and_what_retires_it() -> None:
    assert KNOWN_PROBLEMS
    for problem in KNOWN_PROBLEMS:
        assert problem.versions and problem.problem and problem.fix and problem.retired_when


def test_the_advice_names_the_package_its_source_the_fix_and_the_retirement() -> None:
    lookup = _lookup(InstalledPackage("scabha", "2.2.0rc4", FromIndex()))
    (match,) = matching_problems(lookup)

    text = advice_text((match,))

    assert "scabha 2.2.0rc4" in text
    assert "package index" in text
    assert match.problem.fix in text
    assert match.problem.retired_when in text


def _sources() -> dict[str, dict[str, str]]:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        sources: dict[str, dict[str, str]] = tomllib.load(handle)["tool"]["uv"]["sources"]
    return sources


@pytest.mark.parametrize("distribution", ["scabha", "cult-cargo"])
def test_the_stimela_install_command_pins_the_forks_boepie_itself_uses(distribution: str) -> None:
    """#41: the command must not resolve to the released pair that cannot load cult-cargo."""
    source = _sources()[distribution]

    assert f'"{distribution} @ git+{source["git"]}@{source["rev"]}"' in STIMELA.install_command


def test_the_status_report_lists_a_match_under_compatibility() -> None:
    lookup = _lookup(InstalledPackage("cult-cargo", "0.3.0rc0", FromIndex()))
    matches = matching_problems(lookup)

    report = status_report((), KennisNotInstalled(), matches, prereleases=())

    section = report.split("\ncompatibility\n", 1)[1]
    assert "cult-cargo 0.3.0rc0" in section
    assert matches[0].problem.fix in section


def test_the_status_report_says_when_nothing_matched() -> None:
    report = status_report((), KennisNotInstalled(), (), prereleases=())

    assert "\ncompatibility\nno known problem" in report


async def test_a_tool_whose_group_has_a_known_problem_still_answers_and_carries_the_advice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "boepie_test_advised_tools.py").write_text(
        "def echo(text: str) -> str:\n    return f'echo {text}'\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    group = ToolGroup(
        name="advised",
        modules=("boepie_test_advised_tools",),
        tools=("echo",),
        packages=(RequiredPackage(import_name="json", distribution="json"),),
        install_command="uv add json",
    )
    problem = KnownProblem(
        group="advised",
        distribution="fake",
        versions=("1.0",),
        problem="It breaks.",
        fix="Install the other one.",
        retired_when="fake 1.1 is released",
    )
    matches = matching_problems(_lookup(InstalledPackage("fake", "1.0", FromIndex())), (problem,))

    server = create_server(groups=(group,), matches=matches)
    async with Client(server) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
        result = await client.call_tool("echo", {"text": "hello"}, raise_on_error=False)
    text = "\n".join(str(getattr(block, "text", block)) for block in result.content)

    assert "text" in tools["echo"].input_schema["properties"]
    assert text.startswith("echo hello")
    assert "Install the other one." in text


async def test_a_tool_outside_the_problem_s_group_carries_no_advice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "boepie_test_unadvised_tools.py").write_text(
        "def echo_two(text: str) -> str:\n    return f'echo {text}'\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    group = ToolGroup(
        name="other",
        modules=("boepie_test_unadvised_tools",),
        tools=("echo_two",),
        packages=(RequiredPackage(import_name="json", distribution="json"),),
        install_command="uv add json",
    )
    problem = KnownProblem(
        group="advised",
        distribution="fake",
        versions=("1.0",),
        problem="It breaks.",
        fix="Install the other one.",
        retired_when="fake 1.1 is released",
    )
    matches = matching_problems(_lookup(InstalledPackage("fake", "1.0", FromIndex())), (problem,))

    async with Client(create_server(groups=(group,), matches=matches)) as client:
        result = await client.call_tool("echo_two", {"text": "hello"}, raise_on_error=False)
    text = "\n".join(str(getattr(block, "text", block)) for block in result.content)

    assert text == "echo hello"


def test_a_fix_shared_by_two_matches_is_given_once() -> None:
    lookup = _lookup(
        InstalledPackage("scabha", "2.2.0rc4", FromIndex()),
        InstalledPackage("cult-cargo", "0.3.0rc0", FromIndex()),
    )
    matches = matching_problems(lookup)

    text = advice_text(matches)

    assert text.count("Known problem:") == 2
    assert text.count(matches[0].problem.fix) == 1


# ---------------------------------------------------------------------------
# Pre-releases (GitHub #20)
#
# `--prerelease=allow` let uv lock pre-releases of unrelated packages
# (numpy 2.6.0rc1 in one workspace), and a locked version persists after the
# flag is gone. The explicit `>=2.2.0rc1` is enough for stimela.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group", TOOL_GROUPS, ids=lambda group: group.name)
def test_no_install_command_allows_every_pre_release(group: ToolGroup) -> None:
    assert "--prerelease" not in group.install_command
    assert "--prerelease" not in (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("distribution", sorted(EXPECTED_PRERELEASES))
def test_each_expected_pre_release_is_one_an_install_command_asks_for(distribution: str) -> None:
    assert f'"{distribution}' in STIMELA.install_command


def test_a_pre_release_nobody_asked_for_is_reported() -> None:
    installed = [
        InstalledVersion("numpy", "2.6.0rc1"),
        InstalledVersion("munch", "2.5.1.dev12"),
        InstalledVersion("Scabha", "2.2.0rc4"),
        InstalledVersion("cult_cargo", "0.3.0rc0"),
        InstalledVersion("stimela", "2.2.0rc1"),
        InstalledVersion("pydantic", "2.14.4"),
        InstalledVersion("weird", "not a version"),
    ]

    assert unexpected_prereleases(installed) == [
        InstalledVersion("munch", "2.5.1.dev12"),
        InstalledVersion("numpy", "2.6.0rc1"),
    ]


def test_the_status_report_names_each_unexpected_pre_release_and_how_to_leave_it() -> None:
    report = status_report(
        (), KennisNotInstalled(), (), prereleases=[InstalledVersion("numpy", "2.6.0rc1")]
    )

    section = report.split("\npre-releases\n", 1)[1].split("\n\n", 1)[0]
    assert "numpy: 2.6.0rc1" in section
    assert "uv lock --upgrade-package numpy" in section
    assert 'prerelease = "allow"' in section


def test_the_status_report_says_when_there_is_no_unexpected_pre_release() -> None:
    report = status_report((), KennisNotInstalled(), (), prereleases=())

    assert "\npre-releases\nnone beyond those boepie's install commands ask for" in report


async def test_the_status_tool_reports_the_pre_releases_of_its_own_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boepie.runtime.compatibility

    monkeypatch.setattr(
        boepie.runtime.compatibility,
        "_installed_versions",
        lambda: [InstalledVersion("numpy", "2.6.0rc1"), InstalledVersion("click", "8.5.1")],
    )
    async with Client(create_server(groups=())) as client:
        result = await client.call_tool("get_runtime_status", {})
    text = "\n".join(str(getattr(block, "text", "")) for block in result.content)

    section = text.split("\npre-releases\n", 1)[1]
    assert section.startswith("numpy: 2.6.0rc1\n")
    assert "click" not in section
