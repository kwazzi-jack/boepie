"""boepie doctor with the stack installed: everything available, exit 0."""

from __future__ import annotations

from importlib.metadata import version

from click.testing import CliRunner

from boepie import cli


def test_doctor_succeeds_and_reports_each_version_when_everything_is_installed() -> None:
    result = CliRunner().invoke(cli.cli, ["doctor"])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    for distribution in ("stimela", "scabha", "python-casacore", "numpy", "dask-ms"):
        # A git install adds its source after the version (#42).
        expected = f"{distribution}: {version(distribution)}"
        assert any(line == expected or line.startswith(f"{expected} (") for line in lines)
    assert any(line.startswith("stimela tools: available (list_cabs,") for line in lines)
    assert any(
        line.startswith("measurement_set tools: available (ms_info, ms_statistics)")
        for line in lines
    )


def test_doctor_names_the_forks_this_environment_holds_and_finds_no_known_problem() -> None:
    """#42: the forks carry the released versions; only the source tells them apart."""
    result = CliRunner().invoke(cli.cli, ["doctor"])

    assert (
        "scabha: 2.2.0rc4 (git https://github.com/kwazzi-jack/scabha.git at 43af1f1)"
        in result.output
    )
    assert "\ncompatibility\nno known problem" in result.output
