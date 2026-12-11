"""boepie doctor with the stack installed: everything available, exit 0."""

from __future__ import annotations

from importlib.metadata import version

from click.testing import CliRunner

from boepie import cli


def test_doctor_succeeds_and_reports_each_version_when_everything_is_installed() -> None:
    result = CliRunner().invoke(cli.cli, ["doctor"])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    for distribution in ("stimela", "scabha", "python-casacore", "numpy"):
        assert f"{distribution}: {version(distribution)}" in lines
    assert any(line.startswith("stimela tools: available (list_cabs,") for line in lines)
    assert any(
        line.startswith("measurement_set tools: available (get_ms_summary,") for line in lines
    )
