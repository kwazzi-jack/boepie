"""`ms_info`'s exact quantities, against an MS whose answers are known (step 3c).

The MS has three antennas on a line, 0, 100 and 1000 m, so the physical
baselines are 100, 900 and 1000 m; UVW is rewritten as half the physical
separation with a large w, so a uv quantity read from ANTENNA instead of
UVW, or one that counts w, is wrong. Two fields, three scans, and two
integration lengths (8 s and 4 s), so a time read from the first row only
is wrong.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from boepie.ms import MSInfo
from boepie.ms.tools import ms_info
from tests.stack._ms_builder import (
    SPEED_OF_LIGHT_M_S,
    Integration,
    Layout,
    build_measurement_set,
    line_positions,
    write_column,
)

_REFERENCE_HZ = 1.284e9
_WAVELENGTH_M = SPEED_OF_LIGHT_M_S / _REFERENCE_HZ
_ARCSEC_PER_RAD = 180.0 / math.pi * 3600.0

_SCHEDULE = [
    Integration(time_s=0.0, interval_s=8.0, field_id=1, scan=1, state_id=1),
    Integration(time_s=8.0, interval_s=8.0, field_id=1, scan=1, state_id=1),
    Integration(time_s=100.0, interval_s=8.0, field_id=0, scan=2),
    Integration(time_s=108.0, interval_s=8.0, field_id=0, scan=2),
    Integration(time_s=116.0, interval_s=8.0, field_id=0, scan=2),
    Integration(time_s=200.0, interval_s=4.0, field_id=0, scan=3),
]


@pytest.fixture(scope="module")
def measurement_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("quantities") / "known.ms"
    rows = build_measurement_set(
        path,
        Layout(
            antenna_positions_m=line_positions([0.0, 100.0, 1000.0]),
            schedule=_SCHEDULE,
            field_names=("target", "calibrator"),
            spw_reference_hz=(_REFERENCE_HZ,),
            obs_modes=("OBSERVE_TARGET.ON_SOURCE", "CALIBRATE_PHASE.ON_SOURCE"),
        ),
    )
    uvw = rows.uvw_m * 0.5
    uvw[:, 2] = 1.0e4
    write_column(path, "UVW", uvw)
    return path


@pytest.fixture(scope="module")
def info(measurement_set: Path) -> MSInfo:
    return MSInfo.from_path(measurement_set)


def test_time_on_source_is_the_sum_of_each_field_s_integrations(info: MSInfo) -> None:
    assert info.time_on_source_s == {
        "target": pytest.approx(28.0),
        "calibrator": pytest.approx(16.0),
    }


def test_every_distinct_integration_length_is_reported(info: MSInfo) -> None:
    """#43: INTERVAL of row 0 alone would say 8 s for the whole MS."""
    assert info.integration_times_s == [4.0, 8.0]


def test_the_observation_runs_from_the_first_integration_s_start_to_the_last_s_end(
    info: MSInfo,
) -> None:
    assert info.total_observation_time_s == pytest.approx(206.0)
    assert info.number_of_timesteps == 6


def test_scans_and_their_intents_come_from_the_main_table_and_state(info: MSInfo) -> None:
    assert info.number_of_scans == 3
    assert info.scan_intents == ["CALIBRATE_PHASE.ON_SOURCE", "OBSERVE_TARGET.ON_SOURCE"]


def test_the_uv_range_is_read_from_uvw_without_w(info: MSInfo) -> None:
    assert info.uv_range_m == pytest.approx((50.0, 500.0))
    assert info.uv_range_wavelengths == pytest.approx((50.0 / _WAVELENGTH_M, 500.0 / _WAVELENGTH_M))


def test_resolutions_and_scales_use_the_exact_speed_of_light(info: MSInfo) -> None:
    """lambda/B_max, lambda/q_max and lambda/B_min, to a precision 3e8 m/s cannot reach."""
    assert info.angular_resolution_arcsec == pytest.approx(
        _WAVELENGTH_M / 1000.0 * _ARCSEC_PER_RAD, rel=1e-9
    )
    assert info.observed_resolution_arcsec == pytest.approx(
        _WAVELENGTH_M / 500.0 * _ARCSEC_PER_RAD, rel=1e-9
    )
    assert info.largest_angular_scale_arcsec == pytest.approx(
        _WAVELENGTH_M / 100.0 * _ARCSEC_PER_RAD, rel=1e-9
    )


def test_the_primary_beam_scale_is_wavelength_over_dish_diameter(info: MSInfo) -> None:
    assert info.dish_diameters_m == [13.5]
    assert info.wavelength_over_dish_diameter_deg == pytest.approx(
        [math.degrees(_WAVELENGTH_M / 13.5)], rel=1e-9
    )


def test_the_channel_width_is_also_given_as_a_velocity(info: MSInfo) -> None:
    assert info.channel_width_km_s == pytest.approx(
        SPEED_OF_LIGHT_M_S * 2.0e5 / _REFERENCE_HZ / 1000.0, rel=1e-9
    )


_UNIT_SUFFIXES = (
    "_hz",
    "_ghz",
    "_mhz",
    "_s",
    "_deg",
    "_arcsec",
    "_m",
    "_km",
    "_mb",
    "_km_s",
    "_wavelengths",
)


def _holds_a_real_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_a_real_number(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_a_real_number(item) for item in value.values())
    return False


def _unitless_names(name: str, value: object) -> list[str]:
    """Names holding a real number without a unit suffix; a record's keys are names too."""
    if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        return [
            f"{name}.{key}"
            for record in value
            for key, item in record.items()
            if _holds_a_real_number(item) and not key.endswith(_UNIT_SUFFIXES)
        ]
    if _holds_a_real_number(value) and not name.endswith(_UNIT_SUFFIXES):
        return [name]
    return []


def test_every_real_number_s_name_ends_in_its_unit(info: MSInfo) -> None:
    names = list(MSInfo.model_fields) + list(MSInfo.model_computed_fields)
    unitless = [found for name in names for found in _unitless_names(name, getattr(info, name))]
    assert unitless == []


def test_every_name_the_summary_shows_is_a_value_ms_info_answers(measurement_set: Path) -> None:
    """#47: the summary and `values` use one vocabulary."""
    summary = ms_info(ms=[str(measurement_set)])
    names = [line.split(":", 1)[0] for line in summary.splitlines()[1:] if ":" in line]
    assert "number_of_antennas" in names

    answered = ms_info(ms=[str(measurement_set)], values=names)

    shown = {
        line.split(",")[1]
        for line in answered.splitlines()
        if line.startswith(str(measurement_set))
    }
    assert sorted(set(names) - shown) == []


def test_ms_info_no_longer_reports_flags(measurement_set: Path) -> None:
    """Counting flags reads the FLAG column; that is `ms_statistics`' work."""
    everything = ms_info(ms=[str(measurement_set)], sections=["physical", "data"])
    summary = ms_info(ms=[str(measurement_set)])
    assert "flagged" not in everything.lower()
    assert "flagged" not in summary.lower()


def test_the_flag_column_is_not_read(measurement_set: Path, tmp_path: Path) -> None:
    """An MS whose FLAG cells cannot be read still answers in full."""
    copy = tmp_path / "unreadable-flags.ms"
    import shutil

    from casacore.tables import table

    shutil.copytree(measurement_set, copy)
    with table(str(copy), readonly=False, ack=False) as main:
        main.removecols(["FLAG"])

    report = ms_info(ms=[str(copy)], sections=["physical", "data"])

    assert not report.startswith("Error"), report
    assert "time_on_source_s" in report
    assert np.isfinite(MSInfo.from_path(copy).total_observation_time_s or float("nan"))
