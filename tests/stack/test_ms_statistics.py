"""`ms_statistics`: exact flag fractions, amplitudes and noise over whole columns,
and estimates from a sample only when asked for (step 3c, #34).

Every expected value is computed here with numpy from the arrays the test
wrote, never from the code under test; an exact statistic must equal it to
rounding. Noise is Gaussian with a known
sigma on top of a sky that is constant within a field, so the
consecutive-integration estimator has a known answer.
"""

from __future__ import annotations

import csv
import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from boepie.ms.tools import ms_statistics
from tests.stack._ms_builder import (
    Integration,
    Layout,
    Rows,
    build_measurement_set,
    line_positions,
    write_column,
)

_CHANNELS = 8
_CORRELATIONS = 2
_SIGMA = 0.3
_INTEGRATIONS = 40


def _schedule() -> list[Integration]:
    target = [
        Integration(time_s=8.0 * step, interval_s=8.0, field_id=0, spw_id=0, scan=1)
        for step in range(_INTEGRATIONS // 2)
    ]
    calibrator = [
        Integration(time_s=8.0 * step, interval_s=8.0, field_id=1, spw_id=1, scan=2)
        for step in range(_INTEGRATIONS // 2, _INTEGRATIONS)
    ]
    return target + calibrator


def _layout(channels: int = _CHANNELS) -> Layout:
    return Layout(
        antenna_positions_m=line_positions([0.0, 100.0, 300.0, 700.0]),
        schedule=_schedule(),
        channels=channels,
        field_names=("target", "calibrator"),
        spw_reference_hz=(1.284e9, 1.5e9),
    )


def _noisy_data(rows: Rows, sigma: np.ndarray, channels: int = _CHANNELS) -> np.ndarray:
    """A sky of 5 Jy on the target and 20 Jy on the calibrator, plus Gaussian noise."""
    generator = np.random.default_rng(7)
    shape = (len(rows), channels, _CORRELATIONS)
    sky = np.where(rows.field_id == 0, 5.0, 20.0)[:, None, None] * np.ones(shape)
    noise = generator.normal(0.0, 1.0, shape) + 1j * generator.normal(0.0, 1.0, shape)
    return (sky + sigma[:, None, None] * noise).astype(np.complex64)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Rows, np.ndarray]:
    """The MS, its rows, and the FLAG array written: antenna m003 flagged in scan 2,
    channel 0 of YY flagged everywhere, and one whole row flagged by FLAG_ROW."""
    path = tmp_path_factory.mktemp("statistics") / "known.ms"
    rows = build_measurement_set(path, _layout())
    flags = np.zeros((len(rows), _CHANNELS, _CORRELATIONS), dtype=bool)
    flags[((rows.antenna1 == 3) | (rows.antenna2 == 3)) & (rows.scan == 2)] = True
    flags[:, 0, 1] = True
    row_flags = np.zeros(len(rows), dtype=bool)
    row_flags[5] = True
    data = _noisy_data(rows, np.full(len(rows), _SIGMA))
    data[flags | row_flags[:, None, None]] = 1000.0
    write_column(path, "FLAG", flags)
    write_column(path, "FLAG_ROW", row_flags)
    write_column(path, "DATA", data)
    return path, rows, flags | row_flags[:, None, None]


@pytest.fixture(scope="module")
def known_data(built: tuple[Path, Rows, np.ndarray]) -> np.ndarray:
    path, _rows, _flagged = built
    from casacore.tables import table

    with table(str(path), ack=False) as main:
        return np.asarray(main.getcol("DATA"))


_ROBUST_RMS_PER_MAD = 1.4826
# The table prints six significant digits: an exact value matches to half the last.
_SIX_DIGITS = 5e-6


def _robust_rms(values: np.ndarray) -> float:
    return _ROBUST_RMS_PER_MAD * float(np.median(np.abs(values - np.median(values))))


def _noise_differences(rows: Rows, data: np.ndarray, flagged: np.ndarray) -> np.ndarray:
    """Real and imaginary parts of V_{k+1} - V_k over every consecutive pair of
    one baseline, field and scan within 1.5 integrations, neither cell flagged."""
    order = np.lexsort((rows.time_s, rows.antenna2, rows.antenna1))
    first, second = order[:-1], order[1:]
    paired = (
        (rows.antenna1[first] == rows.antenna1[second])
        & (rows.antenna2[first] == rows.antenna2[second])
        & (rows.field_id[first] == rows.field_id[second])
        & (rows.scan[first] == rows.scan[second])
        & (rows.time_s[second] > rows.time_s[first])
        & (rows.time_s[second] - rows.time_s[first] <= 1.5 * rows.interval_s[first])
    )
    first, second = first[paired], second[paired]
    usable = ~flagged[first] & ~flagged[second]
    difference = (data[second] - data[first])[usable]
    return np.concatenate([difference.real, difference.imag]).astype(np.float64)


def _table(text: str) -> list[dict[str, str]]:
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    return list(csv.DictReader(io.StringIO(body)))


def _value(records: list[dict[str, str]], statistic: str, group: str = "all") -> float:
    matches = [
        record
        for record in records
        if record["statistic"] == statistic and record["group"] == group
    ]
    assert len(matches) == 1, (statistic, group, records)
    return float(matches[0]["value"])


def test_the_flagged_fraction_of_the_whole_ms_is_exact(
    built: tuple[Path, Rows, np.ndarray],
) -> None:
    path, _rows, flagged = built
    records = _table(ms_statistics(ms=[str(path)]))
    assert _value(records, "flagged_fraction") == pytest.approx(flagged.mean(), rel=1e-5)
    record = records[0]
    assert record["unit"] == "fraction"
    assert record["rows_read"] == record["rows_total"]


@pytest.mark.parametrize(
    ("by", "labels"),
    [
        ("field", {"field=target": "field_id==0", "field=calibrator": "field_id==1"}),
        ("spw", {"spw=0": "spw_id==0", "spw=1": "spw_id==1"}),
        ("scan", {"scan=1": "scan==1", "scan=2": "scan==2"}),
    ],
)
def test_the_flagged_fraction_is_exact_in_every_group(
    built: tuple[Path, Rows, np.ndarray], by: str, labels: dict[str, str]
) -> None:
    """#34: a breakdown, each part counted over every row of it."""
    path, rows, flagged = built
    records = _table(ms_statistics(ms=[str(path)], by=[by]))
    for label, condition in labels.items():
        key, value = condition.split("==")
        selected = getattr(rows, key) == int(value)
        assert _value(records, "flagged_fraction", label) == pytest.approx(
            flagged[selected].mean(), rel=1e-5
        ), label


def test_an_antenna_s_flagged_fraction_counts_the_rows_it_is_in_on_either_side(
    built: tuple[Path, Rows, np.ndarray],
) -> None:
    path, rows, flagged = built
    records = _table(ms_statistics(ms=[str(path)], by=["antenna"]))
    for antenna in range(4):
        selected = (rows.antenna1 == antenna) | (rows.antenna2 == antenna)
        assert _value(records, "flagged_fraction", f"antenna=m{antenna:03d}") == pytest.approx(
            flagged[selected].mean(), rel=1e-5
        )


def test_a_correlation_s_flagged_fraction_counts_its_own_cells(
    built: tuple[Path, Rows, np.ndarray],
) -> None:
    path, _rows, flagged = built
    records = _table(ms_statistics(ms=[str(path)], by=["correlation"]))
    assert _value(records, "flagged_fraction", "correlation=XX") == pytest.approx(
        flagged[:, :, 0].mean(), rel=1e-5
    )
    assert _value(records, "flagged_fraction", "correlation=YY") == pytest.approx(
        flagged[:, :, 1].mean(), rel=1e-5
    )


def test_amplitudes_are_exact_over_the_whole_column(
    built: tuple[Path, Rows, np.ndarray], known_data: np.ndarray
) -> None:
    path, rows, flagged = built
    records = _table(ms_statistics(ms=[str(path)], statistics=["amplitude"], by=["field"]))
    for group, rows_in in (
        ("all", np.ones(len(rows), dtype=bool)),
        ("field=target", rows.field_id == 0),
        ("field=calibrator", rows.field_id == 1),
    ):
        amplitudes = np.abs(known_data[rows_in][~flagged[rows_in]]).astype(np.float64)
        assert _value(records, "amplitude_mean", group) == pytest.approx(
            amplitudes.mean(), rel=_SIX_DIGITS
        )
        assert _value(records, "amplitude_median", group) == pytest.approx(
            float(np.median(amplitudes)), rel=_SIX_DIGITS
        )
        assert _value(records, "amplitude_robust_rms", group) == pytest.approx(
            _robust_rms(amplitudes), rel=_SIX_DIGITS
        )
    cells = {int(record["cells"]) for record in records if record["group"] == "all"}
    assert cells == {int((~flagged).sum())}


def test_an_antenna_s_and_a_correlation_s_amplitudes_are_exact(
    built: tuple[Path, Rows, np.ndarray], known_data: np.ndarray
) -> None:
    path, rows, flagged = built
    records = _table(
        ms_statistics(ms=[str(path)], statistics=["amplitude"], by=["antenna", "correlation"])
    )
    in_rows = (rows.antenna1 == 3) | (rows.antenna2 == 3)
    amplitudes = np.abs(known_data[in_rows][~flagged[in_rows]]).astype(np.float64)
    assert _value(records, "amplitude_median", "antenna=m003") == pytest.approx(
        float(np.median(amplitudes)), rel=_SIX_DIGITS
    )
    yy = np.abs(known_data[:, :, 1][~flagged[:, :, 1]]).astype(np.float64)
    assert _value(records, "amplitude_robust_rms", "correlation=YY") == pytest.approx(
        _robust_rms(yy), rel=_SIX_DIGITS
    )


def test_the_noise_is_exact_over_every_consecutive_pair(
    built: tuple[Path, Rows, np.ndarray], known_data: np.ndarray
) -> None:
    path, rows, flagged = built
    differences = _noise_differences(rows, known_data, flagged)
    records = _table(ms_statistics(ms=[str(path)], statistics=["noise"]))
    assert _value(records, "noise_per_visibility") == pytest.approx(
        _robust_rms(differences) / np.sqrt(2.0), rel=_SIX_DIGITS
    )
    assert int(records[0]["cells"]) == differences.size


def test_an_exact_answer_reads_every_row_and_says_so(
    built: tuple[Path, Rows, np.ndarray],
) -> None:
    path, rows, _flagged = built
    text = ms_statistics(ms=[str(path)], statistics=["amplitude"])
    records = _table(text)
    assert {(record["rows_read"], record["rows_total"]) for record in records} == {
        (str(len(rows)), str(len(rows)))
    }
    assert f"read all {len(rows)} rows" in text
    assert "exact" in text


def test_the_answer_does_not_depend_on_the_chunking(
    built: tuple[Path, Rows, np.ndarray],
    known_data: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunks of a few rows put many consecutive pairs across a chunk boundary,
    and a collection limit of a few values forces several histogram passes;
    the answers must still be numpy's, not only equal to each other."""
    path, rows, flagged = built
    asked = {"ms": [str(path)], "statistics": ["amplitude", "noise"], "by": ["field", "antenna"]}
    whole = _table(ms_statistics(**asked))
    from boepie.ms import statistics

    monkeypatch.setattr(statistics, "CHUNK_CELLS", 3 * _CHANNELS * _CORRELATIONS)
    monkeypatch.setattr(statistics, "COLLECT_LIMIT", 5)
    chunked = _table(ms_statistics(**asked))
    assert len(chunked) == len(whole)
    for record, again in zip(whole, chunked, strict=True):
        assert (record["statistic"], record["group"]) == (again["statistic"], again["group"])
        assert float(again["value"]) == pytest.approx(float(record["value"]), rel=1e-9)
    differences = _noise_differences(rows, known_data, flagged)
    assert _value(chunked, "noise_per_visibility") == pytest.approx(
        _robust_rms(differences) / np.sqrt(2.0), rel=_SIX_DIGITS
    )
    amplitudes = np.abs(known_data[~flagged]).astype(np.float64)
    assert _value(chunked, "amplitude_median") == pytest.approx(
        float(np.median(amplitudes)), rel=_SIX_DIGITS
    )


def test_the_median_of_tied_values_is_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every amplitude 2 or 3: a bracket that cannot split ties must still end."""
    path = tmp_path / "ties.ms"
    rows = build_measurement_set(path, _layout())
    shape = (len(rows), _CHANNELS, _CORRELATIONS)
    data = np.where(np.arange(np.prod(shape)).reshape(shape) % 3 == 0, 3.0, 2.0)
    write_column(path, "DATA", data.astype(np.complex64))
    from boepie.ms import statistics

    monkeypatch.setattr(statistics, "COLLECT_LIMIT", 5)
    records = _table(ms_statistics(ms=[str(path)], statistics=["amplitude"]))
    assert _value(records, "amplitude_median") == float(np.median(data))
    assert _value(records, "amplitude_mean") == pytest.approx(float(data.mean()), rel=_SIX_DIGITS)


def test_the_noise_is_the_known_sigma_from_consecutive_integrations(
    built: tuple[Path, Rows, np.ndarray],
) -> None:
    """sigma_vis = rms(V_{k+1} - V_k) / sqrt(2), robustly, per real and imaginary part."""
    path, _rows, _flagged = built
    records = _table(ms_statistics(ms=[str(path)], statistics=["noise"]))
    assert _value(records, "noise_per_visibility") == pytest.approx(_SIGMA, rel=0.05)


def test_amplitudes_leave_out_flagged_cells(built: tuple[Path, Rows, np.ndarray]) -> None:
    """Flagged cells hold 1000; any of them in the statistics would show."""
    path, _rows, _flagged = built
    records = _table(ms_statistics(ms=[str(path)], statistics=["amplitude"], by=["field"]))
    assert _value(records, "amplitude_median", "field=target") == pytest.approx(5.0, rel=0.02)
    assert _value(records, "amplitude_median", "field=calibrator") == pytest.approx(20.0, rel=0.02)
    assert _value(records, "amplitude_robust_rms", "field=target") == pytest.approx(_SIGMA, rel=0.1)
    assert _value(records, "amplitude_mean", "field=target") < 6.0


def test_an_amplitude_says_its_column_declares_no_unit(
    built: tuple[Path, Rows, np.ndarray],
) -> None:
    path, _rows, _flagged = built
    records = _table(ms_statistics(ms=[str(path)], statistics=["amplitude"]))
    assert {record["unit"] for record in records} == {"undeclared"}


def test_a_sample_is_spread_over_the_table_and_says_what_it_read(tmp_path: Path) -> None:
    """Noise 0.1 in the first half of the integrations and 0.5 in the second, all
    in one field, spectral window and scan, so no split by group reaches the
    second half by itself; the first 10% alone would give about 0.1.

    Sampling both halves equally, the pooled median absolute deviation m solves
    P(|Z| < m/0.1)/2 + P(|Z| < m/0.5)/2 = 1/2 for standard normal Z, m = 0.128,
    so the robust rms is 1.4826 m = 0.19; 0.15 separates it from 0.1.
    """
    path = tmp_path / "two-halves.ms"
    schedule = [Integration(time_s=8.0 * step, interval_s=8.0) for step in range(_INTEGRATIONS)]
    rows = build_measurement_set(path, replace(_layout(), schedule=schedule))
    sigma = np.where(np.arange(len(rows)) < len(rows) // 2, 0.1, 0.5)
    write_column(path, "DATA", _noisy_data(rows, sigma))
    budget = len(rows) // 10

    text = ms_statistics(ms=[str(path)], statistics=["noise"], max_rows=budget)

    records = _table(text)
    assert _value(records, "noise_per_visibility") > 0.15
    read = int(records[0]["rows_read"])
    assert 0 < read <= budget
    assert int(records[0]["rows_total"]) == len(rows)
    assert f"read {read} of {len(rows)} rows" in text
    assert "estimate" in text


def test_every_channel_is_read_unless_fewer_are_asked_for(tmp_path: Path) -> None:
    path = tmp_path / "wide.ms"
    rows = build_measurement_set(path, _layout(channels=64))
    write_column(path, "DATA", _noisy_data(rows, np.full(len(rows), _SIGMA), channels=64))

    exact = ms_statistics(ms=[str(path)], statistics=["amplitude"])
    strided = ms_statistics(ms=[str(path)], statistics=["amplitude"], max_channels=16)

    assert "64 of 64 channels" in exact
    assert "16 of 64 channels" in strided
    assert "estimate" in strided
    exact_cells = int(_table(exact)[0]["cells"])
    assert int(_table(strided)[0]["cells"]) == exact_cells // 4


def test_an_unknown_column_is_one_error_line_naming_the_columns(
    built: tuple[Path, Rows, np.ndarray],
) -> None:
    path, _rows, _flagged = built
    text = ms_statistics(ms=[str(path)], statistics=["amplitude"], columns=["NOPE"])
    errors = [line for line in text.splitlines() if line.startswith("# error")]
    assert len(errors) == 1
    assert "NOPE" in errors[0]
    assert "DATA" in errors[0]
    assert "CORRECTED_DATA" in errors[0]


def test_a_measurement_set_that_cannot_be_read_does_not_stop_the_others(
    built: tuple[Path, Rows, np.ndarray],
) -> None:
    path, _rows, _flagged = built
    text = ms_statistics(ms=["/no/such.ms", str(path)])
    assert any(line.startswith("# error: /no/such.ms") for line in text.splitlines())
    assert _table(text)


@pytest.mark.parametrize("limit", ["max_rows", "max_channels"])
def test_a_limit_below_one_is_refused(limit: str) -> None:
    text = ms_statistics(ms=["/no/such.ms"], statistics=["noise"], **{limit: 0})
    assert text.startswith("Error:")
    assert limit in text


def test_a_column_whose_cells_read_are_all_flagged_says_so(tmp_path: Path) -> None:
    """An empty table alone would not say why there is no amplitude or noise.
    Flagged cells hold NaN, as a column never written may hold anything:
    arithmetic on them must not reach the answer or raise."""
    path = tmp_path / "all-flagged.ms"
    rows = build_measurement_set(path, _layout())
    shape = (len(rows), _CHANNELS, _CORRELATIONS)
    write_column(path, "FLAG", np.ones(shape, dtype=bool))
    write_column(path, "DATA", np.full(shape, np.nan + 1j * np.inf, dtype=np.complex64))

    text = ms_statistics(ms=[str(path)], statistics=["amplitude", "noise"])

    assert _table(text) == []
    assert any(
        line.startswith(f"# {path} DATA:") and "every cell is flagged" in line
        for line in text.splitlines()
    ), text


def test_noise_pairs_never_cross_from_one_scan_to_the_next(tmp_path: Path) -> None:
    """Scans of two integrations each, the sky 0 Jy and 50 Jy in turn: about half
    of all consecutive pairs cross a scan, enough to move a robust estimate."""
    path = tmp_path / "short-scans.ms"
    schedule = [
        Integration(time_s=8.0 * step, interval_s=8.0, scan=step // 2 + 1) for step in range(20)
    ]
    layout = Layout(
        antenna_positions_m=line_positions([0.0, 100.0, 300.0, 700.0]), schedule=schedule
    )
    rows = build_measurement_set(path, layout)
    generator = np.random.default_rng(11)
    shape = (len(rows), 4, 2)
    sky = np.where(rows.scan % 2 == 1, 50.0, 0.0)[:, None, None]
    noise = generator.normal(0.0, 1.0, shape) + 1j * generator.normal(0.0, 1.0, shape)
    write_column(path, "DATA", (sky + _SIGMA * noise).astype(np.complex64))

    records = _table(ms_statistics(ms=[str(path)], statistics=["noise"]))

    assert _value(records, "noise_per_visibility") == pytest.approx(_SIGMA, rel=0.1)
