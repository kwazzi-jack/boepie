"""The MCP tools for CASA MeasurementSets: `ms_info` and `ms_statistics`.

A thin layer over :class:`boepie.ms.MSInfo`, which reads the subtables and
the main table's scalar columns in chunks. One tool serves the summary, the grouped
report and the values table, because each MS is loaded once and all three
are the same exact metadata; `ms_statistics` reads the flags and
visibilities, so the agent knows which kind of answer it is asking for.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path
from typing import Annotated, Any

from casacore.tables import table
from pydantic import Field

from boepie._table import write_csv
from boepie.ms import MSInfo
from boepie.ms.extraction import EmptyMeasurementSet
from boepie.ms.statistics import (
    Grouping,
    Record,
    Statistic,
    column_unit,
    flag_fractions,
    read_labels,
    visibility_columns,
    visibility_statistics,
)

# Section aliases the AI can ask for by intent, expanding to the
# MSInfo.__display_groups__ keys they group. "physical" covers
# observational, array, frequency, temporal, spatial, polarization, and UV
# coverage. "data" covers columns, file info,
# software/history, and scan/state bookkeeping. Aliases and individual
# group keys are freely mixable in a single call.
_SECTION_ALIASES: dict[str, list[str]] = {
    "physical": [
        "observation",
        "array",
        "frequency",
        "data_dimensions",
        "temporal",
        "spatial",
        "polarization",
        "uv_coverage",
    ],
    "data": ["data_columns", "file_info", "software", "scan_state"],
}
_DISPLAY_ORDER: list[str] = [group["key"] for group in MSInfo.__display_groups__]
_ALL_SECTION_KEYS: set[str] = set(_DISPLAY_ORDER)
_SUMMARY = "summary"
_VALID_SECTIONS_HINT = ", ".join([_SUMMARY, *_SECTION_ALIASES, *_DISPLAY_ORDER])


def _expand_sections(sections: list[str]) -> list[str]:
    """Expand alias entries, mix with individual keys, dedup, and order per
    ``MSInfo.__display_groups__``."""
    expanded: set[str] = set()
    for key in sections:
        expanded.update(_SECTION_ALIASES.get(key, [key]))
    return [key for key in _DISPLAY_ORDER if key in expanded]


def _queryable_field_names() -> list[str]:
    """Every attribute on MSInfo that a query can project onto.

    Combines regular model fields with pydantic's computed fields so that
    derived values like ``observing_frequency_ghz`` and ``total_visibilities``
    are queryable the same way as raw ones.
    """
    return list(MSInfo.model_fields.keys()) + list(MSInfo.model_computed_fields.keys())


_QUERYABLE_FIELDS: list[str] = _queryable_field_names()


def _collapse(text: str) -> str:
    """Flatten a possibly multi-line exception message onto one line."""
    return " ".join(str(text).split())


def _load(ms_path: str) -> MSInfo | str:
    """Load an MSInfo, or return a one-line failure reason.

    The returned string has no ``Error:`` prefix and no leading capital, so
    callers can embed it either as a standalone ``Error: {reason}`` payload
    or inline in a batch ``# error: {ms_path}: {reason}`` line.
    """
    try:
        return MSInfo.from_path(ms_path)
    except FileNotFoundError as exc:
        return f"{_collapse(str(exc))}. Check the path and try again."
    except EmptyMeasurementSet as exc:
        return f"{_collapse(str(exc))}."
    except ValueError as exc:
        return f"{_collapse(str(exc))}. Check the path and try again."
    except Exception as exc:
        return (
            f"failed to read MS '{ms_path}': {_collapse(str(exc))}. Check the path and try again."
        )


def _serialise_field_value(value: object) -> str:
    """Flatten one field value to a single CSV cell."""
    if value is None:
        return "null"
    if isinstance(value, (list, tuple)):
        return ";".join(str(item) for item in value) if value else "null"
    if isinstance(value, dict):
        return json.dumps(value, default=str)
    return str(value)


def _expand_field_patterns(patterns: list[str]) -> list[str]:
    """Expand fnmatch patterns against known MSInfo fields, preserving order.

    Duplicates are removed so the same field does not appear twice when a
    specific name and a wildcard both match it.
    """
    seen: set[str] = set()
    matched: list[str] = []
    for pattern in patterns:
        for field_name in fnmatch.filter(_QUERYABLE_FIELDS, pattern):
            if field_name not in seen:
                matched.append(field_name)
                seen.add(field_name)
    return matched


def _values_table(loaded: list[tuple[str, MSInfo | str]], patterns: list[str]) -> str:
    """One CSV of the named values across every MS; an unreadable MS is an `# error` line."""
    names = _expand_field_patterns(patterns)
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    shown: set[str] = set()
    for ms_path, info in loaded:
        if isinstance(info, str):
            errors.append(f"# error: {ms_path}: {info}")
            continue
        for name in names:
            value = _serialise_field_value(getattr(info, name, None))
            rows.append({"ms": ms_path, "name": name, "value": value})
        if names:
            shown.add(ms_path)
    count_line = f"# showing {len(rows)} values across {len(shown)} ms"
    return "\n".join([*errors, count_line, write_csv(rows, ["ms", "name", "value"])])


def ms_info(
    ms: Annotated[list[str], Field(description="MeasurementSet paths, one or more.")],
    sections: Annotated[
        list[str] | None, Field(description="Sections below; omit for the summary.")
    ] = None,
    values: Annotated[
        list[str] | None,
        Field(description="Value names or fnmatch patterns ('number_of_*'), as one CSV."),
    ] = None,
) -> str:
    """Exact metadata of MeasurementSets, read from their subtables.

    Sections, mixable:
    summary - telescope, date, antennas, fields, time on source, frequency, columns, size
    physical - all eight groups below from observation to uv_coverage
    data - data_columns, scan_state, file_info, software
    observation - telescope, observer, project, date, id
    array - antennas, their names, baselines, dish diameters
    frequency - centre, channel width (Hz, km/s), bandwidth, channels, windows
    data_dimensions - rows, correlations, timesteps, visibilities
    temporal - time range, integration lengths, duration, time on source per field
    spatial - phase centre, field names
    polarization - correlation and Stokes types
    uv_coverage - baselines, uv range, resolution, largest scale, wavelength / dish
    data_columns - which columns exist and hold data
    scan_state - scans, intents, states
    file_info - size on disk, dates
    software - CASA version, history

    Every name ends in its unit. ``values`` takes the names the sections and
    the summary show and answers CSV ``ms,name,value``. Flags and visibility
    statistics are ``ms_statistics``. An MS that cannot be read is one
    ``Error`` line.
    """
    requested = list(sections or ([] if values else [_SUMMARY]))
    unknown = [
        key
        for key in requested
        if key != _SUMMARY and key not in _ALL_SECTION_KEYS and key not in _SECTION_ALIASES
    ]
    if unknown:
        return f"Error: unknown section(s) {', '.join(unknown)}. Valid: {_VALID_SECTIONS_HINT}."
    groups = _expand_sections([key for key in requested if key != _SUMMARY])

    loaded = [(ms_path, _load(ms_path)) for ms_path in ms]
    parts: list[str] = []
    for ms_path, info in loaded if requested else []:
        if isinstance(info, str):
            parts.append(f"Error: {info}")
            continue
        if _SUMMARY in requested:
            parts.append(info.summary_report(title=ms_path))
        if groups:
            parts.append(info.to_report(sections=groups, title=ms_path))
    if values:
        parts.append(_values_table(loaded, values))
    return "\n\n".join(parts)


_STATISTIC_COLUMNS = [
    "ms",
    "statistic",
    "column",
    "group",
    "value",
    "unit",
    "cells",
    "rows_read",
    "rows_total",
]


def _statistics_of_one(
    ms_path: str,
    statistics: list[Statistic],
    by: list[Grouping],
    columns: list[str],
    max_rows: int | None,
    max_channels: int | None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Comment lines and table rows for one MS; a failure is one `# error` line."""
    path = Path(ms_path)
    if not path.is_dir():
        return [f"# error: {ms_path}: no MeasurementSet here. Check the path and try again."], []
    comments: list[str] = []
    records: list[Record] = []
    try:
        labels = read_labels(path)
        with table(str(path), ack=False) as main:
            if main.nrows() == 0:
                return [f"# error: {ms_path}: its main table has no rows, so nothing to count."], []
            if "flags" in statistics:
                records.extend(flag_fractions(main, by, labels))
            visibility = [statistic for statistic in statistics if statistic != "flags"]
            if visibility:
                available = visibility_columns(main)
                for column in columns:
                    if column not in available:
                        comments.append(
                            f"# error: {ms_path}: no column '{column}'; the columns holding "
                            f"visibilities are {', '.join(available) or 'none'}."
                        )
                        continue
                    found, note = visibility_statistics(
                        path, main, column, column_unit(main, column), visibility, by,
                        labels, max_rows, max_channels,
                    )  # fmt: skip
                    empty = "" if found else "; every cell is flagged, so nothing to compute"
                    comments.append(f"# {ms_path} {column}: {note.words()}{empty}")
                    records.extend(found)
    except Exception as error:
        return [f"# error: {ms_path}: {_collapse(str(error))}"], []
    rows = [
        {
            "ms": ms_path,
            "statistic": record.statistic,
            "column": record.column,
            "group": record.group,
            "value": f"{record.value:.6g}",
            "unit": record.unit,
            "cells": record.cells,
            "rows_read": record.rows_read,
            "rows_total": record.rows_total,
        }
        for record in records
    ]
    return comments, rows


def ms_statistics(
    ms: Annotated[list[str], Field(description="MeasurementSet paths, one or more.")],
    statistics: Annotated[
        list[Statistic] | None, Field(description="What to compute; omit for flags.")
    ] = None,
    by: Annotated[
        list[Grouping] | None,
        Field(description="Also break each statistic down by these; omit for the whole MS."),
    ] = None,
    columns: Annotated[
        list[str] | None,
        Field(description="Visibility columns for amplitude and noise; omit for DATA."),
    ] = None,
    max_rows: Annotated[
        int | None,
        Field(description="Estimate amplitude and noise from this many rows; omit for exact."),
    ] = None,
    max_channels: Annotated[
        int | None,
        Field(description="Estimate from this many channels per window; omit for exact."),
    ] = None,
) -> str:
    """Statistics that read the flags and visibilities of MeasurementSets, as CSV.

    flags - flagged fraction (FLAG or FLAG_ROW), exact: every row is counted
    amplitude - mean, median and robust rms of |V| over unflagged cells
    noise - noise per visibility from consecutive integrations of a baseline,
      robust rms(V[k+1] - V[k]) / sqrt(2); assumes the sky is constant over one
      integration

    Every statistic is exact over every cross-correlation row and channel,
    read in chunks; on a large column this takes several passes over it.
    ``max_rows`` (blocks of rows spread over the table) and ``max_channels``
    (channels spread over each spectral window) give an estimate instead. A
    comment line says what was read and whether the answer is exact. Robust
    rms is 1.4826 median|x - median(x)|. An MS or column that cannot be read
    is one ``# error`` line.
    """
    for name, limit in (("max_rows", max_rows), ("max_channels", max_channels)):
        if limit is not None and limit < 1:
            return f"Error: {name} must be at least 1, not {limit}; omit it for an exact answer."
    chosen: list[Statistic] = list(statistics or ["flags"])
    groupings: list[Grouping] = list(dict.fromkeys(by or []))
    data_columns = list(columns or ["DATA"])
    comments: list[str] = []
    rows: list[dict[str, Any]] = []
    for ms_path in ms:
        ms_comments, ms_rows = _statistics_of_one(
            ms_path, chosen, groupings, data_columns, max_rows, max_channels
        )
        comments.extend(ms_comments)
        rows.extend(ms_rows)
    return "\n".join([*comments, write_csv(rows, _STATISTIC_COLUMNS)])
