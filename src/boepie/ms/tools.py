"""The MCP tool for inspecting CASA MeasurementSets: `ms_info`.

A thin layer over :class:`boepie.ms.MSInfo`, which reads the subtables and
bounded samples of the main table. One tool serves the summary, the grouped
report and the values table, because each MS is loaded once and all three
are the same exact metadata; sampled statistics of the visibilities are a
separate tool (step 3c), since the agent should know which it is asking for.
"""

from __future__ import annotations

import fnmatch
import json
from typing import Annotated, Any

from pydantic import Field

from boepie._table import write_csv
from boepie.ms import MSInfo
from boepie.ms.extraction import EmptyMeasurementSet

# Section aliases the AI can ask for by intent, expanding to the
# MSInfo.__display_groups__ keys they group. "physical" covers
# observational, array, frequency, temporal, spatial, polarization, data
# quality, and UV coverage. "data" covers columns, file info,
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
        "data_quality",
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
    summary - telescope, date, antennas, fields, frequency, columns, size, flags
    physical - all nine groups below from observation to uv_coverage
    data - data_columns, scan_state, file_info, software
    observation - telescope, observer, project, date, id
    array - antennas, their names, baselines
    frequency - centre, channel width, bandwidth, channels, spectral windows
    data_dimensions - rows, correlations, timesteps, visibilities
    temporal - time range, integration, duration
    spatial - phase centre, field names
    polarization - correlation and Stokes types
    data_quality - flagged fraction, flags by antenna
    uv_coverage - baseline lengths, uv range, resolution
    data_columns - which columns exist and hold data
    scan_state - scans, intents, states
    file_info - size on disk, dates
    software - CASA version, history

    ``values`` takes the names the sections show and answers CSV
    ``ms,name,value``. An MS that cannot be read is one ``Error`` line.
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
