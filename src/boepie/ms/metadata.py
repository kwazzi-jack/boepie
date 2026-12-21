"""MSInfo: lightweight metadata for a MeasurementSet.

Ported from snoepie.typings.measurement_set. Provides structured access to
observational, array, frequency, temporal, spatial, polarization,
UV coverage, file system, and software metadata for a single MS.
The display groups drive the section-filtering used by the MCP tools.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, ClassVar, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from boepie.ms.extraction import extract_ms_metadata

# The speed of light in vacuum, exact by the SI definition of the metre.
SPEED_OF_LIGHT_M_S = 299_792_458.0
_ARCSEC_PER_RADIAN = 180.0 / math.pi * 3600.0

# -- Per-field formatters --
# Each formatter receives the raw attribute value and returns either a
# string (the rendered value) or None (skip this field). The unit is in the
# field's name, so a value renders as a bare number. Anything not in this
# dict falls through to _format_generic.


def _fmt_range(value: tuple[float, float]) -> str:
    return f"{value[0]:.6g} to {value[1]:.6g}"


def _fmt_time_range(value: tuple[datetime, datetime]) -> str:
    return f"{value[0].isoformat()} to {value[1].isoformat()}"


def _fmt_seconds_by_name(value: dict[str, float]) -> str | None:
    if not value:
        return None
    return ", ".join(f"{name} {seconds:.6g}" for name, seconds in value.items())


def _fmt_spw_info(value: list[dict[str, Any]]) -> str | None:
    if not value:
        return None
    return "; ".join(
        f"spw{entry['spw_id']}:{entry['n_channels']}ch:"
        f"{entry['freq_start_hz'] / 1e9:.3f}-{entry['freq_end_hz'] / 1e9:.3f}GHz"
        for entry in value
    )


_FIELD_FORMATTERS: dict[str, Callable[[Any], str | None]] = {
    "frequency_range_hz": _fmt_range,
    "baseline_lengths_m": _fmt_range,
    "uv_range_m": _fmt_range,
    "uv_range_wavelengths": _fmt_range,
    "time_range": _fmt_time_range,
    "time_on_source_s": _fmt_seconds_by_name,
    "spectral_window_info": _fmt_spw_info,
}


def _format_generic(value: object) -> str | None:
    """Fallback renderer for values without a dedicated formatter."""
    if value is None:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return ", ".join(f"{item:.6g}" if isinstance(item, float) else str(item) for item in value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


class MSInfo(BaseModel):
    """Structured metadata snapshot of a MeasurementSet.

    Populate via :meth:`from_path`, which opens the MS with python-casacore,
    reads the subtables and TaQL aggregates of the main table, and closes everything before
    returning. All fields are frozen after construction.
    """

    model_config = ConfigDict(
        frozen=True,
        validate_assignment=True,
        arbitrary_types_allowed=True,
        str_strip_whitespace=True,
    )

    __display_groups__: ClassVar[list[dict[str, Any]]] = [
        {
            "title": "Observation",
            "key": "observation",
            "fields": ["telescope", "observer", "project", "observation_date", "observation_id"],
        },
        {
            "title": "Array",
            "key": "array",
            "fields": [
                "number_of_antennas",
                "antenna_names",
                "number_of_baselines",
                "dish_diameters_m",
            ],
        },
        {
            "title": "Frequency",
            "key": "frequency",
            "fields": [
                "central_frequency_hz",
                "observing_frequency_ghz",
                "channel_width_hz",
                "channel_width_km_s",
                "total_bandwidth_hz",
                "bandwidth_mhz",
                "frequency_range_hz",
                "number_of_channels",
                "number_of_spectral_windows",
                "is_multi_spw",
                "spectral_window_info",
            ],
        },
        {
            "title": "Data Dimensions",
            "key": "data_dimensions",
            "fields": [
                "number_of_rows",
                "number_of_polarizations",
                "number_of_timesteps",
                "total_visibilities",
            ],
        },
        {
            "title": "Temporal",
            "key": "temporal",
            "fields": [
                "time_range",
                "integration_times_s",
                "total_observation_time_s",
                "time_on_source_s",
            ],
        },
        {
            "title": "Spatial / Pointing",
            "key": "spatial",
            "fields": [
                "phase_center_ra_deg",
                "phase_center_dec_deg",
                "field_names",
                "number_of_fields",
                "is_multi_field",
            ],
        },
        {
            "title": "Polarization",
            "key": "polarization",
            "fields": ["polarization_types", "stokes_types"],
        },
        {
            "title": "UV Coverage",
            "key": "uv_coverage",
            "fields": [
                "baseline_lengths_m",
                "longest_baseline_km",
                "uv_range_m",
                "uv_range_wavelengths",
                "angular_resolution_arcsec",
                "observed_resolution_arcsec",
                "largest_angular_scale_arcsec",
                "wavelength_over_dish_diameter_deg",
            ],
        },
        {
            "title": "Data Columns",
            "key": "data_columns",
            "fields": [
                "has_data",
                "has_corrected_data",
                "has_model_data",
                "available_data_columns",
                "nonzero_data_columns",
                "data_column_info",
                "main_table_columns",
            ],
        },
        {
            "title": "Scan / State",
            "key": "scan_state",
            "fields": ["number_of_scans", "scan_intents", "state_ids"],
        },
        {
            "title": "File Info",
            "key": "file_info",
            "fields": ["size_on_disk_mb", "creation_date", "last_modified"],
        },
        {
            "title": "Software",
            "key": "software",
            "fields": ["casa_version", "history_summary"],
        },
    ]

    # === Observational ===
    path: Annotated[Path, Field(description="Absolute path to the MS directory")]
    telescope: Annotated[str, Field(min_length=1, description="Telescope or array name")]
    observer: Annotated[str | None, Field(default=None)]
    project: Annotated[str | None, Field(default=None)]
    observation_date: Annotated[datetime | None, Field(default=None)]
    observation_id: Annotated[str | None, Field(default=None)]

    # === Array ===
    number_of_antennas: Annotated[int, Field(ge=0)]
    antenna_names: Annotated[list[str], Field(default_factory=list)]
    antenna_positions_m: Annotated[list[tuple[float, float, float]] | None, Field(default=None)]
    array_center_m: Annotated[tuple[float, float, float] | None, Field(default=None)]
    dish_diameters_m: Annotated[list[float], Field(default_factory=list)]

    # === Data dimensions ===
    number_of_rows: Annotated[int, Field(ge=0)]
    number_of_channels: Annotated[int, Field(ge=0)]
    number_of_polarizations: Annotated[int, Field(ge=0, le=4)]
    number_of_baselines: Annotated[int, Field(ge=0)]
    number_of_timesteps: Annotated[int, Field(default=0, ge=0)]
    number_of_spectral_windows: Annotated[int, Field(ge=0)]

    # === Frequency ===
    central_frequency_hz: Annotated[float, Field(ge=0.0)]
    channel_width_hz: Annotated[float, Field(ge=0.0)]
    total_bandwidth_hz: Annotated[float, Field(ge=0.0)]
    frequency_range_hz: Annotated[tuple[float, float], Field()]
    spectral_window_info: Annotated[list[dict[str, Any]], Field(default_factory=list)]

    # === Temporal ===
    time_range: Annotated[tuple[datetime, datetime] | None, Field(default=None)]
    integration_times_s: Annotated[list[float], Field(default_factory=list)]
    total_observation_time_s: Annotated[float | None, Field(default=None, ge=0.0)]
    time_on_source_s: Annotated[dict[str, float] | None, Field(default=None)]

    # === Spatial / Pointing ===
    phase_center_ra_deg: Annotated[float, Field(ge=0.0, lt=360.0)]
    phase_center_dec_deg: Annotated[float, Field(ge=-90.0, le=90.0)]
    field_names: Annotated[list[str], Field(default_factory=list)]
    number_of_fields: Annotated[int, Field(default=1, ge=0)]

    # === Polarization ===
    polarization_types: Annotated[list[str], Field(default_factory=list)]
    stokes_types: Annotated[list[str] | None, Field(default=None)]

    # === Data columns ===
    has_data: Annotated[bool, Field(default=True)]
    has_corrected_data: Annotated[bool, Field(default=False)]
    has_model_data: Annotated[bool, Field(default=False)]
    available_data_columns: Annotated[list[str], Field(default_factory=list)]
    nonzero_data_columns: Annotated[list[str], Field(default_factory=list)]
    data_column_info: Annotated[list[str], Field(default_factory=list)]
    main_table_columns: Annotated[list[str], Field(default_factory=list)]

    # === UV coverage ===
    baseline_lengths_m: Annotated[tuple[float, float] | None, Field(default=None)]
    uv_range_m: Annotated[tuple[float, float] | None, Field(default=None)]

    # === Scan / State ===
    number_of_scans: Annotated[int | None, Field(default=None, ge=0)]
    scan_intents: Annotated[list[str], Field(default_factory=list)]
    state_ids: Annotated[list[int], Field(default_factory=list)]

    # === File info ===
    size_on_disk_mb: Annotated[float | None, Field(default=None, ge=0.0)]
    creation_date: Annotated[datetime | None, Field(default=None)]
    last_modified: Annotated[datetime | None, Field(default=None)]

    # === Software ===
    casa_version: Annotated[str | None, Field(default=None)]
    history_summary: Annotated[list[str], Field(default_factory=list)]

    # -- Validators --

    @field_validator("path", mode="before")
    @classmethod
    def _validate_path(cls, v: object) -> Path:
        if isinstance(v, (str, Path)):
            return Path(v).absolute()
        raise ValueError(f"path must be str or Path, got {type(v)}")

    @field_validator("frequency_range_hz")
    @classmethod
    def _validate_frequency_range(cls, v: tuple[float, float]) -> tuple[float, float]:
        if v[0] > v[1]:
            raise ValueError(f"min frequency {v[0]} > max frequency {v[1]}")
        return v

    @field_validator("time_range")
    @classmethod
    def _validate_time_range(
        cls, v: tuple[datetime, datetime] | None
    ) -> tuple[datetime, datetime] | None:
        if v is not None and v[0] > v[1]:
            raise ValueError(f"start time {v[0]} > end time {v[1]}")
        return v

    @field_validator("baseline_lengths_m")
    @classmethod
    def _validate_baseline_lengths(
        cls, v: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        if v is not None and v[0] > v[1]:
            raise ValueError(f"min baseline {v[0]} > max baseline {v[1]}")
        return v

    @model_validator(mode="after")
    def _validate_consistency(self) -> Self:
        length_checks = [
            (
                "polarization_types",
                self.polarization_types,
                "number_of_polarizations",
                self.number_of_polarizations,
            ),
            (
                "antenna_names",
                self.antenna_names,
                "number_of_antennas",
                self.number_of_antennas,
            ),
            (
                "field_names",
                self.field_names,
                "number_of_fields",
                self.number_of_fields,
            ),
        ]
        for list_name, list_value, count_name, count_value in length_checks:
            if list_value and len(list_value) != count_value:
                raise ValueError(
                    f"{list_name} length ({len(list_value)}) != {count_name} ({count_value})"
                )
        return self

    # -- Factory --

    @classmethod
    def from_path(cls, ms_path: str | Path) -> Self:
        parsed = Path(ms_path).absolute()
        if not parsed.exists():
            raise FileNotFoundError(f"Cannot find MS at '{parsed}'")
        if not parsed.is_dir():
            raise ValueError(f"MS path must be a directory: '{parsed}'")
        return cls(**extract_ms_metadata(parsed))

    # -- Computed fields --

    def _wavelength_m(self) -> float | None:
        """lambda_0 = c / nu_0 at the reference frequency of the first spectral window."""
        return SPEED_OF_LIGHT_M_S / self.central_frequency_hz if self.central_frequency_hz else None

    @computed_field
    @property
    def observing_frequency_ghz(self) -> float:
        return self.central_frequency_hz / 1e9

    @computed_field
    @property
    def bandwidth_mhz(self) -> float:
        return self.total_bandwidth_hz / 1e6

    @computed_field
    @property
    def channel_width_km_s(self) -> float | None:
        """Delta v = c * Delta nu / nu_0, the channel width as a velocity at nu_0."""
        if not self.central_frequency_hz:
            return None
        return SPEED_OF_LIGHT_M_S * self.channel_width_hz / self.central_frequency_hz / 1000.0

    @computed_field
    @property
    def longest_baseline_km(self) -> float | None:
        return self.baseline_lengths_m[1] / 1000.0 if self.baseline_lengths_m else None

    @computed_field
    @property
    def angular_resolution_arcsec(self) -> float | None:
        """lambda_0 / B_max over the physical baselines with data.

        A physical length bounds each of its projections, so this is the
        finest resolution the array reaches at any hour angle, not this
        observation's (that is ``observed_resolution_arcsec``).
        """
        wavelength = self._wavelength_m()
        if wavelength is None or not self.baseline_lengths_m or self.baseline_lengths_m[1] <= 0:
            return None
        return wavelength / self.baseline_lengths_m[1] * _ARCSEC_PER_RADIAN

    @computed_field
    @property
    def observed_resolution_arcsec(self) -> float | None:
        """lambda_0 / q_max, q the longest projected uv distance in this observation."""
        wavelength = self._wavelength_m()
        if wavelength is None or not self.uv_range_m or self.uv_range_m[1] <= 0:
            return None
        return wavelength / self.uv_range_m[1] * _ARCSEC_PER_RADIAN

    @computed_field
    @property
    def largest_angular_scale_arcsec(self) -> float | None:
        """lambda_0 / B_min over the physical baselines with data.

        A projected baseline can be shorter than its physical length, so the
        observation may see larger scales than this.
        """
        wavelength = self._wavelength_m()
        if wavelength is None or not self.baseline_lengths_m or self.baseline_lengths_m[0] <= 0:
            return None
        return wavelength / self.baseline_lengths_m[0] * _ARCSEC_PER_RADIAN

    @computed_field
    @property
    def uv_range_wavelengths(self) -> tuple[float, float] | None:
        """The projected uv range divided by lambda_0."""
        wavelength = self._wavelength_m()
        if wavelength is None or not self.uv_range_m:
            return None
        return (self.uv_range_m[0] / wavelength, self.uv_range_m[1] / wavelength)

    @computed_field
    @property
    def wavelength_over_dish_diameter_deg(self) -> list[float]:
        """lambda_0 / D for each distinct dish diameter D.

        The primary beam's full width at half maximum is k * lambda_0 / D,
        where k (about 1.0 to 1.3) depends on the dish's illumination and is
        left to the caller.
        """
        wavelength = self._wavelength_m()
        if wavelength is None:
            return []
        return [math.degrees(wavelength / size) for size in self.dish_diameters_m if size > 0]

    @computed_field
    @property
    def is_multi_field(self) -> bool:
        return self.number_of_fields > 1

    @computed_field
    @property
    def is_multi_spw(self) -> bool:
        return self.number_of_spectral_windows > 1

    @computed_field
    @property
    def total_visibilities(self) -> int:
        return self.number_of_rows * self.number_of_channels * self.number_of_polarizations

    # -- Display --

    _SUMMARY_FIELDS: ClassVar[tuple[str, ...]] = (
        "telescope",
        "observation_date",
        "number_of_antennas",
        "number_of_fields",
        "number_of_spectral_windows",
        "field_names",
        "time_range",
        "time_on_source_s",
        "observing_frequency_ghz",
        "bandwidth_mhz",
        "available_data_columns",
        "nonzero_data_columns",
        "data_column_info",
        "size_on_disk_mb",
    )

    def to_report(self, sections: list[str] | None = None, title: str | None = None) -> str:
        """Render selected display groups as an F3 key/value report.

        ``sections`` is a list of group keys (see ``__display_groups__``);
        ``None`` renders every group. ``title`` overrides the header line
        (defaults to the absolute MS path) so a caller can echo back the
        path the way it was given instead of the resolved absolute one.
        """
        selected = set(sections) if sections else None
        lines: list[str] = [f"# {title if title is not None else self.path}"]

        first_group = True
        for group in self.__display_groups__:
            if selected is not None and group["key"] not in selected:
                continue
            rows: list[str] = []
            for field_name in group["fields"]:
                rendered = self._render_field(field_name)
                if rendered is None:
                    continue
                rows.append(f"{field_name}: {rendered}")
            if not rows:
                continue
            if not first_group:
                lines.append("")
            first_group = False
            lines.append(group["key"])
            lines.extend(rows)

        return "\n".join(lines) + "\n"

    def summary_report(self, title: str | None = None) -> str:
        """The quick-glance fields, under the same names `values` accepts (#47)."""
        lines: list[str] = [f"# {title if title is not None else self.path}"]
        for field_name in self._SUMMARY_FIELDS:
            rendered = self._render_field(field_name)
            lines.append(f"{field_name}: {rendered if rendered is not None else 'null'}")
        return "\n".join(lines) + "\n"

    def _render_field(self, field_name: str) -> str | None:
        value = getattr(self, field_name, None)
        formatter = _FIELD_FORMATTERS.get(field_name)
        if formatter is not None and value is not None:
            return formatter(value)
        return _format_generic(value)
