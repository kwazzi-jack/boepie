"""MCP tools for querying stimela cab definitions and documentation.

These read the same resolved config stimela itself uses, loaded from the
libraries named by `pipeline.sources` (`cultcargo::` by default). Every
schema here has been through `Cab.finalize`, so nested parameter groups
appear flattened - `input_ms.path`, not an opaque `input_ms` mapping.

Parameter volume is the thing to watch: cult-cargo's `wsclean` alone
declares 171 inputs. Hence the `detail` ceiling (stimela's own
`ParameterCategory`, defaulting to `optional` exactly as `stimela doc`
does) and `get_cab_docs`'s `params` filter.
"""

from __future__ import annotations

import fnmatch
from typing import Any, Literal

from pydantic import BaseModel, Field

from boepie.pipeline._table import write_csv
from boepie.pipeline.runner import (
    DEFAULT_DETAIL,
    CabParam,
    DetailLevel,
    list_cabs_with_info,
    load_cab_schema,
)
from boepie.pipeline.stimela_config import (
    StimelaConfigError,
    describe_sources,
    loaded_config,
    skipped_sources_note,
)

# Canonical field order for get_cab_params output. No "examples": scabha
# parameters do not carry any, and the column was emitting a literal "null"
# on every row.
_AVAILABLE_FIELDS: list[str] = [
    "dtype",
    "info",
    "required",
    "default",
    "choices",
    "writable",
    "category",
]

_DETAIL_HELP = (
    "How much of the schema to include, as stimela's own parameter "
    "categories: 'required' is required inputs only, 'optional' (the "
    "default, and what `stimela doc` shows) adds everything settable, "
    "'implicit' adds parameters the cab fills in itself, 'obscure' and "
    "'hidden' add the rest."
)


def list_cabs(pattern: str | None = None) -> str:
    """List available cab (containerised application bundle) definitions.

    Use this to discover what tools are available before building a recipe.
    Narrow with an fnmatch ``pattern`` (e.g. ``casa.*``, ``*clean*``); omit
    it to list everything.

    Returns a count line followed by a CSV table of ``cab``, ``description``.
    """
    try:
        config = loaded_config()
        all_cabs = list_cabs_with_info(config)
    except StimelaConfigError as error:
        return f"Error: {error}"
    # A library boepie found and could not load is named before the count,
    # since that count is otherwise a claim about the whole environment.
    skipped = skipped_sources_note(config.skipped_sources)
    total = len(all_cabs)
    if not all_cabs:
        return skipped + (
            f"Error: no cab definitions found in the configured stimela sources "
            f"({describe_sources()}). Name a library to load in "
            f"BOEPIE_PIPELINE_SOURCES, comma-separated."
        )

    if pattern:
        all_cabs = [row for row in all_cabs if fnmatch.fnmatch(row["cab"], pattern)]
        if not all_cabs:
            return skipped + f"No cabs match the pattern '{pattern}'."

    header = f"# showing {len(all_cabs)} of {total} cabs\n"
    return skipped + header + write_csv(all_cabs, ["cab", "description"])


class GetCabDocsInput(BaseModel):
    cab_name: str = Field(
        description="Cab name, e.g. 'wsclean', 'quartical', 'casa.bandpass'. See list_cabs for names."
    )
    params: list[str] | None = Field(
        default=None,
        description="Restrict output to these parameter names. Omit for every parameter.",
    )
    detail: DetailLevel = Field(default=DEFAULT_DETAIL, description=_DETAIL_HELP)


def get_cab_docs(input: GetCabDocsInput) -> str:
    """Get full parameter documentation for a cab: descriptions, defaults, choices.

    Use this when learning a new tool. For quick name/type confirmation,
    use ``get_cab_schema`` instead. Big cabs run to well over a hundred
    parameters, so pass ``params`` when you already know what you are after.

    Returns a compact text report of the cab's inputs and outputs, including
    descriptions, defaults, and choices.
    """
    try:
        schema = load_cab_schema(input.cab_name, detail=input.detail)
    except (ValueError, StimelaConfigError) as error:
        return f"Error: {error}"

    if input.params is not None:
        params_set = set(input.params)
        schema = schema.model_copy(
            update={
                "inputs": {
                    name: param
                    for name, param in schema.inputs.items()
                    if name in params_set
                },
                "outputs": {
                    name: param
                    for name, param in schema.outputs.items()
                    if name in params_set
                },
            }
        )

    return schema.to_compact()


class GetCabSchemaInput(BaseModel):
    cab_name: str = Field(
        description="Cab name, e.g. 'wsclean', 'quartical', 'casa.bandpass'."
    )
    section: Literal["inputs", "outputs", "all"] = Field(
        default="all", description="Which section(s) to include."
    )
    detail: DetailLevel = Field(default=DEFAULT_DETAIL, description=_DETAIL_HELP)


def get_cab_schema(input: GetCabSchemaInput) -> str:
    """Get a compact CSV schema for a cab: parameter names, types, and flags.

    Cheapest way to confirm a parameter exists and see its dtype - no
    descriptions, defaults, or choices; use ``get_cab_docs`` for those.

    Returns required inputs (``param,dtype,writable``), then optional inputs
    and outputs (``param,dtype``), each under its own header line.
    """
    try:
        schema = load_cab_schema(input.cab_name, detail=input.detail)
    except (ValueError, StimelaConfigError) as error:
        return f"Error: {error}"

    parts: list[str] = []

    if input.section in ("inputs", "all"):
        required = [
            (name, param) for name, param in schema.inputs.items() if param.required
        ]
        optional = [
            (name, param) for name, param in schema.inputs.items() if not param.required
        ]

        if required:
            parts.append(f"# {input.cab_name} inputs")
            parts.append(
                write_csv(
                    [
                        {
                            "param": name,
                            "dtype": param.dtype,
                            "writable": str(param.writable).lower(),
                        }
                        for name, param in required
                    ],
                    ["param", "dtype", "writable"],
                )
            )

        if optional:
            parts.append("# optional")
            parts.append(
                write_csv(
                    [{"param": name, "dtype": param.dtype} for name, param in optional],
                    ["param", "dtype"],
                )
            )

    if input.section in ("outputs", "all") and schema.outputs:
        parts.append(f"# {input.cab_name} outputs")
        parts.append(
            write_csv(
                [
                    {"param": name, "dtype": param.dtype}
                    for name, param in schema.outputs.items()
                ],
                ["param", "dtype"],
            )
        )

    return "\n".join(parts)


class CabParamSpec(BaseModel):
    section: Literal["inputs", "outputs"] = Field(
        default="inputs",
        description="Which side of the cab schema to look up params in.",
    )
    params: list[str] = Field(
        description="Parameter names or fnmatch patterns, e.g. ['*', '*freq*', 'niter']."
    )


class GetCabParamsInput(BaseModel):
    fields: list[
        Literal[
            "dtype", "info", "required", "default", "choices", "writable", "category"
        ]
    ] = Field(
        default=[],
        description="Fields to return for every matched parameter. Empty means all fields.",
    )
    cabs: dict[str, CabParamSpec] = Field(
        description="Cab name mapped to the section and parameter patterns to query in it."
    )
    detail: DetailLevel = Field(default=DEFAULT_DETAIL, description=_DETAIL_HELP)


def _param_field_value(param: CabParam, field: str) -> str:
    """Return a string-serialised value for one field of a CabParam."""
    if field == "dtype":
        return param.dtype or "null"
    if field == "info":
        return param.info or "null"
    if field == "required":
        return str(param.required).lower()
    if field == "default":
        return str(param.default) if param.default is not None else "null"
    if field == "choices":
        return ";".join(param.choices) if param.choices else "null"
    if field == "writable":
        return str(param.writable).lower()
    # category: stimela's own detail level for this parameter
    return param.category


def get_cab_params(input: GetCabParamsInput) -> str:
    """Batch lookup of parameter fields across one or more cabs.

    Most token-efficient way to verify or compare many parameters across one
    or more cabs in a single call. ``cabs`` maps each cab name to a section
    and a list of fnmatch parameter patterns (``["*"]`` for all).

    Returns a count line followed by a CSV table: ``cab``, ``section``,
    ``param``, then the requested fields. A cab that does not exist is
    reported on its own ``# error`` line before the count line instead of
    sinking the batch; a pattern that matches nothing is silently skipped.

    Example:
      fields: ["dtype", "default", "choices"]
      cabs:
        wsclean: {section: inputs, params: ["ms", "niter", "auto-threshold"]}
        casa.bandpass: {section: inputs, params: ["*"]}
    """
    field_columns = [
        f for f in _AVAILABLE_FIELDS if not input.fields or f in set(input.fields)
    ]
    columns = ["cab", "section", "param"] + field_columns

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    shown_cabs: set[str] = set()

    for cab_name, spec in input.cabs.items():
        try:
            schema = load_cab_schema(cab_name, detail=input.detail)
        except ValueError:
            errors.append(f"# error: no cab '{cab_name}'")
            continue
        except StimelaConfigError as error:
            errors.append(f"# error: {error}")
            continue

        param_pool = schema.inputs if spec.section == "inputs" else schema.outputs

        # Expand fnmatch patterns, preserving schema order and deduplicating.
        seen: set[str] = set()
        matched: list[str] = []
        for pattern in spec.params:
            for param_name in fnmatch.filter(param_pool.keys(), pattern):
                if param_name not in seen:
                    matched.append(param_name)
                    seen.add(param_name)

        for param_name in matched:
            row: dict[str, Any] = {
                "cab": cab_name,
                "section": spec.section,
                "param": param_name,
            }
            for field in field_columns:
                row[field] = _param_field_value(param_pool[param_name], field)
            rows.append(row)
        if matched:
            shown_cabs.add(cab_name)

    count_line = f"# showing {len(rows)} params across {len(shown_cabs)} cabs"
    return "\n".join([*errors, count_line, write_csv(rows, columns)])
