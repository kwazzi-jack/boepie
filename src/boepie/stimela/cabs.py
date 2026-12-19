"""MCP tools for querying stimela cab definitions and documentation.

These read the same resolved config stimela itself uses, loaded from the
libraries named by `pipeline.sources` (`cultcargo::` by default). Every
schema here has been through `Cab.finalize`, so nested parameter groups
appear flattened - `input_ms.path`, not an opaque `input_ms` mapping.

Parameter volume is the thing to watch: cult-cargo's `wsclean` alone
declares 171 inputs. Hence the `detail` ceiling (stimela's own
`ParameterCategory`, defaulting to `optional` exactly as `stimela doc`
does) and `cab_docs`'s `params` filter and its default columns.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import Field

from boepie._table import write_csv
from boepie.stimela.configuration import (
    StimelaConfigError,
    describe_sources,
    loaded_config,
    skipped_sources_note,
)
from boepie.stimela.runner import (
    DEFAULT_DETAIL,
    CabParam,
    DetailLevel,
    list_cabs_with_info,
    load_cab_schema,
)

type Column = Literal["dtype", "required", "default", "choices", "info", "writable", "category"]

# Without `params` the caller is surveying a cab, and descriptions are most
# of the cost: on wsclean's 171 inputs they take the table from about 8 to
# about 27 thousand characters. Naming parameters means they are wanted.
_SURVEY_COLUMNS: tuple[Column, ...] = ("dtype", "required", "default")
_NAMED_COLUMNS: tuple[Column, ...] = ("dtype", "required", "default", "choices", "info")

_DETAIL_HELP = (
    "Parameter ceiling, stimela's own categories: required, optional (default; "
    "what `stimela doc` shows), implicit, obscure, hidden."
)


def list_cabs(pattern: str | None = None) -> str:
    """List the cabs (containerised tools) the installed stimela libraries define.

    Narrow with an fnmatch ``pattern`` (``casa.*``, ``*clean*``); omit it
    for everything. Answers a count line, then CSV ``cab,description``.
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


def _cell(param: CabParam, column: Column) -> str:
    """One parameter's value for one column, as CSV text."""
    match column:
        case "dtype":
            return param.dtype
        case "required":
            return str(param.required).lower()
        case "default":
            # An implicit parameter's value is what it will be, which is
            # what a reader of the default column wants to know.
            if param.implicit is not None:
                return f"implicit: {param.implicit}"
            return "" if param.default is None else str(param.default)
        case "choices":
            return ";".join(param.choices or [])
        case "info":
            return param.info
        case "writable":
            return str(param.writable).lower()
        case "category":
            return param.category


def _matching(names: Sequence[str], patterns: Sequence[str]) -> list[str]:
    """The names any pattern matches, in schema order, each once."""
    if not patterns:
        return list(names)
    return [name for name in names if any(fnmatch.fnmatch(name, p) for p in patterns)]


def cab_docs(
    cabs: Annotated[
        list[str], Field(description="Cab names as list_cabs gives them, e.g. ['wsclean'].")
    ],
    params: Annotated[
        list[str] | None,
        Field(description="Parameter names or fnmatch patterns ('*freq*'); omit for all."),
    ] = None,
    columns: Annotated[
        list[Column] | None,
        Field(description="Columns after `param`; omit for the defaults below."),
    ] = None,
    section: Literal["inputs", "outputs", "all"] = "all",
    detail: Annotated[DetailLevel, Field(description=_DETAIL_HELP)] = DEFAULT_DETAIL,
) -> str:
    """Document cab parameters: types, defaults, choices, descriptions.

    Answers, for each cab and section, a heading ``# <cab> <section> (<n>)``
    and a CSV table ``param,<columns>``. Without ``params`` the columns are
    dtype,required,default; naming ``params`` adds choices,info. Large cabs
    exceed a hundred parameters (wsclean 171), so name the ones you need.
    An unknown cab is an ``# error`` line and the rest still answer.
    """
    chosen: Sequence[Column] = columns or (_NAMED_COLUMNS if params else _SURVEY_COLUMNS)
    sections: tuple[Literal["inputs", "outputs"], ...] = (
        ("inputs", "outputs") if section == "all" else (section,)
    )
    patterns = params or []
    parts: list[str] = []
    for cab in cabs:
        try:
            schema = load_cab_schema(cab, detail=detail)
        except ValueError:
            parts.append(f"# error: no cab '{cab}'; list_cabs names the cabs installed")
            continue
        except StimelaConfigError as error:
            parts.append(f"# error: {cab}: {error}")
            continue
        matched_any = False
        for side in sections:
            pool = schema.inputs if side == "inputs" else schema.outputs
            names = _matching(list(pool), patterns)
            if not names:
                continue
            matched_any = True
            rows = [
                {"param": name} | {column: _cell(pool[name], column) for column in chosen}
                for name in names
            ]
            parts.append(f"# {cab} {side} ({len(rows)})")
            parts.append(write_csv(rows, ["param", *chosen]).rstrip("\n"))
        # Said once per cab: with `section="all"`, input names never match
        # among the outputs, and a line per section would read as a fault.
        if patterns and not matched_any:
            parts.append(f"# {cab}: no parameter matches {', '.join(patterns)}")
    return "\n".join(parts)
