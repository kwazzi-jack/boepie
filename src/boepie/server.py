"""The MCP server: boepie's stimela and MeasurementSet tools."""

from __future__ import annotations

from fastmcp import FastMCP

from boepie.instructions import instructions_for
from boepie.kennis_pack import read_kennis_holding
from boepie.pipeline.cabs import (
    get_cab_docs,
    get_cab_params,
    get_cab_schema,
    list_cabs,
)
from boepie.pipeline.measurement_set import (
    get_ms_fields,
    get_ms_info,
    get_ms_summary,
)
from boepie.pipeline.recipe import (
    get_recipe_docs,
    list_recipes,
    run_recipe,
    validate_recipe,
)


def create_server() -> FastMCP:
    """The server, with its instructions read from what kennis holds now.

    Read once, here, rather than per call: a client reads `instructions`
    once, when it connects, so a pack added later is reflected at the next
    server start - the same bargain kennis makes for its own block.
    """
    server = FastMCP("boepie", instructions=instructions_for(read_kennis_holding()))

    # -- Cab tools --
    server.tool(list_cabs)
    server.tool(get_cab_docs)
    server.tool(get_cab_schema)
    server.tool(get_cab_params)

    # -- Recipe tools --
    server.tool(list_recipes)
    server.tool(get_recipe_docs)
    server.tool(validate_recipe)
    server.tool(run_recipe)

    # -- MeasurementSet inspection tools --
    server.tool(get_ms_summary)
    server.tool(get_ms_info)
    server.tool(get_ms_fields)
    return server
