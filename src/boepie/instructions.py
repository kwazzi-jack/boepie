"""What the server tells a model about itself, once per session.

A written part describes boepie's own tools. A closing section depends on
what kennis holds, read at server start: knowledge - stimela's
documentation, the papers behind its cabs, guides to pipeline strategy - is
kennis's, and the agent should be sent there only when kennis actually has
it. Telling a model to search for something that is not held produces
confident searches over nothing.

**It costs tokens on every session**, and its size is something the PhD
measures. Change it deliberately, with Brian's approval and the before and
after counts, never as part of an unrelated change.
"""

from __future__ import annotations

from boepie.kennis_pack import (
    PACK_ID,
    PACK_NAME,
    KennisCannotAnswer,
    KennisHolding,
    KennisNotInstalled,
    PackHeld,
    PackNotHeld,
)

_ABOUT = """\
boepie serves stimela, a radio-astronomy pipeline framework that chains \
containerised tools ("cabs") through YAML recipes. Cabs come from the \
stimela libraries installed beside boepie - cult-cargo by default - and \
cover imaging, calibration, flagging and source finding (wsclean, \
quartical, pfb.*, casa.*, breizorro, ...). Every tool reads the \
configuration stimela itself resolves, so its answers match the installed \
versions.

## Use these tools, do not improvise
Never guess a parameter name, type, default or choice: confirm it with \
`cab_docs`. Do not run stimela or a cab binary from a shell, do not read \
cab YAML out of an installed library (`cab_docs` already resolves its \
inheritance and nesting), and do not open a MeasurementSet with casacore \
yourself. Do not modify an installed library. Never run a recipe that has \
not validated. A tool that answers "Unavailable here" cannot run in this \
environment: tell the user what it names as missing and how to install it, \
call `runtime_status` for the whole picture, and do not work around it.

## Building a recipe
0. Prior art: `list_recipes` lists the recipes the installed libraries \
define; `list_recipes(source=...)` adds those in a file or `module::path` \
the user names. `recipe_docs` gives a recipe's inputs, outputs and \
steps, and `raw=True` its YAML source. Adapting one beats starting from \
nothing.
1. Discover: `list_cabs` with an fnmatch pattern (`*clean*`, `casa.*`, \
`pfb.???`, `[wq]*`) rather than the whole catalogue.
2. Inspect: `cab_docs(cabs=[...])` for parameter names, types and \
defaults, several cabs in one call; name `params=[...]` for their \
descriptions and choices, since large cabs exceed a hundred parameters.
3. Write the recipe to a file on disk.
4. Validate: `validate_recipe(recipe=..., source=<file>, params={...})` \
runs `stimela run --dry-run` with the inputs you mean to run it with.
5. Execute: `run_recipe` with the same arguments and the user's chosen \
backend, only after validation passes.

`detail` on `cab_docs` and `recipe_docs` sets the parameter ceiling: the \
default `optional` is everything a caller can set, `required` only what \
must be given, and `implicit`, `obscure`, `hidden` add what the cab \
normally fills itself. Change it only when a parameter you expected is \
missing.

## Inspecting a MeasurementSet
Inspect the data before choosing parameters for it; never guess its \
metadata.
1. `ms_info(ms=[...])`: telescope, antennas, time on source, frequency, \
columns, size. Start here.
2. `sections=["physical"]` for observation, array, frequency, time, \
pointing, polarisation, UV coverage and resolution; `sections=["data"]` \
for columns, files, history and scans. Individual groups mix with these.
3. `values=[...]`: chosen values, fnmatch patterns allowed, across one or \
more MeasurementSets, as CSV. Every name ends in its unit.
4. `ms_statistics(ms=[...])`: the flagged fraction; `by=[...]` breaks it \
down by field, spw, scan, antenna or correlation. \
`statistics=["amplitude", "noise"]` read a whole visibility column, which \
takes several passes; `max_rows` or `max_channels` give a faster \
estimate. Each answer says whether it is exact.\
"""

_KNOWLEDGE_HEADING = "\n\n## Knowledge\n"

# One sentence shared by the two cases where nothing about this work can
# be searched: what the agent should do instead of searching.
_NOTHING_TO_SEARCH = """\
Answer parameter questions from the tools above. For strategy and \
concepts, say when an answer rests on general knowledge rather than on \
these tools.\
"""


def instructions_for(holding: KennisHolding) -> str:
    """The block for a server started while kennis is in `holding`."""
    return _ABOUT + _KNOWLEDGE_HEADING + _knowledge(holding)


def _knowledge(holding: KennisHolding) -> str:
    match holding:
        case PackHeld(version=version):
            # kennis's own block lists the pack and says how to search and
            # read; this says only what kennis cannot know.
            return (
                f"kennis holds boepie's pack, {PACK_NAME} (version {version}): "
                f"guides to recipe structure, cabs and pipeline strategy, the "
                f"documentation of stimela, QuartiCal and WSClean, and the "
                f"papers behind the cabs. For how to structure a pipeline, what "
                f"a recipe-language feature means, or why a method works, "
                f"`search` kennis first. Parameter facts still come from the cab "
                f"tools above: they are live, and kennis's copy is not. The "
                f'guides are in `notes`: search them alone with `owners=["pack:{PACK_ID}"]`.'
            )
        case PackNotHeld():
            return (
                f"kennis is on this machine but does not hold boepie's pack, "
                f"{PACK_NAME}, so no documentation or literature for this work "
                f"can be searched. " + _NOTHING_TO_SEARCH
            )
        case KennisNotInstalled() | KennisCannotAnswer():
            return (
                "No kennis knowledge server is set up on this machine, so no "
                "documentation or literature for this work can be searched. " + _NOTHING_TO_SEARCH
            )
