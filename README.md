# boepie

An MCP server for radio interferometry data reduction. It gives an AI agent
tools for stimela - the cabs and recipes of the installed stimela libraries,
recipe validation and execution - and for inspecting MeasurementSets.

boepie runs inside the workspace's own Python environment, the one that
holds stimela and its libraries, so every answer reflects the versions
installed there. It declares no scientific package itself: what is missing
is reported, with the command that installs it, and the tools that need it
refuse with that message rather than failing.

Licence: GPL-3.0-or-later.

## Install

In the workspace's `uv` project:

```
uv add boepie
```

Then the scientific packages each group of tools needs:

| tools | install |
|---|---|
| stimela cabs and recipes | `uv add "stimela>=2.2.0rc1" "scabha @ git+https://github.com/kwazzi-jack/scabha.git@43af1f135b244a40dd52b7176c314f46a4535deb" "cult-cargo @ git+https://github.com/kwazzi-jack/cult-cargo.git@875f3bc5ec998d1a179722e9cac42f63c95ffcf7"` |
| MeasurementSet inspection | `uv add python-casacore numpy "dask-ms[xarray]"` |

The stimela command names two forks rather than the released scabha
2.2.0rc4 and cult-cargo 0.3.0rc0: under that released pair none of
cult-cargo's cabs load. boepie recognises the released pair and says so.

Python 3.12 and 3.13, on Linux.

## Set up a workspace

```
uv run boepie setup
```

registers this environment's boepie with Claude Code for the project (in
`.mcp.json`) and, when [kennis](https://github.com/kwazzi-jack/kennis) is
installed, hands it boepie's knowledge pack. `boepie register --agents ...`
writes the configuration for other agents: Copilot, VS Code, Codex, Gemini.

```
uv run boepie doctor
```

prints what the server would see: boepie's version, the interpreter and its
environment, each scientific package with its version and install source,
which tool groups are available, any known problem with the installed
versions, and what kennis holds. It exits 1 when a tool group is
unavailable.

`boepie serve` starts the server on stdio; an agent runs it, not a person.

## Tools

| tool | what it answers |
|---|---|
| `list_cabs` | the cabs of the installed libraries, filtered by an fnmatch pattern |
| `cab_docs` | parameters of one or more cabs as a table: types, defaults, and, for parameters you name, choices and descriptions |
| `list_recipes` | the recipes the installed libraries define, or a file holds |
| `recipe_docs` | a recipe's inputs, outputs and steps, or its YAML source |
| `validate_recipe` | `stimela run --dry-run` on a recipe, with the inputs you would run it with |
| `run_recipe` | runs a validated recipe on a chosen backend |
| `ms_info` | exact metadata of one or more MeasurementSets: a summary, sections (observation, array, frequency, time and time on source, polarisation, uv coverage and resolution, data columns, scans), or chosen values as CSV |
| `ms_statistics` | flagged fractions, exact, for the whole MeasurementSet or by field, spectral window, scan, antenna or correlation; amplitude and noise statistics of a visibility column, exact over every row and channel, or estimated from `max_rows` and `max_channels` when asked |
| `runtime_status` | the same report as `boepie doctor` |

## Knowledge

boepie ships a kennis pack, *Radio interferometry data reduction*
(`radio-data-reduction`): guides to recipe structure, cabs and pipeline
strategy, the documentation of stimela, QuartiCal and WSClean, and the
papers behind the cabs. `boepie setup` installs it into kennis; `kennis
corpus sync` then fetches its documents. Without kennis, boepie's tools work
as before and its instructions say that nothing can be searched.

## Development

```
uv sync
uv run pytest
uv run scripts/inject.py
```

The `stack` dependency group holds the scientific packages the tests need;
tests that need them are in `tests/stack/`. `scripts/inject.py` puts each
defect a test exists to catch into the source, checks the test fails, and
restores the source.
