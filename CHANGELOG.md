## v0.2.1 (2026-12-15)

### Fixed

- **Libraries installed editable are found.** A stimela library installed with `uv add --editable`, `uv pip install -e`, or as the workspace project's own package, was invisible to `list_cabs` and `list_recipes`: its installed file list names only a `.pth` file. Discovery now follows the directories that `.pth` file, or setuptools' editable finder, points at. No `BOEPIE_PIPELINE_SOURCES` entry is needed for it.
- **A recipe given through `source` is documented against its own includes.** `get_recipe_docs(source=...)` answered "unknown cab" for a step whose cab is defined in a file the recipe `_include`s; stimela checked the steps against the configuration without that file.
- **The stimela install command no longer admits every pre-release.** The command printed by refusals, `boepie doctor` and the README dropped `--prerelease=allow`, which also locked pre-releases of munch, omegaconf and pyparsing. The runtime report now has a `pre-releases` section naming any installed pre-release other than stimela, scabha and cult-cargo, with the command that returns them to releases.
- **`run_recipe` answers no longer carry about 1000 spaces before each line of stimela's profiling table.** A one-step run's answer went from 9533 to 2079 characters.

### Added

- Bug report and feature request forms for GitHub issues.

### Known problem

- **No recipe runs on Python 3.14** with stimela 2.2.0rc1: it calls `asyncio.get_event_loop()`, which Python 3.14 refuses when no event loop exists. Listing, documentation and validation work. stimela has fixed it (caracal-pipeline/stimela #620) but not released the fix. Use Python 3.12 or 3.13 in a workspace that runs recipes.

### Commits

- chore(github): add bug report and feature request issue forms (#19)
- fix(stimela): discover libraries installed editable and document recipes against their own includes (#21)
- fix(runtime): stop allowing every pre-release in the stimela install command and report unexpected pre-releases (#29)
- fix(stimela): remove the centring padding from the profiling table in run answers (#30)

## v0.2.0 (2026-12-15)

The rebuild: boepie is an MCP server for radio interferometry data
reduction, run inside the workspace's own Python environment. Knowledge -
documentation, papers, notes - moved to [kennis](https://github.com/kwazzi-jack/kennis),
to which boepie hands a pack.

### What's new

- **Served from the workspace.** `uv add boepie` in the workspace, then `uv run boepie setup` registers that environment's boepie with Claude Code for the project (`.mcp.json`). Its tools see the stimela libraries installed beside it.
- **A kennis pack.** *Radio interferometry data reduction* (`radio-data-reduction`): guides to recipe structure, cabs and pipeline strategy, the documentation of stimela, QuartiCal and WSClean, and the papers behind the cabs. `boepie setup` installs it when kennis is installed. The guides are machine-wide notes, searched alone with `owners=["pack:radio-data-reduction"]`.
- **Starts whatever is missing.** The server lists every tool even when stimela, scabha or python-casacore is not installed. A tool whose package is missing answers "Unavailable here", naming the package, the other tools it disables and the command that installs it.
- **`get_runtime_status` and `boepie doctor`.** One report: boepie's version, the interpreter and environment, each scientific package with its version and install source (a git fork is named with its commit), which tool groups are available, known problems, and what kennis holds. `boepie doctor` exits 1 when a tool group is unavailable.
- **Known upstream problems are advised, never refused.** The released scabha 2.2.0rc4 and cult-cargo 0.3.0rc0 cannot load cult-cargo's cabs together. Installed from a package index, either is reported, with the fix, in the status report and after each stimela tool's answer. The install command names the two fixed forks.
- **MeasurementSet numbers are exact or say how they were read.** The flagged fraction counts every row, FLAG_ROW included. The baseline range is the physical length of the antenna pairs that hold data. Whether a data column holds anything is judged from up to 64 rows spread over the table, and the answer says how many were read.

### Changed behaviour

- **boepie no longer holds knowledge.** The corpora, search, literature and document conversion are gone, with the commands that served them; kennis has them.
- **boepie declares no scientific package.** Install stimela, its libraries and python-casacore into the workspace; `boepie doctor` says what is missing.
- **Commands are `serve`, `setup`, `register` and `doctor`.** `boepie config` is gone: `BOEPIE_PIPELINE_SOURCES`, `BOEPIE_PIPELINE_DISCOVER` and `BOEPIE_STIMELA_CONFIG_CACHE_DIR` are environment variables.
- **Python 3.12 to 3.14**, on Linux.

### Fixed

- A MeasurementSet with no rows is reported as empty, with its subtables' row counts, rather than as `'numpy.float64' object is not iterable`.
- `data_column_info` describes each column in words, with no Python reprs.
- The server reports boepie's version, not fastmcp's.
- `boepie --version` and the server read the version from the installed package, so they cannot lag a release.

### Dependencies

- fastmcp 4.2.9, pydantic 2.14, click 8.5. Every package named by GitHub's security alerts at the time moved past its fixed version (authlib, dnspython, filelock, opentelemetry-api, pyjwt, among others).
- rich stays at 13: stimela 2.2.0rc1 requires `rich<14`.

### Commits

- feat: rebuild boepie as a reduction server run from the workspace environment (#1)
- feat(status): add get_runtime_status and boepie doctor (#2)
- feat(instructions): name kennis's owners filter and the unavailable-tool refusals (#3)
- feat(compatibility): advise on known upstream problems by version and install source (#4)
- fix(ms): report an empty measurementset and describe data columns in words from a spread sample (#15)
- build(deps): upgrade the lock within the declared constraints (#16)
- docs: write the readme and report boepie's own version and description (#17)
