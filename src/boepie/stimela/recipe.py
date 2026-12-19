"""MCP tools for discovering, inspecting, validating and running stimela recipes.

Discovery and inspection (`list_recipes`, `recipe_docs`) read the same
resolved config the cab tools do - the libraries named by
`pipeline.sources`, optionally with one `source` file layered on top for
the recipe the user is actually working on. That split is deliberate:
libraries are stable for a session and cost ten seconds to load, so they
are cached; a recipe file changes between calls and is merged into a copy
that is thrown away afterwards.

A finalized `Recipe` exposes the same `inputs`/`outputs` shape as a `Cab`,
including every step parameter the recipe leaves unset promoted to
`{step}.{param}` - which is why both project through `runner.CabSchema`.

Validation and execution (`validate_recipe`, `run_recipe`) instead shell
out to the ``stimela`` binary, so a recipe runs exactly as it would from
the user's own terminal. Both pass
``-B`` / ``--boring`` to stimela so captured output is free of ANSI/Rich
markup, and ``runner.stimela_run`` sets a wide ``COLUMNS`` in the child
environment so stimela's rich-based formatter does not wrap long lines
(file paths above all) mid-token - it wraps to the console width
regardless of TTY or boring mode. ``_clean_lines`` still strips the
trailing whitespace padding rich adds to fill each line out to that width.

Both tools return log file paths instead of forwarding full log content
through MCP. Call sites should use the Read tool on the reported paths
whenever they need more detail than the inline tail provides.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from boepie._table import write_csv
from boepie.stimela.configuration import (
    LoadedConfig,
    StimelaConfigError,
    describe_sources,
    loaded_config,
    skipped_sources_note,
)
from boepie.stimela.runner import (
    DEFAULT_DETAIL,
    DetailLevel,
    find_recipe_logs,
    load_recipe_schema,
    stimela_run,
)

_SUCCESS_TAIL_LINES = 20
_ERROR_TAIL_LINES = 40

# What `stimela run --dry-run` was empirically verified to catch (unknown cab
# names, unknown parameter names, missing required parameters - all raised as
# a pre-validation error before any step runs) versus what it does not (a
# dry run exits immediately after pre-validation, before ever touching input
# files or resolving `{substitution}` expressions). A caller reading a bare
# "valid" would otherwise be tempted to execute on the strength of a check
# that never happened.
_SCHEMA_OK_CHECKED = "checked: cab names, parameter names, required parameters"
_SCHEMA_OK_NOT_CHECKED = (
    "not checked: input file existence, {substitution} resolvability, container availability"
)


# More leading spaces than any line stimela writes on its own: its log lines
# start with a timestamp in column 0 and a nested step indents by a few
# spaces. A line indented further is rich centring a table in the
# 2000-column console the child runs in (GitHub #28).
_CENTRING_PADDING = 100


def _indentation(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _clean_lines(text: str) -> list[str]:
    """Split ``text`` into lines without the padding of a 2000-column console.

    stimela's formatter pads every line to the console width, even in boring
    mode, and rich centres its tables in it: about a thousand spaces before
    and after each table line, all of it spent from the agent's context.
    Trailing padding is stripped from every line. Each run of consecutive
    lines indented by more than ``_CENTRING_PADDING`` loses the run's
    smallest indentation, so side-by-side tables and a caption centred over
    them keep their alignment with one another.
    """
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned: list[str] = []
    index = 0
    while index < len(lines):
        if _indentation(lines[index]) <= _CENTRING_PADDING:
            cleaned.append(lines[index])
            index += 1
            continue
        end = index
        while end < len(lines) and _indentation(lines[end]) > _CENTRING_PADDING:
            end += 1
        margin = min(_indentation(line) for line in lines[index:end])
        cleaned.extend(line[margin:] for line in lines[index:end])
        index = end
    return cleaned


def _tail(text: str, max_lines: int) -> str:
    """Return the last ``max_lines`` lines of ``text`` with an omission marker."""
    lines = _clean_lines(text)
    if len(lines) <= max_lines:
        return "\n".join(lines)
    omitted = len(lines) - max_lines
    kept = "\n".join(lines[-max_lines:])
    return f"... [{omitted} earlier lines omitted, read the log files for full context]\n{kept}"


def _format_log_paths(log_paths: list[Path]) -> str:
    """Format a list of log file paths for inclusion in an MCP response.

    Kept absolute (not relative to cwd): these are meant to be fed straight
    to the Read tool, and the server's cwd is not guaranteed to match the
    caller's working directory, so a relative path here could resolve to the
    wrong file or nothing at all.
    """
    if not log_paths:
        return "log files: none found in recipe directory"
    lines = ["log files (use the Read tool for full content):"]
    for path in log_paths:
        lines.append(f"  {path}")
    return "\n".join(lines)


_SOURCE_HELP = (
    "A recipe file path, or `module::path` in an installed library. Omit it for "
    "recipes the installed libraries define: they are found automatically."
)

_RECIPE_DETAIL_HELP = (
    "Parameter ceiling, stimela's own categories: required, optional (default), "
    "implicit, obscure, hidden. A recipe promotes its steps' unmet requirements, "
    "so the higher levels get large quickly."
)

type Source = Annotated[str, Field(description=_SOURCE_HELP)]


def list_recipes(
    source: Source = "",
    pattern: Annotated[str, Field(description="fnmatch pattern, e.g. '*selfcal*'.")] = "",
) -> str:
    """List the stimela recipes the installed libraries define, plus any in ``source``.

    Answers a count line, then CSV ``recipe,description,origin``, where
    ``origin`` is the library or file the recipe was written in. Pass a
    name to ``recipe_docs``.
    """
    try:
        config = loaded_config(source or None)
    except StimelaConfigError as error:
        return f"Error: {error}"

    # A library boepie found and could not load is named before the count,
    # since that count is otherwise a claim about the whole environment.
    skipped = skipped_sources_note(config.skipped_sources)
    names = config.recipe_names_all()
    total = len(names)
    if not total:
        return skipped + (
            f"No recipes available. The stimela libraries boepie found "
            f"({describe_sources()}) provide cabs but no recipes; pass "
            f"source=<path to a recipe .yml> to read one from disk."
        )

    if pattern:
        names = fnmatch.filter(names, pattern)
        if not names:
            return skipped + f"No recipes match the pattern '{pattern}'."

    origins = config.recipe_origins()
    rows = [
        {
            "recipe": name,
            "description": str(config.config.lib.recipes[name].get("info") or ""),
            "origin": _origin_label(origins.get(name)),
        }
        for name in names
    ]
    header = f"# showing {len(rows)} of {total} recipes\n"
    return skipped + header + write_csv(rows, ["recipe", "description", "origin"])


def recipe_docs(
    recipe: Annotated[str, Field(description="Recipe name as list_recipes gives it.")],
    source: Source = "",
    detail: Annotated[DetailLevel, Field(description=_RECIPE_DETAIL_HELP)] = DEFAULT_DETAIL,
    raw: Annotated[
        bool, Field(description="Answer the YAML file the recipe is written in instead.")
    ] = False,
) -> str:
    """Document a recipe: its inputs, outputs and steps in order, or its YAML.

    The summary gives the recipe's parameters, including each step's unmet
    requirement promoted to ``{step}.{param}``, then every step with the
    cab or sub-recipe it runs. ``raw`` shows the wiring between steps
    (substitutions, ``_use``) that the summary does not.
    """
    try:
        config = loaded_config(source or None)
    except StimelaConfigError as error:
        return f"Error: {error}"

    if recipe not in config.config.lib.recipes:
        known = ", ".join(config.recipe_names_all()) or "none"
        return (
            f"Error: unknown recipe '{recipe}'. Available: {known}. "
            f"Call list_recipes, or pass source=<path> if it lives in a file."
        )

    if raw:
        return _raw_recipe(config, recipe)

    try:
        schema = load_recipe_schema(recipe, detail=detail, config=config)
    except (ValueError, StimelaConfigError) as error:
        return f"Error: {error}"

    return "\n".join([schema.to_compact(), "", _format_steps(config, recipe)])


def _origin_label(path: Path | None) -> str:
    """Name the library or file a recipe came from, for a listing column.

    An installed library is reported by its package spec (`breifast.recipes`)
    rather than an absolute path into site-packages, since that is both
    shorter and the name a user would recognise. The package is found by
    walking up while directories still hold an `__init__.py`, which works
    wherever the library was installed from - matching on the literal string
    "site-packages" would miss an editable install or a PYTHONPATH entry.
    A file outside any package keeps its path.
    """
    if path is None:
        return "unknown"
    package_parts: list[str] = []
    directory = path.parent
    while (directory / "__init__.py").is_file():
        package_parts.append(directory.name)
        directory = directory.parent
    if not package_parts:
        return str(path)
    return ".".join(reversed(package_parts))


def _raw_recipe(config: LoadedConfig, recipe_name: str) -> str:
    """The YAML file a recipe was written in, with its path as a header.

    stimela keeps no provenance for recipes, so the file is found by looking
    for the name as a top-level key in the loaded sources. When that fails -
    a recipe reached through `_include`, say - say so rather than
    substituting a re-serialised config: `OmegaConf.to_yaml` of a finalized
    recipe emits every unset schema field as an explicit null, which is
    both much larger than the original and not what the user wrote.
    """
    path = config.recipe_source_file(recipe_name)
    if path is None:
        return (
            f"Error: could not locate the YAML file defining '{recipe_name}'. "
            f"It was probably reached through an `_include` rather than "
            f"declared directly in a source file. Call recipe_docs "
            f"without raw=True for the structured summary."
        )
    try:
        body = path.read_text(encoding="utf-8")
    except OSError as error:
        return f"Error: cannot read {path}: {error}"
    return f"# {path}\n{body}"


def _format_steps(config: LoadedConfig, recipe_name: str) -> str:
    """The recipe's steps in declaration order, each with what it runs.

    Read off the config node rather than the finalized `Recipe`, because
    step order is the one thing a recipe author controls that the schema
    projection loses.
    """
    steps = config.config.lib.recipes[recipe_name].get("steps") or {}
    if not steps:
        return "Steps: none"
    lines = ["Steps:"]
    for position, (name, step) in enumerate(steps.items(), start=1):
        runs = step.get("cab") or step.get("recipe") or "?"
        kind = "cab" if step.get("cab") else "recipe"
        info = f" - {step.get('info')}" if step.get("info") else ""
        skipped = " [skip]" if step.get("skip") else ""
        lines.append(f"  {position}. {name} ({kind}: {runs}){skipped}{info}")
    return "\n".join(lines)


type ParamValue = str | int | float | bool
type Params = Annotated[
    dict[str, ParamValue] | None,
    Field(description="Recipe inputs as name: value, e.g. {'ms': 'obs.ms', 'niter': 1000}."),
]

_RECIPE_HELP = "Recipe name; optional when `source` is a file defining one recipe."


@dataclass(frozen=True)
class _Target:
    """What `stimela run` is given, and where it runs and writes its logs."""

    recipe_yml: str
    shown: str
    cwd: Path


def _target(recipe: str, source: str) -> _Target | str:
    """Resolve a recipe and source to what `stimela run` is given, or a one-line error.

    A file runs in its own directory, as it would from the user's terminal.
    A `module::path` source is stimela's own notation (its
    `resolve_recipe_files` reads it), so it is passed through, and a recipe
    named with no source is found in the installed libraries. Neither of
    those two runs in the library's directory: that is inside the
    environment, and stimela writes its logs and outputs where it runs.
    """
    if source and "::" in source:
        return _Target(recipe_yml=source, shown=source, cwd=Path.cwd())
    if source:
        path = Path(source)
        if not path.is_file():
            return f"Error: recipe file not found: {source}. Check the path and try again."
        resolved = path.resolve()
        return _Target(recipe_yml=str(resolved), shown=source, cwd=resolved.parent)
    if not recipe:
        return "Error: name a recipe, a source, or both. list_recipes names the recipes installed."
    config = loaded_config()
    if recipe not in config.recipe_names_all():
        return f"Error: unknown recipe '{recipe}'. list_recipes names the recipes installed."
    file = config.recipe_source_file(recipe)
    if file is None:
        return (
            f"Error: recipe '{recipe}' has no file of its own (it is probably reached "
            f"through an `_include`). Pass source=<the file that includes it>."
        )
    return _Target(recipe_yml=str(file), shown=str(file), cwd=Path.cwd())


def _as_text(params: dict[str, ParamValue] | None) -> dict[str, str]:
    """Params as stimela's command line takes them: `key=value`, booleans in YAML's words."""
    return {
        key: (str(value).lower() if isinstance(value, bool) else str(value))
        for key, value in (params or {}).items()
    }


def _heading(recipe: str, target: _Target) -> list[str]:
    return [*([f"recipe: {recipe}"] if recipe else []), f"source: {target.shown}"]


def validate_recipe(
    recipe: Annotated[str, Field(description=_RECIPE_HELP)] = "",
    source: Source = "",
    params: Params = None,
) -> str:
    """Validate a recipe with ``stimela run --dry-run``, with the inputs you would run it with.

    Checks cab names, parameter names and required parameters. Does not
    check that input files exist, that ``{substitution}`` expressions
    resolve, or that containers are available: the answer says so. Read
    the log paths it gives for per-step detail.
    """
    target = _target(recipe, source)
    if isinstance(target, str):
        return target
    result = stimela_run(
        recipe_yml=target.recipe_yml,
        recipe_name=recipe,
        params=_as_text(params),
        dry_run=True,
        cwd=str(target.cwd),
    )
    log_paths = find_recipe_logs(target.cwd)
    if result.ok:
        return "\n".join(
            [
                "SCHEMA-OK",
                *_heading(recipe, target),
                _SCHEMA_OK_CHECKED,
                _SCHEMA_OK_NOT_CHECKED,
                "",
                _format_log_paths(log_paths),
                "",
                f"Output tail:\n{_tail(result.stdout, _SUCCESS_TAIL_LINES)}",
            ]
        )
    error_body = result.stderr or result.stdout
    return "\n".join(
        [
            f"FAILED (exit code {result.returncode})",
            *_heading(recipe, target),
            "",
            f"Error tail:\n{_tail(error_body, _ERROR_TAIL_LINES)}",
            "",
            _format_log_paths(log_paths),
        ]
    )


def run_recipe(
    recipe: Annotated[str, Field(description=_RECIPE_HELP)] = "",
    source: Source = "",
    params: Params = None,
    backend: Literal["native", "singularity", "kube"] = "native",
) -> str:
    """Run a recipe with ``stimela run``, only after ``validate_recipe`` passes.

    No timeout: a pipeline can run for hours. Read the log paths it gives
    for per-step detail.
    """
    target = _target(recipe, source)
    if isinstance(target, str):
        return target
    result = stimela_run(
        recipe_yml=target.recipe_yml,
        recipe_name=recipe,
        params=_as_text(params),
        backend=backend,
        cwd=str(target.cwd),
        timeout=None,
    )
    log_paths = find_recipe_logs(target.cwd)
    if result.ok:
        return "\n".join(
            [
                "OK",
                *_heading(recipe, target),
                f"backend: {backend}",
                "",
                _format_log_paths(log_paths),
                "",
                f"Output tail:\n{_tail(result.stdout, _SUCCESS_TAIL_LINES)}",
            ]
        )
    error_body = result.stderr or result.stdout
    return "\n".join(
        [
            f"FAILED (exit code {result.returncode})",
            *_heading(recipe, target),
            f"backend: {backend}",
            "",
            f"Error tail:\n{_tail(error_body, _ERROR_TAIL_LINES)}",
            "",
            _format_log_paths(log_paths),
        ]
    )
