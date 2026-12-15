# boepie/cli.py
"""Command-line interface for boepie."""

from __future__ import annotations

import textwrap
from pathlib import Path

# rich_click is a drop-in for click that renders --help through rich, so every
# `click.option`/`click.argument` below is the real click decorator and only
# the help formatting changes. Imported under the name `click` because that is
# what it is: swapping the alias back is the whole uninstall.
import rich_click as click

from boepie import __version__
from boepie import _display as display
from boepie._display import CliError, PlainMessage, console
from boepie.kennis_pack import (
    PACK_ID,
    KennisNotInstalled,
    KennisStepDone,
    KennisStepFailed,
    hand_pack_to_kennis,
)
from boepie.mcp_config import (
    DEFAULT_TARGETS,
    TARGET_NAMES,
    McpConfigError,
    TargetResult,
    apply_target,
    inspect_target,
    manual_definition,
    server_command,
    target_named,
)


class _PlainErrorFormatter(click.RichHelpFormatter):
    """rich-click's help formatter, with boepie's own aborts left plain.

    rich-click renders every ClickException as a bordered panel and word-wraps
    the message inside it, bypassing `ClickException.show` entirely. boepie's
    abort messages routinely end by naming the command that fixes the problem,
    and a wrap splits that across a border into something that cannot be
    copied - the exact regression `CliError.show` exists to prevent. Usage
    errors rich-click raises itself (unknown option, missing argument) keep
    the panel, where it is genuinely clearer.
    """

    def write_error(self, error: click.ClickException) -> None:
        # Every abort boepie words itself, not `CliError` alone: `Cancelled`
        # was written later and got the panel back until it shared a base.
        if isinstance(error, PlainMessage):
            error.show()
            return
        super().write_error(error)


# Set on the context class rather than on the group: rich-click builds the
# error formatter from whichever context is current, which for any failure
# below the top level is the subcommand's own.
click.RichContext.formatter_class = _PlainErrorFormatter


# rich-click's own defaults already name only the eight standard ANSI colours,
# which is boepie's rule for the same reason (see `_display.THEME`): they
# resolve against the user's own palette and stay legible on a light
# background. Three deviations:
# - `max_width`, because help text set to the full width of a wide terminal
#   is a paragraph a screen and a half long and unreadable as prose.
# - `style_option`/`style_argument` plain cyan rather than bold cyan, which
#   `_display` reserves for a *suggested command* - the one thing in boepie's
#   output a reader is meant to copy and run.
# - `style_metavar` dim rather than bold yellow: yellow is the warning colour
#   everywhere else, and a help screen full of it reads as a page of alarms.
_HELP_CONFIG = click.RichHelpConfiguration(
    max_width=100,
    style_option="cyan",
    style_argument="cyan",
    style_metavar="dim",
)


# The token that selects everything a given command can address.
_ALL = "all"


class CollectionList(click.ParamType[tuple[str, ...]]):
    """A comma-separated list of names from a closed set, or `all`.

    Comma rather than a repeatable flag because the names are a
    closed set of short identifiers that can never themselves contain a
    comma - the case where an in-band separator costs nothing and saves the
    caller three flags. Resolves to the declared order regardless of how the
    list was typed, so output ordering never depends on the spelling.
    """

    name = "names"

    def __init__(self, choices: tuple[str, ...]) -> None:
        self.choices = choices

    def get_metavar(self, *_args: object, **_kwargs: object) -> str:
        return f"[{'|'.join((*self.choices, _ALL))}]"

    def convert(
        self, value: object, param: click.Parameter | None, ctx: click.Context | None
    ) -> tuple[str, ...]:
        if isinstance(value, tuple):
            return value
        selected: list[str] = []
        for part in str(value).split(","):
            name = part.strip()
            if not name:
                continue
            if name == _ALL:
                selected.extend(self.choices)
            elif name in self.choices:
                selected.append(name)
            else:
                self.fail(
                    f"'{name}' is not one of {', '.join(self.choices)}, or '{_ALL}'.",
                    param,
                    ctx,
                )
        if not selected:
            self.fail("name at least one.", param, ctx)
        chosen = set(selected)
        return tuple(name for name in self.choices if name in chosen)


# Every `status` command reports the same rows for each of several things, so
# they are laid out as a label column with the values lined up beside it: a
# reader scans down one column of numbers instead of hunting for them inside
# differently worded sentences. The label carries the severity colour, which
# makes that same scan answer "is anything wrong" without reading a word.
_STATUS_LABEL_WIDTH = 11


def _status_label(label: str) -> str:
    """A status row's label, padded so every row's value starts in one column.

    `_line` puts a single space after a `lead`, so padding to one less than
    the column width lands the value exactly on it.
    """
    return f"{label}:".ljust(_STATUS_LABEL_WIDTH - 1)


# Where a status row's value starts, for the continuation lines of a wrapped
# value and for any extra line that belongs to the row above it.
_STATUS_VALUE_INDENT = " " * (2 + _STATUS_LABEL_WIDTH)


def _wrap_into_value_column(names: list[str]) -> list[str]:
    """`names` as a comma-separated list, wrapped to the value column's width.

    Wrapped here rather than left to rich because these lists run long - 17
    citekeys is three terminal lines - and rich restarts each continuation at
    column zero, where it collides with the next heading and the block stops
    reading as one value.
    """
    width = max(console.width - (2 + _STATUS_LABEL_WIDTH), 24)
    return textwrap.wrap(", ".join(names), width=width)


@click.group()
@click.rich_config(help_config=_HELP_CONFIG)
@click.version_option(version=__version__, prog_name="boepie")
@click.option(
    "-q",
    "--quiet",
    is_flag=True,
    help="Print errors only. Suppresses the report, never a problem.",
)
@click.option(
    "--no-progress",
    is_flag=True,
    help="Never draw a progress bar, even on a terminal.",
)
def cli(quiet: bool, no_progress: bool) -> None:
    """boepie - an MCP server for radio interferometry data reduction."""
    # Both options sit on the group rather than on each command because they
    # describe how boepie talks, not what it does: someone who wants quiet
    # wants it everywhere, and having to remember which subcommands accept it
    # would make it useless. Applied to `_display` once, read by every
    # primitive from then on.
    display.set_verbosity(quiet=quiet, progress=not no_progress)


@cli.command()
def serve() -> None:
    """Start the boepie MCP server (stdio transport)."""
    from boepie.server import create_server

    # No banner: stdout is the wire, and stderr is where a client collects
    # diagnostics, so a logo there is noise in every session's log.
    create_server().run("stdio", show_banner=False)


@cli.command()
def doctor() -> None:
    """Report the environment boepie runs in and which of its tools can answer.

    The same report the MCP tool get_runtime_status gives. Exits 1 when a
    tool group is unavailable, so a script can check an environment.
    """
    from boepie.availability import TOOL_GROUPS
    from boepie.compatibility import matching_problems, unexpected_prereleases
    from boepie.kennis_pack import read_kennis_holding
    from boepie.server import assess_group
    from boepie.status import every_group_ready, status_report

    assessed = tuple((group, assess_group(group)) for group in TOOL_GROUPS)
    report = status_report(
        assessed,
        read_kennis_holding(),
        matching_problems(),
        prereleases=unexpected_prereleases(),
    )
    click.echo(report, nl=False)
    if not every_group_ready(assessed):
        raise SystemExit(1)


def _plural(count: int, noun: str, plural: str = "") -> str:
    """`1 document`, `2 documents` - the count and its noun, agreeing.

    `document(s)` is the shape that avoids the decision, and it reads as
    machine output in a report whose whole point is that a person can scan
    it. Nine sites spelled it that way; this is the one place that now does
    not have to.
    """
    return f"{count} {noun if count == 1 else (plural or noun + 's')}"


def _relative_to(location: Path, directory: Path) -> str:
    """`location` written relative to `directory` when it sits inside it.

    An absolute path is usually the longest thing on a line and is one token,
    so rich breaks it mid-word across two or three rows - unreadable, and
    impossible to copy back out. Inside a workspace the leading directory is
    also the least informative part: the reader is standing in it. Falls back
    to the absolute path when the location is genuinely elsewhere, where the
    prefix is the whole point.
    """
    try:
        return str(location.relative_to(directory))
    except ValueError:
        return str(location)


def _report_mcp_targets(results: list[TargetResult], directory: Path, command: list[str]) -> None:
    """One line for the whole registration, then the files it wrote.

    Collapsed rather than one line per agent because the interesting facts
    are which agents can now launch boepie and which files carry that - and
    two agents routinely share one file, which a per-agent listing has to
    explain away ("same file as claude") instead of just showing two names
    against one path. A failure still gets its own diagnostic: it is the one
    case where the agent's name is the point.
    """
    registered = [result.name for result in results if result.status == "written"]
    current = [result.name for result in results if result.status == "current"]
    working = sorted(registered + current)
    if working:
        aside = "" if registered else " - already current"
        display.operation("Registered", f"boepie with {', '.join(working)}{aside}")
        written = sorted(
            {
                _relative_to(result.path, directory)
                for result in results
                if result.status == "written" and result.path is not None
            }
        )
        display.details("+", written)

    # An agent that was *asked for* and is not installed is still reported.
    # This is not the "here is every agent boepie knows and did not touch"
    # block that used to close every run - that was help text. This is the
    # answer to a question the user asked by naming the agent, and without it
    # the report would claim boepie set up something it did not.
    for result in results:
        if result.status == "skipped":
            display.operation("Skipped", f"{result.name} - {result.detail}", style="muted")

    failed = [result for result in results if result.status == "failed"]
    for result in failed:
        display.note(f"could not register {result.name}: {result.detail}")
    if failed:
        # The paste-in definition used to close *every* run, alongside a list
        # of every agent boepie knows and did not touch - help text in the
        # middle of a report. Here it is the answer to a question the reader
        # now actually has, so it appears only when boepie could not do the
        # job itself.
        display.hint("register it by hand with:")
        console.print(manual_definition(command))


_DIRECTORY_OPTION = click.option(
    "--directory",
    type=click.Path(exists=True, file_okay=False, path_type=str),
    default=".",
    show_default=True,
    help="The workspace to act on.",
)


_AGENTS_OPTION = click.option(
    "--agents",
    default=",".join(DEFAULT_TARGETS),
    show_default=True,
    type=CollectionList(TARGET_NAMES),
    help="Comma-separated agents, or 'all'. The default is every agent whose "
    "config stays inside the workspace; codex and gemini change user-level "
    "config through their own CLIs.",
)


_FORCE_OPTION = click.option(
    "--force",
    is_flag=True,
    help="Replace an existing boepie entry in an agent's config.",
)


@cli.command()
@_DIRECTORY_OPTION
@_AGENTS_OPTION
@_FORCE_OPTION
@click.option(
    "--check-only",
    "check_only",
    is_flag=True,
    help="Report what each agent's config holds and change nothing. "
    "Exits non-zero if any selected agent is unregistered or stale.",
)
def register(directory: str, agents: tuple[str, ...], force: bool, check_only: bool) -> None:
    """Point an agent at this boepie, or check that one already is.

    The command written into each config is an absolute path to **this**
    installation's console script, and that is the whole point of the step:
    boepie's pipeline tools drive stimela's configuration chain in-process,
    so the server has to run in the venv stimela is installed in. A boepie
    installed as an isolated tool starts cleanly and then sees zero cabs,
    which is exactly the failure `--check` is for - the agent lists no
    boepie tools and explains nothing.
    """
    target_dir = Path(directory).resolve()
    command = server_command()

    # The venv, first, because "is this the boepie that lives beside stimela"
    # is the single thing most likely to be wrong and every line below is
    # worthless if it is - and because this is the command that *commits* to
    # that venv by writing its path into every agent config. `init` and
    # `sync` print no such line: neither changes a registration, so naming
    # the environment there would be ceremony. uv draws the same
    # distinction, printing `Using CPython 3.14.3` when it creates a venv and
    # nothing when it reuses one.
    display.using(f"boepie {__version__} ({command[0]})")

    if check_only:
        _report_registrations(target_dir, agents, command)
        return
    _register_agents(target_dir, agents, command, force=force)


# How each inspected state reads, and whether it means something is wrong.
# `opaque` is not a fault: codex and gemini can be asked whether they know
# the server but not what they would launch, and calling that `current`
# would be the same unfounded claim `--check` exists to catch.
_REGISTRATION_WORDING: dict[str, tuple[str, str]] = {
    "current": ("registered, and points at this boepie", "success"),
    "opaque": ("registered - its CLI does not say with which boepie", "muted"),
    "absent": ("not installed", "muted"),
    "missing": ("not registered", "warning"),
    "stale": ("registered, but points somewhere else", "warning"),
}


_REGISTRATION_FAULTS = frozenset({"missing", "stale"})


def _report_registrations(target_dir: Path, agents: tuple[str, ...], command: list[str]) -> None:
    """Describe each agent's registration - state, not a sequence of steps.

    So it is the aligned `label:` column the status commands use, not the
    operation lines: nothing was done here, and writing `Checked` against every
    row would claim an action where there was only a look.
    """
    faults: list[str] = []
    stale = False
    for position, name in enumerate(agents):
        inspection = inspect_target(name, target_dir, command)
        wording, style = _REGISTRATION_WORDING[inspection.state]
        if position:
            console.print()
        console.print(
            display.collection_root(name, inspection.path or "(no file)"),
            soft_wrap=True,
        )
        writer = {
            "success": display.success,
            "warning": display.warning,
            "muted": display.muted,
        }[style]
        sentence = wording + (f" - {inspection.detail}" if inspection.detail else "")
        # Wrapped into the value column rather than left to rich, which
        # restarts every continuation at column zero where it collides with
        # the next heading and the block stops reading as one value.
        head, *rest = _wrap_into_value_column([sentence])
        writer(head, lead=_status_label("state"), indent="  ")
        for line in rest:
            display.info(line, indent=_STATUS_VALUE_INDENT)
        if inspection.registered_command:
            # The command it would actually launch, so a stale entry names
            # the venv it points at instead of only saying that it is wrong.
            display.muted(
                " ".join(inspection.registered_command),
                lead=_status_label("launches"),
                indent="  ",
            )
        if inspection.state in _REGISTRATION_FAULTS:
            faults.append(name)
            stale = stale or inspection.state == "stale"

    if faults:
        # `--force` when anything is *stale*: `register` on its own leaves an
        # entry that is already there, so naming the bare command would send
        # the reader to something that reports `skipped` and changes nothing.
        fix = "boepie register --force" if stale else "boepie register"
        # Non-zero so `--check` is usable as a precondition in a script, the
        # way `black --check` or `terraform plan -detailed-exitcode` are.
        raise CliError(
            f"{_plural(len(faults), 'agent')} not pointed at this boepie: "
            f"{', '.join(faults)}. Run {display.command(fix)}."
        )


def _register_agents(
    target_dir: Path,
    agents: tuple[str, ...],
    command: list[str],
    *,
    force: bool,
) -> list[TargetResult]:
    """Write the MCP launch config for each agent asked for.

    Scaffolding rather than convergence - fast, offline, per-workspace - so
    it belongs to `init` and never runs in `sync`, which changes no
    registration.
    """
    # Two agents can read one file - Claude Code and Copilot CLI both take
    # `.mcp.json` - so the second is reported as already covered rather than
    # written a second time.
    written_by: dict[Path, str] = {}
    results: list[TargetResult] = []
    for name in agents:
        try:
            result = apply_target(name, target_dir, command, force=force)
        except McpConfigError as error:
            result = TargetResult(name, "failed", None, str(error))
        # Keyed on the target's own file rather than on what the result
        # carries: a registration made through an agent's CLI reports the
        # command it ran, not the path that command wrote, and the next
        # agent reading that same file still needs to be told why it had
        # nothing to do.
        shared = target_named(name).relative_path
        path = target_dir / shared if shared else None
        if path is not None and path in written_by and result.status != "failed":
            result = TargetResult(name, "current", path, "")
        elif path is not None and result.status in ("written", "current"):
            written_by[path] = name
        # An agent's own CLI reports the command it ran, not the file it
        # wrote, so the result carries no path and the detail lines would
        # silently omit the very file that was created. The target declares
        # where it writes, so fill it in here.
        if result.path is None and path is not None and result.status == "written":
            result = TargetResult(result.name, result.status, path, result.detail)
        results.append(result)
    _report_mcp_targets(results, target_dir, command)
    return results


@cli.command()
@_DIRECTORY_OPTION
@_FORCE_OPTION
def setup(directory: str, force: bool) -> None:
    """Make this workspace ready for Claude Code: register this boepie, and
    hand boepie's pack to kennis when kennis is installed.

    Run it with the workspace's own boepie (`uv run boepie setup`): the
    registration names this environment, the one whose stimela libraries the
    server will see. Claude Code only, at project scope (`.mcp.json`);
    `boepie register --agents` reaches the other clients. The kennis step is
    skipped, not failed, without kennis: boepie works without it.
    """
    target_dir = Path(directory).resolve()
    command = server_command()
    display.using(f"boepie {__version__} ({command[0]})")

    results = _register_agents(target_dir, ("claude",), command, force=force)
    failures = [f"registering {result.name}" for result in results if result.status == "failed"]
    # `register` reports an agent that is not installed and moves on; here
    # Claude Code is the only client, so without it nothing was set up.
    if any(result.status == "skipped" for result in results):
        failures.append("Claude Code is not installed (no `claude` on PATH)")

    handover = hand_pack_to_kennis(target_dir)
    match handover:
        case KennisNotInstalled():
            display.operation(
                "Skipped", "kennis - not installed, so no pack to hand over", style="muted"
            )
        case KennisStepDone(argv=argv, summary=summary):
            display.operation("Ran", f"{' '.join(argv)}" + (f" - {summary}" if summary else ""))
            if not failures:
                # It uses the network, so it is the user's to run, when they
                # choose.
                display.next_step(
                    "kennis corpus sync",
                    note=f"to fetch the papers, documentation and guides {PACK_ID} declares",
                )
        case KennisStepFailed(argv=argv, reason=reason, hints=hints):
            display.note(f"{' '.join(argv)} failed: {reason}")
            for hint in hints:
                display.hint(f"kennis: {hint}")
            failures.append(" ".join(argv))
    if failures:
        raise CliError(f"setup did not finish: {'; '.join(failures)}.")
