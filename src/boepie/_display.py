# boepie/_display.py
"""Terminal presentation for the CLI: one console, one theme, one place that
knows how boepie's output is shaped.

**The report grammar.** Every line a command prints about work it did is an
*operation*: a past-tense verb at the margin, then the thing it acted on,
then how long it took. What belongs to an operation - the files it touched,
the command to run next - is indented one step under it
(``_CONTENT_INDENT``). Read down the left edge and you have the order things
happened in::

    Registered boepie with claude in 12ms
      + /home/user/project/.mcp.json
    Installed the kennis pack radio-data-reduction in 1.4s
      hint: run `boepie doctor`

**Indentation, not alignment.** Verbs are not right-aligned into a column,
as uv and cargo do: a detail marker cannot join a verb column without being
inset ten characters, so the eye would track two left edges. With
everything at the margin there is one edge for operations and one for their
contents.

Diagnostics are the exception. ``warning:`` and ``error:`` stay at column
zero: a problem has to break the left edge to be seen, and must not scan as
one more step that went fine. ``hint:`` is indented with the other content,
because advice is subordinate to the line it follows.

**Two shapes, and only two.** A command either reports a *sequence of
operations* (``setup``, ``register``) or describes *state* (``doctor``,
``register --check``), which keeps an aligned ``label:`` column
(``_status_label`` in ``cli``). Forcing state into operation lines would
mean writing ``Checked`` against every row, claiming an action where there
was only a look.

**This module owns layout, not wording.** It decides where a verb sits and
what colour it wears; which verb, and the sentence after it, belong to the
caller.

Colour disappears on its own when stdout is not a terminal (rich checks
``isatty``), so piping or redirecting any command gives the plain text back
with no flag to remember.

Messages are built as ``rich.text.Text`` rather than markup strings, so an
interpolated path or value containing a literal ``[`` is data rather than an
unknown style tag rich would silently swallow.
"""

from __future__ import annotations

from collections.abc import Sequence

import click
from rich.console import Console
from rich.highlighter import RegexHighlighter
from rich.text import Text
from rich.theme import Theme

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
#
# Only the eight standard ANSI colours are named, never 256-colour or hex
# values: they resolve against whatever palette the user's terminal is themed
# with, so the output stays legible on a light background as well as a dark
# one.

THEME = Theme(
    {
        # Severities. A short lead word ("Registered", "Warning:") carries the
        # bold variant; the `.line` variants dress a whole sentence, where
        # bold would shout - see `_line`.
        "success": "bold green",
        "success.line": "green",
        "warning": "bold yellow",
        "warning.line": "yellow",
        "failure": "bold red",
        "failure.line": "red",
        "muted": "dim",
        "muted.line": "dim",
        # Fragments picked out of ordinary message text.
        "boepie.command": "bold cyan",
        "boepie.option": "cyan",
        "boepie.quoted": "bold",
        "boepie.path": "cyan",
        "boepie.key": "dim",
        "boepie.value": "magenta",
        # Not `muted`: a hint is the one line a reader is meant to act on,
        # and dim made it recede into the report it follows.
        "boepie.hint": "cyan",
        # One style per detail marker, as uv colours them: what happened is in
        # the glyph, so the name beside it can stay quiet. `=` is unchanged
        # and gets no colour at all - it is the absence of news.
        "boepie.added": "green",
        "boepie.removed": "red",
        "boepie.changed": "yellow",
        "boepie.marker": "bold",
        # The name in front of a location: an agent, a registration target.
        "boepie.name": "bold cyan",
    }
)

# highlight=False: rich's default ReprHighlighter guesses at numbers, paths and
# repr syntax in any string printed, which is unpredictable over payloads that
# are already structured. Every renderer below states its own highlighter.
console = Console(theme=THEME, highlight=False)

# Errors follow click's convention of going to stderr, so a piped command's
# stdout stays clean.
error_console = Console(theme=THEME, highlight=False, stderr=True)


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------
#
# A RegexHighlighter styles each named group as `<base_style><group name>`, and
# applies its patterns in order with later spans drawn over earlier ones.

# A command to run. The backtick is the marker, and `command()` below is the
# only thing that writes one, so the highlighter never has to work out which
# words in a sentence are an invocation. A hardcoded list of boepie's own
# subcommands once did that and fell behind the CLI; a marker cannot drift,
# and it also covers commands that are not boepie's own (`uv run ...`).
_COMMAND = r"(?P<command>`[^`\n]+`)"
_OPTION = r"(?P<option>(?<![\w-])--[a-z][\w-]*)"
# A value rather than a command: a key, an id, something the user typed or
# boepie read back. Quotes only - backticks mean a command.
_QUOTED = r"(?P<quoted>'[^'\n]*'|\"[^\"\n]*\")"
# The lookbehind stops a relative path's tail ("pack/content") being styled
# from its slash onwards; only a genuine path root starts a match.
_PATH = r"(?P<path>(?<!\w)(?:~|\.{1,2})?/[\w.@+-]+(?:/[\w.@+-]+)*/?)"
# The bracketed alternative keeps a list value (`available=[a, b, c]`) whole;
# without it only the opening item would be styled and the line would read as
# though the highlighting had broken off mid-value.
_KEY_VALUE = r"(?P<key>\b[a-z][\w.]*=)(?P<value>\[[^\]\n]*\]|[^\s,)\]]+)"

# _COMMAND last: a command is one thing and must render as one span, so it
# draws over the option and path fragments inside it.
_MESSAGE_PATTERNS = [_PATH, _KEY_VALUE, _QUOTED, _OPTION, _COMMAND]


class MessageHighlighter(RegexHighlighter):
    """Picks the actionable parts out of an ordinary CLI line.

    Runs over every message the CLI prints, so a suggested command, a path or
    a `key=value` is findable at a glance without each call site marking it up
    by hand.
    """

    base_style = "boepie."
    highlights = _MESSAGE_PATTERNS


_MESSAGE_HIGHLIGHTER = MessageHighlighter()


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


def _line(style: str | None, text: str, lead: str | None, indent: str) -> Text:
    """One message line, styled by the `lead`-carries-the-colour convention.

    With a `lead` ("Registered", "Warning:") only that word takes `style` and
    the rest of the sentence stays plain; without one the whole line takes the
    quieter `.line` variant, since a full sentence in bold colour shouts.
    Either way the text is highlighted, never parsed as markup.
    """
    prefix = indent if lead is None else f"{indent}{lead}{' ' if text else ''}"
    line = Text(f"{prefix}{text}")
    _MESSAGE_HIGHLIGHTER.highlight(line)
    if lead is None:
        if style is not None:
            line.style = f"{style}.line"
    elif style is not None:
        line.stylize(style, len(indent), len(indent) + len(lead))
    return line


def info(text: str = "", *, lead: str | None = None, indent: str = "") -> None:
    """A neutral line: no severity, only the fragments the highlighter finds."""
    console.print(_line(None, text, lead, indent))


def success(text: str = "", *, lead: str | None = None, indent: str = "") -> None:
    """Something happened. `lead` is the past-tense verb that says what."""
    console.print(_line("success", text, lead, indent))


def warning(text: str = "", *, lead: str | None = None, indent: str = "") -> None:
    """Something is off but the command carries on."""
    console.print(_line("warning", text, lead, indent))


def muted(text: str = "", *, lead: str | None = None, indent: str = "") -> None:
    """An aside worth printing but not worth reading first."""
    console.print(_line("muted", text, lead, indent))


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------

# What an operation's contents are indented by: its detail lines, and the
# hint that follows it. Two levels and no alignment - an operation at the
# margin, everything belonging to it one step in.
_CONTENT_INDENT = 2

# Detail lines: one marker character, then the item. `uv` prints ` + rich==15.0.0`.
_DETAIL_INDENT = " " * _CONTENT_INDENT

# How many details an operation prints before summarising the rest; the count
# on the operation line above already said how many there were.
DETAIL_LIMIT = 10


def _format_elapsed(seconds: float) -> str:
    """`31ms`, `4.7s`, `2m25s` - the precision a reader can act on.

    Milliseconds below a second, as uv prints them: `in 0.0s` on work that
    took 40ms reads as a rounding artefact, where `40ms` says plainly that the
    step is free. Past a minute the seconds still matter but tenths do not.
    """
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes}m{remainder:02d}s"


def using(text: str) -> None:
    """The environment banner a command opens with.

    It names the ground the run stands on rather than something boepie did,
    which the dim `Using` lead carries - every other line's first word is a
    past-tense verb in a severity colour.
    """
    if _quiet:
        return
    line = Text(f"Using {text}")
    _MESSAGE_HIGHLIGHTER.highlight(line)
    line.stylize("muted", 0, 5)
    console.print(line, soft_wrap=True)


def operation(
    verb: str, text: str = "", *, elapsed: float | None = None, style: str = "success"
) -> None:
    """One line of the report: what boepie did, to what, and how long it took.

    The verb starts at the margin and carries the colour; the rest stays
    plain, so a scan down the left edge reads as a list of operations in the
    order they happened. `elapsed`, when given, is appended as `in 1.4s` -
    the answer to "has this stopped, or is it just slow", which a reader can
    only learn by being told what a step normally costs.
    """
    if _quiet:
        return
    trailer = f" in {_format_elapsed(elapsed)}" if elapsed is not None else ""
    line = Text(f"{verb} {text}{trailer}".rstrip())
    _MESSAGE_HIGHLIGHTER.highlight(line)
    line.stylize(style, 0, len(verb))
    console.print(line, soft_wrap=True)


# What each detail marker means, and so how it is coloured.
_MARKER_STYLES = {
    "+": "boepie.added",
    "-": "boepie.removed",
    "~": "boepie.changed",
}


def detail(marker: str, text: str) -> None:
    """One item an operation touched: `+` added, `-` removed, `~` changed.

    **The marker carries the colour and the name stays dim.** A detail line
    is a list of things, and what a reader scans for is which kind each one
    is - one character, in the same column every time.

    soft_wrap because these are overwhelmingly paths and identifiers - one
    token each, which rich's word wrap would break in the middle.
    """
    if _quiet:
        return
    # Assembled rather than styled over a base: a `muted` base is `dim`, and
    # rich composes styles, so a green marker on top of it comes out dim
    # green - which is precisely the colour that was meant to stand out.
    line = Text.assemble(
        _DETAIL_INDENT,
        (marker, _MARKER_STYLES.get(marker, "boepie.marker")),
        (f" {text}", "muted"),
    )
    console.print(line, soft_wrap=True)


def details(marker: str, items: Sequence[str], *, limit: int | None = DETAIL_LIMIT) -> None:
    """Every item an operation touched, capped so a large batch stays readable.

    `limit=None` prints all of them. The count is already on the operation
    line above, so the elision loses nothing but names.
    """
    shown = list(items) if limit is None else list(items)[:limit]
    for item in shown:
        detail(marker, item)
    remaining = len(items) - len(shown)
    if remaining:
        muted(f"{_DETAIL_INDENT}  ... and {remaining} more")


# ---------------------------------------------------------------------------
# Diagnostics: deliberately outside the column
# ---------------------------------------------------------------------------


def _diagnostic(
    label: str, style: str, text: str, *, stderr: bool = False, indent: str = ""
) -> None:
    line = Text(f"{indent}{label}: {text}")
    _MESSAGE_HIGHLIGHTER.highlight(line)
    line.stylize(style, len(indent), len(indent) + len(label) + 1)
    (error_console if stderr else console).print(line, soft_wrap=True)


def note(text: str, *, stderr: bool = False) -> None:
    """`warning: ...` - something is off and the command carries on.

    Column zero, beside the operations: a problem has to break the left edge
    to be seen, and must not scan as one more step that went fine.
    Lowercase, as uv and cargo print it.

    `stderr` is for a command whose stdout is a *payload* rather than a
    report, where a warning printed among it would end up in whatever file
    the user redirected it to. Everywhere else stdout is the report and a
    diagnostic belongs in it.
    """
    if _quiet:
        return
    _diagnostic("warning", "warning", text, stderr=stderr)


# Advice is indented under the operation it follows. `warning:` and `error:`
# keep the margin, because a problem has to break the left edge to be seen; a
# hint is subordinate to the line above it - the next thing to do about what
# just happened - and indenting says so.
_HINT_INDENT = " " * _CONTENT_INDENT


def hint(text: str, *, stderr: bool = False) -> None:
    """`hint: ...` - the command to run next.

    `stderr` as for `note`: it follows the warning it belongs to.
    """
    if _quiet:
        return
    _diagnostic("hint", "boepie.hint", text, stderr=stderr, indent=_HINT_INDENT)


def next_step(command: str, *, before: str = "", note: str = "", stderr: bool = False) -> None:
    """The "what to run now" line a command closes with, as a `hint:`.

    One helper so the phrasing and the command's styling stay identical
    everywhere. It reads as a diagnostic rather than an operation because
    that is what it is - advice about a command that has not run yet, which
    must not scan as a step that already did.
    """
    if _quiet:
        return
    preamble = f"{before} " if before else ""
    trailer = f" {note}" if note else ""
    hint(f"{preamble}run `{command}`{trailer}".strip(), stderr=stderr)


# ---------------------------------------------------------------------------
# Verbosity
# ---------------------------------------------------------------------------

# --quiet suppresses the report but never a failure. Module-level because it
# is set once from the CLI's own option and read by every primitive.
_quiet = False


def set_verbosity(*, quiet: bool = False) -> None:
    """Apply `--quiet` for the rest of the process."""
    global _quiet
    _quiet = quiet


# ---------------------------------------------------------------------------
# Fragments inside a message
# ---------------------------------------------------------------------------

# These return text rather than printing it: a command is almost always part
# of a sentence a caller is composing, and the sentence belongs to the
# caller. What belongs here is the *delimiter*, because the delimiter is what
# the highlighter reads to decide the style - so a call site that picks its
# own is choosing a colour without knowing it.


def command(invocation: str) -> str:
    """An invocation the reader is being told to run.

    Backticks, which is what uv, cargo and click all use and what survives
    being copied out of a terminal. Use it for any command - boepie's own or
    not - and never for a value.
    """
    return f"`{invocation}`"


def named_location(name: str, location: object) -> Text:
    """A name and where it lives on disk: an agent and its MCP config file.

    Callers print it with `soft_wrap`: the path is one token, and rich's word
    wrap would otherwise break a long one mid-token into something
    uncopyable.
    """
    root = Text()
    root.append(name, style="boepie.name")
    root.append(f" {location}", style="boepie.path")
    return root


# ---------------------------------------------------------------------------
# Errors that abort the command
# ---------------------------------------------------------------------------


class PlainMessage(click.ClickException):
    """Base for every abort whose message boepie wrote itself.

    It exists so `cli._PlainErrorFormatter` has one type to check. These
    messages routinely end by naming the command that fixes the problem, and
    rich-click's bordered panel word-wraps that across a border into
    something the reader cannot copy - so they render through their own
    `show` instead. A new abort type that forgot to be listed there would
    silently get the panel back; subclassing this cannot.
    """


class CliError(PlainMessage):
    """A ClickException that reports through the themed stderr console.

    click's own `show` writes an unstyled `Error: ...`; this keeps that
    wording and stream and only colours it, so scripts parsing stderr see
    what they always did.

    soft_wrap for the same reason: click emits the message as one unwrapped
    line, and these messages routinely name the command that fixes the
    problem - rich's word wrap would split that across a line break and make
    it uncopyable.
    """

    def show(self, file: object = None) -> None:
        # Text(style=...) would make `failure` the base style of everything
        # appended after it, not just the prefix.
        line = Text()
        line.append("Error: ", style="failure")
        message = Text(self.format_message())
        _MESSAGE_HIGHLIGHTER.highlight(message)
        line.append_text(message)
        error_console.print(line, soft_wrap=True)
