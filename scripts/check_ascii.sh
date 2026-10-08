# Refuse any non-ASCII byte in a file boepie tracks. The project rule is ASCII
# everywhere: no em dashes, arrows, curly quotes or middle dots. Use `-`, `->`,
# `:` and straight quotes instead.
#
# `-r` so the same script serves pre-commit, which passes changed files one by
# one, and CI, which passes directories. `-I` with it, because a recursive
# walk reaches compiled bytecode and a `.pyc` holds UTF-8 string constants -
# without it the check fails on every directory that has ever been imported.
# `-I` is enough for `__pycache__`: a `.pyc` header always holds NUL bytes,
# which is what makes grep treat a file as binary.
# `-H` because pre-commit passes one changed file as one argument, and grep
# then omits the file name from the line it prints.
#
# The pattern is a range of bytes in the C locale, not `-P '[^\x00-\x7F]'`:
# BSD grep, on macOS, is believed to have no `-P` (CI's macOS job will say).
# In the C locale a byte is a character, so
# the range matches exactly the bytes above 127, in GNU and BSD grep alike.
#
# grep exits 0 for a match, 1 for none, and 2 when it fails - a path it
# cannot read, an option it does not know. Each is handled apart: an `if
# grep` reads 2 as "no match" and passes without having looked.
#
# The guard on no arguments: GNU grep given `-r` and no path searches the
# working directory (the whole repository, `.venv` included), and a grep
# without that behaviour reads standard input, which in CI is empty, finds
# nothing and passes without having looked. Neither checks what was asked.
#
# No exemptions. Copied from kennis, where vendored assets were expected to
# need one and measurably did not.
if [ "$#" -eq 0 ]; then
    echo "check_ascii: nothing to check" >&2
    exit 0
fi
LC_ALL=C grep -rHIn "$(printf '[\200-\377]')" "$@"
status=$?
case "$status" in
    0) echo "error: non-ASCII bytes above" >&2; exit 1 ;;
    1) exit 0 ;;
    *) echo "check_ascii: grep failed with status $status" >&2; exit 2 ;;
esac
