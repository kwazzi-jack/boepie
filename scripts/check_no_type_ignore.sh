# Refuse a silenced type error. The project rule is that types are fixed, not
# suppressed: a `# type: ignore` is a mypy finding that stops being reported
# without stopping being true. Narrow with `isinstance`, change the signature,
# or reach for the library's documented interface instead.
#
# Only Python files reach here, so this script cannot match its own text.
# `-H` because pre-commit passes a single changed file as a single argument,
# and grep then omits the file name from the line it prints. grep's status 2
# is a failure to look, not "no match"; see check_ascii.sh. `[[:space:]]`
# rather than `\s`, which is a GNU extension.
grep -HnE '#[[:space:]]*type:[[:space:]]*ignore' "$@"
status=$?
case "$status" in
    0) echo "error: silenced type errors above; fix the type instead" >&2; exit 1 ;;
    1) exit 0 ;;
    *) echo "check_no_type_ignore: grep failed with status $status" >&2; exit 2 ;;
esac
