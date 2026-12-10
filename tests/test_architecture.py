"""The two import rules that let boepie run without the stack it serves.

The global install has no scientific stack: it reads a binding, launches the
workspace's own environment, and registers itself. So what it runs must not
import `pipeline/` or any stack package, and `pipeline/` - the domain logic
the workspace environment runs - must not depend on the protocol or the
command line. Checked two ways, because they fail differently: the static
walk sees a module no other test imports, and the runtime import sees what
a module reaches for transitively, through a third party.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = PROJECT_ROOT / "src"
PACKAGE_ROOT = SOURCE_ROOT / "boepie"
PIPELINE_ROOT = PACKAGE_ROOT / "pipeline"

# The scientific stack. boepie declares none of it; the workspace supplies it.
STACK = ("stimela", "scabha", "cultcargo", "casacore", "numpy")

# The one module outside `pipeline/` that may import it: the server the
# workspace environment runs. A global module may reach it only from inside a
# function, as `cli.serve` does, so importing the command line does not load
# the stack.
SERVER = "boepie.server"

FORBIDDEN_TO_GLOBAL_MODULES = ("boepie.pipeline", *STACK)
FORBIDDEN_TO_THE_PIPELINE = ("fastmcp", "click", "rich_click")


@dataclass(frozen=True)
class ImportedName:
    name: str
    inside_function: bool


def global_modules() -> list[Path]:
    """Every module outside `pipeline/` and the server: discovered, so a
    module added later is covered without being listed."""
    return sorted(
        path
        for path in PACKAGE_ROOT.rglob("*.py")
        if PIPELINE_ROOT not in path.parents and path != PACKAGE_ROOT / "server.py"
    )


def pipeline_modules() -> list[Path]:
    return sorted(PIPELINE_ROOT.rglob("*.py"))


def module_name_of(path: Path) -> str:
    """The dotted name `path` is importable under, given the src layout."""
    parts = list(path.relative_to(SOURCE_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _package_of(path: Path) -> str:
    """The package a relative import inside `path` is resolved against."""
    module = module_name_of(path)
    return module if path.name == "__init__.py" else module.rpartition(".")[0]


class _ImportCollector(ast.NodeVisitor):
    """Every module name imported, and whether inside a function body.

    Both the module a name is taken from and the dotted name are reported, so
    `from boepie import pipeline` is caught as well as `import
    boepie.pipeline`.
    """

    def __init__(self, package: str) -> None:
        self.package = package
        self.depth = 0
        self.names: list[ImportedName] = []

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function
    visit_Lambda = _function

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.names.append(ImportedName(alias.name, self.depth > 0))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0:
            base = node.module or ""
        else:
            ancestry = self.package.split(".")
            base = ".".join(ancestry[: len(ancestry) - node.level + 1])
            if node.module:
                base = f"{base}.{node.module}" if base else node.module
        if base:
            self.names.append(ImportedName(base, self.depth > 0))
            for alias in node.names:
                self.names.append(ImportedName(f"{base}.{alias.name}", self.depth > 0))


def imported_names(path: Path) -> list[ImportedName]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    collector = _ImportCollector(_package_of(path))
    collector.visit(tree)
    return collector.names


def _offends(name: str, forbidden: str) -> bool:
    return name == forbidden or name.startswith(f"{forbidden}.")


def test_there_are_global_modules_to_check() -> None:
    """A walk over an empty tree passes for the wrong reason."""
    names = {module_name_of(path) for path in global_modules()}

    assert {"boepie.cli", "boepie.__main__", "boepie.mcp_config"} <= names
    assert SERVER not in names


def test_there_are_pipeline_modules_to_check() -> None:
    assert "boepie.pipeline.stimela_config" in {module_name_of(path) for path in pipeline_modules()}


@pytest.mark.parametrize("path", global_modules(), ids=module_name_of)
def test_a_global_module_imports_no_pipeline_and_no_stack(path: Path) -> None:
    violations = sorted(
        imported.name
        for imported in imported_names(path)
        for forbidden in FORBIDDEN_TO_GLOBAL_MODULES
        if _offends(imported.name, forbidden)
    )

    assert not violations, f"{module_name_of(path)} imports {violations}"


@pytest.mark.parametrize("path", global_modules(), ids=module_name_of)
def test_a_global_module_reaches_the_server_only_from_a_function(path: Path) -> None:
    at_module_level = sorted(
        imported.name
        for imported in imported_names(path)
        if _offends(imported.name, SERVER) and not imported.inside_function
    )

    assert not at_module_level, f"{module_name_of(path)} imports {at_module_level} at import"


@pytest.mark.parametrize("path", pipeline_modules(), ids=module_name_of)
def test_a_pipeline_module_imports_no_protocol_and_no_command_line(path: Path) -> None:
    violations = sorted(
        imported.name
        for imported in imported_names(path)
        for forbidden in FORBIDDEN_TO_THE_PIPELINE
        if _offends(imported.name, forbidden)
    )

    assert not violations, f"{module_name_of(path)} imports {violations}"


def test_the_global_commands_run_without_the_stack() -> None:
    """Every global module imports, and `--help` runs, with the stack refused.

    In a subprocess with a meta-path finder that refuses the stack and
    `boepie.pipeline`, because the stack is installed in this environment
    and a third party's own imports are invisible to the static walk. CI's
    job without the stack is the stronger form of this; this runs in every
    job.
    """
    modules = [module_name_of(path) for path in global_modules()]
    program = f"""
import importlib
import sys

refused = {FORBIDDEN_TO_GLOBAL_MODULES!r}


class Refuse:
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in refused):
            raise ImportError(f"{{fullname}} is refused to the global install")
        return None


sys.meta_path.insert(0, Refuse())

for module in {modules!r}:
    importlib.import_module(module)

from boepie.cli import cli

for arguments in (["--help"], ["register", "--help"], ["serve", "--help"]):
    try:
        cli.main(arguments, prog_name="boepie", standalone_mode=False)
    except SystemExit as exit:
        assert exit.code in (0, None), (arguments, exit.code)
"""
    completed = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
