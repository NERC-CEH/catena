"""Boundaries the package layout is meant to enforce, as tests rather than directories.

`catena` keeps every module at the top level except the subpackage behind an
install extra, so a directory can no longer mark where an optional or heavyweight
dependency is allowed to appear. These tests do that instead, and unlike a directory
they fail in CI when someone crosses the line.
"""

import ast
import importlib.util
import pathlib
import pkgutil
import subprocess
import sys

import pytest

import catena

# Modules permitted to import the Hamilton API. Everything here either builds a
# `Driver`, generates modules to feed one, configures one, executes one, or reads
# the graph one holds. A new name belongs on this list only for the same reason.
HAMILTON_IMPORTERS = frozenset(
    {
        "catena.build",
        "catena.caching",
        "catena.blocking",
        "catena.contract_check",
        "catena.wiring_check",
        "catena.graph",
        "catena.scaffold",
        "catena.introspect",
    }
)

# Modules whose API may still change without notice. Each must open its docstring
# with `EXPERIMENTAL_DOCSTRING` and its docs page with `EXPERIMENTAL_ADMONITION`;
# no other module may carry either. To graduate a module, remove it here and the
# tests name the markers left to delete.
EXPERIMENTAL: frozenset[str] = frozenset({"catena.introspect", "catena.mcp"})

EXPERIMENTAL_DOCSTRING = "Experimental:"
EXPERIMENTAL_ADMONITION = '!!! warning "Experimental"'

MODULE_PAGES = pathlib.Path(__file__).parents[1] / "docs" / "reference" / "modules"


def _module_sources() -> dict[str, str]:
    """Every module in the installed package, mapped to its source text."""
    root = catena.__file__
    assert root is not None
    sources = {"catena": pathlib.Path(root).read_text()}
    for mod in pkgutil.walk_packages(catena.__path__, "catena."):
        spec = importlib.util.find_spec(mod.name)
        assert spec is not None
        assert spec.origin is not None
        sources[mod.name] = pathlib.Path(spec.origin).read_text()
    return sources


def _imports(text: str, package: str) -> bool:
    """Whether a source file imports `package` or anything inside it.

    Only import statements count, so a module may name the package in a string,
    a comment or an identifier.
    """
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import) and any(
            a.name.split(".")[0] == package for a in node.names
        ):
            return True
        if (
            isinstance(node, ast.ImportFrom)
            and not node.level
            and node.module
            and node.module.split(".")[0] == package
        ):
            return True
    return False


class TestSubpackagesAreOptionalExtras:
    """A subpackage exists only when its contents are behind an install extra."""

    def test_only_cli_and_mcp_are_subpackages(self):
        packages = {
            mod.name
            for mod in pkgutil.walk_packages(catena.__path__, "catena.")
            if mod.ispkg
        }
        assert packages == {"catena.cli", "catena.mcp"}


def _docstring(text: str) -> str:
    return ast.get_docstring(ast.parse(text)) or ""


def _page_opening(name: str) -> str | None:
    """The first line after the title of a module's docs page, if it has a page."""
    page = MODULE_PAGES / f"{name}.md"
    if not page.exists():
        return None
    body = [line for line in page.read_text().splitlines()[1:] if line.strip()]
    return body[0] if body else ""


class TestExperimentalModulesAreMarked:
    """An experimental module says so in its docstring and on its docs page.

    The marker is a list rather than a namespace, so graduating a module changes
    no import path.
    """

    @pytest.mark.parametrize("name", sorted(EXPERIMENTAL))
    def test_listed_module_exists(self, name):
        assert name in _module_sources()

    @pytest.mark.parametrize("name", sorted(EXPERIMENTAL))
    def test_listed_module_docstring_is_marked(self, name):
        assert _docstring(_module_sources()[name]).startswith(EXPERIMENTAL_DOCSTRING)

    @pytest.mark.parametrize("name", sorted(EXPERIMENTAL))
    def test_listed_module_page_is_marked(self, name):
        assert _page_opening(name) == EXPERIMENTAL_ADMONITION

    def test_no_unlisted_module_is_marked(self):
        offenders = [
            name
            for name, text in _module_sources().items()
            if name not in EXPERIMENTAL
            and (
                _docstring(text).startswith(EXPERIMENTAL_DOCSTRING)
                or _page_opening(name) == EXPERIMENTAL_ADMONITION
            )
        ]
        assert not offenders, offenders


class TestHamiltonIsConfinedToTheDagModules:
    """Hamilton is an implementation detail of a named handful of modules.

    Nothing stops `config.py` or `io.py` reaching for a `Driver`, and once one
    does, "where does Hamilton live?" has no answer again.
    """

    def test_no_other_module_imports_hamilton(self):
        offenders = [
            name
            for name, text in _module_sources().items()
            if name not in HAMILTON_IMPORTERS and _imports(text, "hamilton")
        ]
        assert not offenders, offenders

    @pytest.mark.parametrize("name", sorted(HAMILTON_IMPORTERS))
    def test_every_listed_module_actually_imports_hamilton(self, name):
        """A stale entry would license an import nobody meant to allow."""
        assert _imports(_module_sources()[name], "hamilton")


class TestTyperIsConfinedToTheCli:
    """No catena module outside `catena.cli` may import typer.

    typer ships in the optional `cli` extra, so a library import that reached
    for it would break every install that did not ask for the CLI — and would
    quietly re-establish the CLI as the place logic lives.
    """

    def test_no_library_module_imports_typer(self):
        offenders = [
            name
            for name, text in _module_sources().items()
            if not (name.startswith("catena.cli") or name.endswith(".cli"))
            and _imports(text, "typer")
        ]
        assert not offenders, offenders

    def test_import_catena_needs_no_typer(self):
        code = (
            "import sys; sys.modules['typer'] = None; "
            "import catena; "
            "assert catena.run and catena.dry_run and catena.build_graph"
        )
        assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


class TestMcpIsConfinedToItsSubpackage:
    """No catena module outside `catena.mcp` may import the `mcp` SDK.

    The SDK ships in the optional `mcp` extra. `catena.mcp` itself imports it at
    run time only in its submodules, so that `catena-mcp` can answer a missing
    extra with an install hint.
    """

    def test_no_module_outside_catena_mcp_imports_mcp(self):
        offenders = [
            name
            for name, text in _module_sources().items()
            if _imports(text, "mcp")
            and name != "catena.mcp"
            and not name.startswith("catena.mcp.")
        ]
        assert not offenders, offenders

    def test_import_catena_mcp_needs_no_mcp(self):
        code = (
            "import sys; sys.modules['mcp'] = None; "
            "import catena.mcp; assert catena.mcp.main"
        )
        assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def _catena_imports(text: str) -> set[str]:
    """The catena modules a source file imports, absolute or relative."""
    tree = ast.parse(text)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                found.add(f"catena.{node.module}" if node.module else "catena")
            elif node.module and node.module.split(".")[0] == "catena":
                found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.split(".")[0] == "catena")
    return found


class TestSpecsIsALeaf:
    """`specs` imports only `errors`, and `errors` imports nothing at all.

    Every other module depends on `specs`, so one import out of it can close a
    cycle through `config`, `input_checks` and `io`.
    """

    def test_specs_imports_only_errors(self):
        assert _catena_imports(_module_sources()["catena.specs"]) <= {"catena.errors"}

    def test_faults_imports_no_catena_module(self):
        assert not _catena_imports(_module_sources()["catena.faults"])

    def test_errors_imports_nothing(self):
        tree = ast.parse(_module_sources()["catena.errors"])
        imports = [
            n for n in ast.walk(tree) if isinstance(n, ast.Import | ast.ImportFrom)
        ]
        assert not imports


class TestOptionalExtrasStayUnimported:
    """`import catena` must not pull in a package from an optional extra.

    `build_graph` is re-exported from the package root, so `catena.graph` is
    imported on every `import catena`. Its graphviz import is therefore confined
    to a `TYPE_CHECKING` block, and this is what keeps it there.
    """

    @pytest.mark.parametrize("package", ["graphviz", "rioxarray", "pyproj", "mcp"])
    def test_importing_catena_does_not_load(self, package):
        code = (
            "import sys, catena; "
            f"loaded = [m for m in sys.modules if m.split('.')[0] == {package!r}]; "
            "assert not loaded, loaded"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
