"""Build Hamilton drivers from a parsed config or a list of modules.

Nodes in a driver built here run under xarray's `arithmetic_join="exact"`:
arithmetic between arrays whose shared coordinates differ raises
`xarray.AlignmentError` naming the dimension, rather than silently intersecting
them. Raised in a `[[node]]` expression, it is the cause of a `CatenaValueError`
naming the node. A node that wants an inner join aligns its operands explicitly,
with `xr.align(a, b, join="inner")`.

A node that returns a pint quantity raises a `CatenaValueError` naming it, whether
the quantity is the result itself, the data of a returned `DataArray` or of a
`Dataset` variable, or an item of a returned list, tuple, `dict` or dataclass. Call
`xarray_annotated.units.dequantify` on a quantified array before returning it. A
`[[node]]` that returns a quantified `DataArray` has it dequantified for it.

An application that prints catena's errors itself can call
`quiet_hamilton_errors` to stop Hamilton logging the same failures again.
"""

import contextlib
import dataclasses
import logging
from pathlib import Path
from typing import Any

import xarray as xr
from hamilton import driver
from hamilton.graph_utils import find_functions
from hamilton.lifecycle import GraphExecutionHook, NodeExecutionHook
from hamilton.settings import ENABLE_POWER_USER_MODE
from xarray_annotated import ContractError

from .errors import CatenaError, CatenaValueError
from .importing import import_user_module
from .specs import CacheSpec, NodeSpec, ParsedConfig, RegisteredModule


class _QuietHamilton(logging.Filter):
    """Drop Hamilton's report of an error catena explains, and its support banner."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        if isinstance(exc, (ContractError, CatenaError)):
            return False
        return record.msg is not driver.SLACK_ERROR_MESSAGE


def quiet_hamilton_errors() -> None:
    """Stop Hamilton logging what a caller reporting catena's errors already shows.

    When a node raises, Hamilton logs the node with its inputs and traceback, then
    an invitation to its support channel. This drops the first for a
    `ContractError` or a `CatenaError`, whose message names the node, and the
    second always. Other failures keep Hamilton's report, since it names the node
    a bug is in. Calling it again has no further effect.
    """
    for name in (driver.__name__, "hamilton.execution.graph_functions"):
        hamilton = logging.getLogger(name)
        if not any(isinstance(f, _QuietHamilton) for f in hamilton.filters):
            hamilton.addFilter(_QuietHamilton())


class _ExactAlignment(GraphExecutionHook):
    """Run every node under `xr.set_options(arithmetic_join="exact")`."""

    def __init__(self) -> None:
        self._stack = contextlib.ExitStack()

    def run_before_graph_execution(self, **kwargs: Any) -> None:
        """Switch exact alignment on for this execution."""
        self._stack.enter_context(xr.set_options(arithmetic_join="exact"))

    def run_after_graph_execution(self, **kwargs: Any) -> None:
        """Restore the alignment option in force before the execution."""
        # Hamilton calls this from a `finally`, so the option is restored when a
        # node raises.
        self._stack.close()


class _NoQuantifiedResults(NodeExecutionHook):
    """Refuse a node result that holds a pint quantity."""

    def run_before_node_execution(self, **kwargs: Any) -> None:
        """Do nothing: only results are checked."""

    def run_after_node_execution(
        self, *, node_name: str, result: Any, success: bool, **kwargs: Any
    ) -> None:
        """Raise if a successful node's result holds a pint quantity."""
        if success and _holds_quantity(result):
            raise CatenaValueError(
                f"Node {node_name!r} returned a pint quantity. Nodes pass on plain "
                f"arrays labelled with their units: call "
                f"xarray_annotated.units.dequantify on a quantified array before "
                f"returning it."
            )


def _holds_quantity(result: Any) -> bool:
    """Return whether `result`, or an item or field of it, holds a pint quantity."""
    if _is_quantified(result):
        return True
    if isinstance(result, dict):
        items = result.values()
    elif isinstance(result, list | tuple):
        items = result
    elif dataclasses.is_dataclass(result) and not isinstance(result, type):
        items = (getattr(result, f.name) for f in dataclasses.fields(result))
    else:
        return False
    return any(_is_quantified(item) for item in items)


def _is_quantified(value: Any) -> bool:
    """Return whether `value` is a pint quantity or an array holding one."""
    if isinstance(value, xr.DataArray):
        variables = [value.variable, *value.coords.variables.values()]
    elif isinstance(value, xr.Dataset):
        variables = list(value.variables.values())
    else:
        return _is_pint(value)
    # `Variable._data` is the wrapper itself, so a lazily opened variable is not
    # read; `_meta` finds pint inside dask chunks.
    return any(
        _is_pint(v._data) or _is_pint(getattr(v._data, "_meta", None))
        for v in variables
    )


def _is_pint(value: Any) -> bool:
    # Duck-typed: pint is not a direct dependency.
    return hasattr(value, "magnitude") and hasattr(value, "units")


def _refuse_redefined_functions(modules: dict[str, Any]) -> None:
    """Raise if a function is defined by more than one of `modules`.

    Hamilton refuses this too, but with a bare `ValueError` that names neither
    source as the config does. `modules` maps each identifier to its module.
    """
    sources: dict[str, list[str]] = {}
    for mod, module in modules.items():
        source = "[[node]] / [[resample]]" if mod == "node" else repr(mod)
        for name, _ in find_functions(module):
            sources.setdefault(name, []).append(source)
    if clashes := {name: s for name, s in sources.items() if len(s) > 1}:
        lines = "\n".join(
            f"  {name!r} is defined by {' and '.join(s)}"
            for name, s in sorted(clashes.items())
        )
        raise CatenaValueError(
            f"node names must be unique across modules and generated nodes:\n{lines}"
            f"\nRename one of each, or allow a later module to override an earlier "
            f"one (allow_module_overrides=True; CLI: --allow-overrides)."
        )


def build_driver(
    modules: list[str],
    config: dict[str, Any],
    allow_module_overrides: bool = False,
    cache: CacheSpec | None = None,
    node_specs: list[NodeSpec] | None = None,
    base: Path | None = None,
    registered: list[RegisteredModule] | None = None,
    check_contracts: bool = True,
) -> driver.Driver:
    """Build a Hamilton driver from a list of module names and config.

    Parameters
    ----------
    modules
        List of module identifiers: the built-in short name "node", a dotted
        import path to an installed module (e.g. "mypkg.mymodel"), or a path to a
        .py file (e.g. "nodes.py").
    config
        Configuration dict passed to the Hamilton driver. Copied, not mutated.
    allow_module_overrides
        If True, allow later modules to override earlier ones.
    cache
        If provided, enable Hamilton result caching according to this spec.
    node_specs
        The `[[node]]` specs to generate the built-in "node" module from
        (`catena.config.ParsedConfig.node_specs`). Required whenever "node"
        appears in `modules`.
    base
        The directory a relative .py path in `modules` resolves against, normally
        the one holding the config (`catena.specs.ParsedConfig.base`).
    registered
        The modules an installed package supplied
        (`catena.specs.ParsedConfig.registered_modules`). Used only to name the
        responsible distribution if one of them fails to import.
    check_contracts
        Run `catena.contract_check.check_dag_contracts` on the built driver.
        Pass `False` only to run that check separately, as `catena.dry_run`
        does to record its failure alongside the other stages.

    Returns
    -------
    driver.Driver
        A configured Hamilton driver ready for execution.
    """
    config = dict(config)
    config[ENABLE_POWER_USER_MODE] = True

    from .nodegen import make_node_module

    if "node" in modules and not node_specs:
        raise CatenaValueError(
            "The built-in 'node' module was requested but no node_specs were "
            "given, so it would generate no nodes. Pass "
            "node_specs=parsed.node_specs."
        )

    by = {m.import_path: m.distribution for m in registered or ()}
    modules_ = []
    for mod in modules:
        if mod == "node":
            modules_.append(make_node_module(node_specs or [], base))
        else:
            modules_.append(import_user_module(mod, base, by.get(mod)))
    if not allow_module_overrides:
        _refuse_redefined_functions(dict(zip(modules, modules_, strict=True)))

    dr = (
        driver.Builder()
        .with_modules(*modules_)
        .with_config(config)
        .with_adapters(_ExactAlignment(), _NoQuantifiedResults())
    )

    if allow_module_overrides:
        dr = dr.allow_module_overrides()

    if cache is not None:
        from .caching import apply_cache

        dr = apply_cache(dr, cache)

    built = dr.build()

    # The flagship guarantee: every declared contract on the whole DAG is checked
    # here, before any compute. A no-op when xarray-annotated is switched off.
    if check_contracts:
        from .contract_check import check_dag_contracts

        check_dag_contracts(built)

    return built


def build_driver_from_config(
    parsed: ParsedConfig,
    *,
    allow_module_overrides: bool = False,
    cache: CacheSpec | None = None,
    check_contracts: bool = True,
) -> driver.Driver:
    """Build the Hamilton driver a parsed config describes.

    Calls `build_driver` with the config's modules, driver config, `[[node]]`
    specs, base directory and registered modules; the remaining parameters are
    passed through unchanged. `cache` is not read from `parsed.cache_spec`, so
    that building a driver creates a cache directory only when asked to.
    """
    return build_driver(
        modules=parsed.modules,
        config=parsed.driver_config,
        allow_module_overrides=allow_module_overrides,
        cache=cache,
        node_specs=parsed.node_specs,
        base=parsed.base,
        registered=parsed.registered_modules,
        check_contracts=check_contracts,
    )
