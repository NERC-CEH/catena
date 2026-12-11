"""Build Hamilton drivers from a parsed config or a list of modules.

Nodes in a driver built here run under xarray's `arithmetic_join="exact"`:
arithmetic between arrays whose shared coordinates differ raises
`xarray.AlignmentError` naming the dimension, rather than silently intersecting
them. Raised in a `[[node]]` expression, it is the cause of a `CatenaValueError`
naming the node. A node that wants an inner join aligns its operands explicitly,
with `xr.align(a, b, join="inner")`.

An application that prints catena's errors itself can call
`quiet_hamilton_errors` to stop Hamilton logging the same failures again.
"""

import contextlib
import logging
from pathlib import Path
from typing import Any

import xarray as xr
from hamilton import driver
from hamilton.lifecycle import GraphExecutionHook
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

    dr = (
        driver.Builder()
        .with_modules(*modules_)
        .with_config(config)
        .with_adapters(_ExactAlignment())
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
