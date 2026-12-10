"""Experimental: describe node modules and data files as JSON-ready records.

`describe_modules` builds a set of modules into one DAG, at their default
settings, and describes what a config for them needs: each module's settings and
the `@config.when*` variants they select, and each node's inputs and output with
the contracts declared on them. Name each module as for
`catena.scaffold.generate_config`:

```python
from catena.introspect import describe_modules

description = describe_modules(["nodes.py"], base="recipes/flux_pipeline")
[node.name for node in description.nodes]
description.to_dict()
```

`describe_dataset` summarises a data file from its metadata, in the terms the
contract check uses: each variable's dimensions, dtype and `units` attribute,
and the span and inferred frequency of each time axis. No data variable is
loaded.

```python
from catena.introspect import describe_dataset

describe_dataset("met.nc", vars=["tair"]).to_dict()
```

Each `to_dict` carries `schema_version`, which is raised whenever its layout
changes in a way a consumer could notice, other than by gaining a key.
"""

import inspect
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import xarray as xr
from hamilton.graph_utils import find_functions
from hamilton.node import DependencyType, Node
from xarray_annotated import (
    Coords,
    Declared,
    Dims,
    Dtype,
    Freq,
    Unit,
    declaration_from_hint,
)

from .contract_check import _output_hint
from .errors import CatenaFileNotFoundError, CatenaValueError
from .io import _load_raw, time_dims
from .scaffold import (
    ANY_OTHER,
    _is_data,
    _Modules,
    _selectors,
    _variant_changes,
)
from .wiring_check import terminal_nodes

__all__ = [
    "SCHEMA_VERSION",
    "DatasetDescription",
    "ModuleDescription",
    "ModulesDescription",
    "NodeDescription",
    "NodeInput",
    "Setting",
    "TimeAxis",
    "Variable",
    "Variant",
    "declared_dict",
    "describe_dataset",
    "describe_modules",
]

SCHEMA_VERSION = 1
"""The version of the layout every `to_dict` here returns."""

InputKind = Literal["node", "data", "setting"]


def declared_dict(declared: Declared | None) -> dict[str, Any] | None:
    """Return the facets `declared` declares as JSON-ready data, or `None`.

    Examples
    --------
    >>> declared_dict(Declared(unit=Unit("K"), dims=Dims("time")))
    {'unit': 'K', 'dims': {'names': ['time'], 'ordered': False}}
    """
    # TODO: replace with xarray-annotated's own serialisation once it has a public
    # one; this mirrors the private `xarray_annotated._contract._marker_dict`.
    if declared is None:
        return None
    out: dict[str, Any] = {}
    if isinstance(declared.unit, Unit):
        out["unit"] = declared.unit.unit
    if isinstance(declared.dims, Dims):
        out["dims"] = {
            "names": list(declared.dims.names),
            "ordered": declared.dims.ordered,
        }
    if isinstance(declared.dtype, Dtype):
        out["dtype"] = declared.dtype.dtype
    if isinstance(declared.coords, Coords):
        out["coords"] = {"names": list(declared.coords.names)}
    if isinstance(declared.freq, Freq):
        out["freq"] = {
            "freq": declared.freq.freq,
            "dim": declared.freq.dim,
            "gaps_ok": declared.freq.gaps_ok,
        }
    return out


def _json_value(value: Any) -> Any:
    """Return `value` if JSON can hold it as it is, else its `repr`."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, list | tuple) and all(
        v is None or isinstance(v, str | int | float | bool) for v in value
    ):
        return list(value)
    return repr(value)


def _summary(doc: str | None) -> str:
    """Return the first paragraph of a docstring, on one line."""
    if not doc:
        return ""
    first = inspect.cleandoc(doc).split("\n\n", 1)[0]
    return " ".join(first.split())


# ---------------------------------------------------------------------------
# Modules and nodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeInput:
    """One thing a node consumes.

    Attributes
    ----------
    name
        The input's node name.
    kind
        `"node"` if another node produces it, `"data"` if a config must load it
        from a file, or `"setting"` if a config must set it in a module section.
    required
        False for a parameter with a default, which a run may leave unset.
    declared
        The contract this node declares on the input, if any.
    """

    name: str
    kind: InputKind
    required: bool
    declared: Declared | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the input as JSON-ready data."""
        return {
            "name": self.name,
            "kind": self.kind,
            "required": self.required,
            "declared": declared_dict(self.declared),
        }


@dataclass(frozen=True)
class NodeDescription:
    """One node of the DAG, what it consumes, and what it declares it produces.

    Attributes
    ----------
    name
        The node name, which a config uses in `[outputs.*]` and `[[node]]`.
    module
        The section of the module defining it.
    function
        The function it comes from, when a decorator names the node differently.
    doc
        The first paragraph of its docstring.
    declared
        The contract declared on its output, if any.
    inputs
        What it consumes, in signature order.
    """

    name: str
    module: str
    function: str | None
    doc: str
    declared: Declared | None
    inputs: tuple[NodeInput, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the node as JSON-ready data."""
        return {
            "name": self.name,
            "module": self.module,
            "function": self.function,
            "doc": self.doc,
            "declared": declared_dict(self.declared),
            "inputs": [i.to_dict() for i in self.inputs],
        }


@dataclass(frozen=True)
class Setting:
    """A keyword-only parameter a module section may set.

    Attributes
    ----------
    name
        The key to write in the module's section.
    default
        Its default, or `None` when `has_default` is False.
    has_default
        False for a setting a config must give.
    """

    name: str
    default: Any = None
    has_default: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return the setting as JSON-ready data."""
        return {
            "name": self.name,
            "default": _json_value(self.default),
            "has_default": self.has_default,
        }


@dataclass(frozen=True)
class Variant:
    """What one value of a `@config.when*` setting changes about the inputs.

    Attributes
    ----------
    value
        The value, or `None` for every value no decorator names.
    added
        Inputs the value needs that the defaults do not.
    removed
        Inputs the defaults need that the value does not.
    error
        Why the modules do not build with this value, if they do not.
    """

    value: Any
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the variant as JSON-ready data, with `any_other` for `None`."""
        return {
            "value": _json_value(self.value),
            "any_other": self.value is None,
            "added": list(self.added),
            "removed": list(self.removed),
            "error": self.error,
        }


@dataclass(frozen=True)
class ModuleDescription:
    """One requested module, as a config section.

    Attributes
    ----------
    section
        The config section it is written under.
    import_path
        Where it is imported from.
    registered
        True if an installed package registers it, so its section needs no
        `_import_path`.
    doc
        The first paragraph of its docstring.
    settings
        Its keyword-only parameters, sorted by name.
    variants
        For each setting a `@config.when*` decorator in it reads, what each value
        changes. Empty for a setting whose values catena cannot list.
    """

    section: str
    import_path: str
    registered: bool
    doc: str
    settings: tuple[Setting, ...] = ()
    variants: dict[str, tuple[Variant, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the module as JSON-ready data."""
        return {
            "section": self.section,
            "import_path": self.import_path,
            "registered": self.registered,
            "doc": self.doc,
            "settings": [s.to_dict() for s in self.settings],
            "variants": {
                key: [v.to_dict() for v in values]
                for key, values in self.variants.items()
            },
        }


@dataclass(frozen=True)
class ModulesDescription:
    """A set of modules built into one DAG at their default settings.

    Attributes
    ----------
    modules
        Each requested module, in the order given.
    nodes
        Every node the modules define, sorted by name.
    data_inputs
        The data inputs a config must load, sorted: what some node requires
        and none produces.
    terminal
        The nodes no other node consumes, the default `[outputs]`.
    """

    modules: tuple[ModuleDescription, ...]
    nodes: tuple[NodeDescription, ...]
    data_inputs: tuple[str, ...] = ()
    terminal: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the description as JSON-ready data."""
        return {
            "schema_version": SCHEMA_VERSION,
            "modules": [m.to_dict() for m in self.modules],
            "nodes": [n.to_dict() for n in self.nodes],
            "data_inputs": list(self.data_inputs),
            "terminal": list(self.terminal),
        }


def describe_modules(
    modules: Sequence[str], *, base: str | Path | None = None
) -> ModulesDescription:
    """Describe `modules`, built into one DAG at their default settings.

    Parameters
    ----------
    modules
        As for `catena.scaffold.generate_config`: registered section names, or
        `_import_path`s.
    base
        The directory a relative `.py` path resolves against.

    Returns
    -------
    ModulesDescription
        The modules, their settings and variants, and every node.

    Raises
    ------
    CatenaValueError
        If a module cannot be found or imported, or the modules do not build into
        one DAG at their defaults.
    """
    modules_ = _Modules.load(modules, base)
    dr = modules_.build(modules_.config)
    sections_by_module = {mod.__name__: s for s, mod in modules_.imported.items()}

    produced = {node.name for node in dr.graph.get_nodes() if not node.user_defined}
    nodes = tuple(
        _describe_node(node, produced, sections_by_module)
        for node in sorted(dr.graph.get_nodes(), key=lambda n: n.name)
        if not node.user_defined
    )
    data_inputs = sorted(
        {
            i.name
            for node in nodes
            for i in node.inputs
            if i.kind == "data" and i.required
        }
    )

    changes = _variant_changes(modules_, dr)
    owners = {key: owner for key, (owner, _) in _selectors(modules_.imported).items()}
    described = tuple(
        ModuleDescription(
            section=section,
            import_path=path,
            registered=registered,
            doc=_summary(modules_.imported[section].__doc__),
            settings=_module_settings(modules_.imported[section]),
            variants={
                key: tuple(
                    Variant(
                        None if value is ANY_OTHER else value,
                        change.added,
                        change.removed,
                        change.error,
                    )
                    for value, change in by_value.items()
                )
                for key, by_value in changes.items()
                if owners.get(key) == section
            },
        )
        for section, (path, registered) in modules_.sections.items()
    )
    return ModulesDescription(
        modules=described,
        nodes=nodes,
        data_inputs=tuple(data_inputs),
        terminal=tuple(sorted(terminal_nodes(dr))),
    )


def _describe_node(
    node: Node, produced: set[str], sections_by_module: dict[str, str]
) -> NodeDescription:
    """Describe one node of a built DAG."""
    fns = node.originating_functions or ()
    fn = fns[0] if fns else None
    fn_name = getattr(fn, "__name__", None)
    section = sections_by_module.get(getattr(fn, "__module__", ""), "")
    inputs = []
    for dep, (hint, dep_type) in node.input_types.items():
        if dep in produced:
            kind: InputKind = "node"
        elif _is_data(hint):
            kind = "data"
        else:
            kind = "setting"
        inputs.append(
            NodeInput(
                name=dep,
                kind=kind,
                required=dep_type == DependencyType.REQUIRED,
                declared=declaration_from_hint(hint),
            )
        )
    return NodeDescription(
        name=node.name,
        module=section,
        function=fn_name if fn_name != node.name else None,
        doc=_summary(node.documentation),
        declared=declaration_from_hint(_output_hint(node)),
        inputs=tuple(inputs),
    )


def _module_settings(module: Any) -> tuple[Setting, ...]:
    """Return the keyword-only parameters of a module's node functions."""
    found: dict[str, Setting] = {}
    for _, func in find_functions(module):
        for param in inspect.signature(func).parameters.values():
            if param.kind is not inspect.Parameter.KEYWORD_ONLY:
                continue
            if param.name in found:
                continue
            if param.default is inspect.Parameter.empty:
                found[param.name] = Setting(param.name, has_default=False)
            else:
                found[param.name] = Setting(param.name, param.default)
    return tuple(found[name] for name in sorted(found))


# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Variable:
    """One variable or coordinate of a data file, from its metadata.

    Attributes
    ----------
    name
        Its name in the file.
    dims
        Its dimensions, in order.
    shape
        Its size along each of `dims`.
    dtype
        Its dtype, as numpy names it.
    units
        Its `units` attribute, if it has one.
    long_name
        Its `long_name` attribute, if it has one.
    """

    name: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    units: str | None = None
    long_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the variable as JSON-ready data."""
        return {
            "name": self.name,
            "dims": list(self.dims),
            "shape": list(self.shape),
            "dtype": self.dtype,
            "units": self.units,
            "long_name": self.long_name,
        }


@dataclass(frozen=True)
class TimeAxis:
    """One time dimension of a data file.

    Attributes
    ----------
    dim
        The dimension's name.
    size
        How many steps it has.
    start
        Its first value, as ISO 8601.
    end
        Its last value, as ISO 8601.
    freq
        Its frequency as `xarray.infer_freq` gives it, or `None` for an axis
        that is irregular or shorter than three steps.
    """

    dim: str
    size: int
    start: str | None
    end: str | None
    freq: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return the axis as JSON-ready data."""
        return {
            "dim": self.dim,
            "size": self.size,
            "start": self.start,
            "end": self.end,
            "freq": self.freq,
        }


@dataclass(frozen=True)
class DatasetDescription:
    """A data file's variables, coordinates and time axes.

    Attributes
    ----------
    path
        The file described.
    dims
        Each dimension's size.
    variables
        The data variables described, sorted by name.
    coords
        The coordinates, sorted by name.
    time
        The time dimensions, as `catena.io.time_dims` finds them.
    """

    path: Path
    dims: dict[str, int]
    variables: tuple[Variable, ...]
    coords: tuple[Variable, ...]
    time: tuple[TimeAxis, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the description as JSON-ready data."""
        return {
            "schema_version": SCHEMA_VERSION,
            "path": str(self.path),
            "dims": dict(self.dims),
            "variables": [v.to_dict() for v in self.variables],
            "coords": [c.to_dict() for c in self.coords],
            "time": [t.to_dict() for t in self.time],
        }


def describe_dataset(
    path: str | Path, *, vars: Sequence[str] | None = None
) -> DatasetDescription:
    """Summarise a data file from its metadata, without loading any variable.

    Parameters
    ----------
    path
        A file in any format catena reads.
    vars
        The data variables to describe. All of them by default.

    Returns
    -------
    DatasetDescription
        Its dimensions, variables, coordinates and time axes.

    Raises
    ------
    CatenaFileNotFoundError
        If there is no file at `path`.
    CatenaValueError
        If `vars` names a variable the file does not hold.
    """
    path = Path(path)
    if not path.exists():
        raise CatenaFileNotFoundError(f"There is no file at {path}.")
    with _load_raw(str(path)) as ds:
        names = sorted(str(v) for v in ds.data_vars)
        if vars is not None:
            missing = [v for v in vars if v not in ds.data_vars]
            if missing:
                raise CatenaValueError(
                    f"{path} holds no variable {', '.join(map(repr, missing))}; "
                    f"it holds {', '.join(map(repr, names))}."
                )
            names = sorted(vars)
        return DatasetDescription(
            path=path,
            dims={str(d): int(n) for d, n in ds.sizes.items()},
            variables=tuple(_variable(str(n), ds[n]) for n in names),
            coords=tuple(_variable(str(n), ds[n]) for n in sorted(map(str, ds.coords))),
            time=tuple(_time_axis(ds, dim) for dim in time_dims(ds)),
        )


def _variable(name: str, da: xr.DataArray) -> Variable:
    """Describe one variable from its metadata."""
    units = da.attrs.get("units")
    long_name = da.attrs.get("long_name")
    return Variable(
        name=name,
        dims=tuple(str(d) for d in da.dims),
        shape=tuple(int(n) for n in da.shape),
        dtype=str(da.dtype),
        units=None if units is None else str(units),
        long_name=None if long_name is None else str(long_name),
    )


def _time_axis(ds: xr.Dataset, dim: str) -> TimeAxis:
    """Describe one time dimension: its span and inferred frequency."""
    index = ds.indexes[dim]
    size = len(index)
    try:
        freq = xr.infer_freq(ds[dim]) if size >= 3 else None
    except (TypeError, ValueError):
        freq = None
    return TimeAxis(
        dim=dim,
        size=size,
        start=index[0].isoformat() if size else None,
        end=index[-1].isoformat() if size else None,
        freq=None if freq is None else str(freq),
    )
