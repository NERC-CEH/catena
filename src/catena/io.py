"""I/O functions for loading inputs and saving outputs outside the Hamilton DAG."""

import os
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from .errors import CatenaFileNotFoundError, CatenaPermissionError, CatenaValueError
from .formats import format_for
from .specs import IO_SECTIONS, IOSpec, SubsetSpec, io_section_name
from .subsets import open_region_store, save_zarr_region, subset_path


def effective_suffix(label: str, spec: IOSpec) -> str:
    """Resolve the node-name suffix for an input/output section.

    Honours an explicit `IOSpec.suffix` when set; otherwise defaults to
    `_<label>`, or to bare names for the flat `[inputs]`/`[outputs]` form (whose
    label is `"inputs"` or `"outputs"`). Set `suffix = ""` for bare names.
    """
    if spec.suffix is not None:
        return spec.suffix
    if label in IO_SECTIONS:
        return ""
    return f"_{label}"


def var_mapping(
    label: str, spec: IOSpec, available: "list[str] | None" = None
) -> dict[str, str]:
    """Resolve a section's `node_name -> file_var` mapping.

    The two `IOSpec.vars` forms are reconciled here:

    - a **mapping** `{node_name: file_var}` is used verbatim (suffix-free);
    - a **list** yields `{f"{var}{suffix}": var}` using `effective_suffix`;
    - `vars is None` — an input section that omits `vars` — maps every name in
      `available` (the file's variables) through the suffix.
    """
    if isinstance(spec.vars, dict):
        return dict(spec.vars)
    suffix = effective_suffix(label, spec)
    names = list(available or []) if spec.vars is None else spec.vars
    return {f"{var}{suffix}": var for var in names}


def _check_requested_vars(
    label: str, path: str, ds: xr.Dataset, mapping: dict[str, str]
) -> None:
    """Raise if a section names variables the file does not contain.

    Without this, a typo in `vars` surfaces as an `xarray` `KeyError` from
    deep inside `load_inputs`, naming neither the config section nor the file.
    Every missing name in the section is reported at once, so fixing a config
    with several typos takes one run rather than several.

    Coordinates count as present: selecting one by name is legitimate, even
    though only data variables are *suggested* as alternatives.
    """
    missing = [
        var for var in dict.fromkeys(mapping.values()) if var not in ds.variables
    ]
    if not missing:
        return
    available = sorted(str(var) for var in ds.data_vars)
    where = io_section_name("inputs", label)
    lines = [
        f"{where} names variables that are not in {path}: "
        f"{', '.join(repr(var) for var in missing)}."
    ]
    for var in missing:
        close = get_close_matches(var, available, n=3, cutoff=0.6)
        if close:
            suggestions = ", ".join(repr(name) for name in close)
            lines.append(f"  {var!r}: did you mean {suggestions}?")
    lines.append(
        f"The file contains: {', '.join(available) if available else '(none)'}."
    )
    raise CatenaValueError("\n".join(lines))


# ---------------------------------------------------------------------------
# Internal helpers: opening datasets
# ---------------------------------------------------------------------------


def _load_raw(path: str) -> xr.Dataset:
    """Open any supported input file (`catena.formats` picks the reader)."""
    return format_for(path).read(path)


# ---------------------------------------------------------------------------
# Internal helpers: datetime handling
# ---------------------------------------------------------------------------


def time_dims(obj: xr.Dataset | xr.DataArray) -> list[str]:
    """Names of `obj`'s dimensions whose coordinate is datetime-like.

    A dimension counts as temporal when its dimension coordinate is a NumPy
    `datetime64` array or a cftime index (`CFTimeIndex`). Only true
    dimensions qualify.

    This is how catena finds *the* time axis without hardcoding the name
    `time`, and it backs the "at most one time dimension per input dataset"
    rule enforced in `load_inputs`.
    """
    dims: list[str] = []
    for dim in obj.dims:
        coord = obj.coords.get(dim)
        if coord is not None and (
            np.issubdtype(coord.dtype, np.datetime64)
            or isinstance(obj.indexes.get(dim), xr.CFTimeIndex)
        ):
            dims.append(str(dim))
    return dims


def sole_time_dim(obj: xr.Dataset | xr.DataArray, what: str) -> str:
    """Return the name of `obj`'s one time dimension, or raise.

    `what` names the object in the error message (e.g. a node name).
    """
    dims = time_dims(obj)
    if len(dims) == 1:
        return dims[0]
    if not dims:
        raise CatenaValueError(
            f"{what} has no time dimension (no dimension coordinate is "
            f"datetime-like); its dimensions are {list(obj.dims)}."
        )
    raise CatenaValueError(
        f"{what} has multiple time dimensions {sorted(dims)}; catena cannot tell "
        f"which is meant. Merge, select, or rename the extra datetime axis."
    )


# ---------------------------------------------------------------------------
# Internal helpers: saving datasets
# ---------------------------------------------------------------------------


def _save(ds: xr.Dataset, path: str | os.PathLike) -> None:
    """Write `ds` to any supported format (`catena.formats` picks the writer)."""
    format_for(path).write(ds, path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_raw_datasets(input_specs: dict[str, IOSpec]) -> dict[str, xr.Dataset]:
    """Open every configured input as a raw `Dataset` (before any subset).

    `load_inputs` calls this internally, and so does the input-checks pre-flight.
    Opens are lazy (metadata only), so calling it twice per run is cheap.

    Raises `CatenaFileNotFoundError` listing every input path that does not exist.
    """
    missing = [
        f"  {io_section_name('inputs', label)} {spec.path}"
        for label, spec in input_specs.items()
        if not Path(spec.path).exists()
    ]
    if missing:
        raise CatenaFileNotFoundError("input file(s) not found:\n" + "\n".join(missing))
    return {label: _load_raw(spec.path) for label, spec in input_specs.items()}


class InputConversionError(CatenaValueError):
    """Raised by `open_inputs` when a section's `units` cannot be applied.

    Either `units` names a node the section does not load, or an input's unit is
    missing or cannot convert to the one asked for.
    """


def _conversion_error(
    exc: Exception, da: xr.DataArray, unit: str, node: str, where: str, path: str
) -> InputConversionError:
    """Build the `InputConversionError` for `exc`, raised converting `da` to `unit`."""
    notes = getattr(exc, "__notes__", [])
    detail = " ".join(" ".join([str(exc), *notes]).split())
    message = (
        f"{where} cannot convert {node!r} (variable {da.name!r} in {path}) to "
        f"{unit!r}: {detail.rstrip('.')}."
    )
    if isinstance(exc, TypeError):
        message += (
            f" No unit conversion relates the two. If they are the same "
            f"quantity, drop {node!r} from 'units' and compute it in a "
            f"[[node]], with an expression giving the value in {unit!r}, "
            f"units = {unit!r} and overwrite_units = true."
        )
    return InputConversionError(message)


def _check_convertible(
    da: xr.DataArray, unit: str, node: str, where: str, path: str
) -> None:
    """Raise unless `da` can convert to `unit`, judging from its label alone.

    The same conversion runs on a stand-in holding only the label, so this reports
    exactly what converting `da` would, without reading its values.
    """
    import xarray_annotated as xra

    attrs = {"units": da.attrs["units"]} if "units" in da.attrs else {}
    try:
        xra.units.convert(xr.DataArray(1.0, attrs=attrs, name=da.name), unit)
    except (ValueError, TypeError) as exc:
        raise _conversion_error(exc, da, unit, node, where, path) from exc


def input_units(input_specs: dict[str, IOSpec]) -> dict[str, str]:
    """Map each input node an `[inputs.*]` section converts to its target unit."""
    return {
        node: unit
        for spec in input_specs.values()
        for node, unit in (spec.units or {}).items()
    }


def convert_inputs(inputs: dict[str, Any], units: dict[str, str]) -> dict[str, Any]:
    """Return `inputs` with each node `units` names converted to its unit.

    `xarray_annotated.units.convert` reads a plain array's values, as any
    arithmetic on it would, and leaves a dask-backed one lazy. `open_inputs` has
    already checked that every conversion can be made.
    """
    import xarray_annotated as xra

    return {
        node: xra.units.convert(da, units[node]) if node in units else da
        for node, da in inputs.items()
    }


def load_inputs(
    input_specs: dict[str, IOSpec],
    subset_spec: SubsetSpec | None = None,
) -> dict[str, xr.DataArray]:
    """Open the input files and convert units, as a flat dict of named DataArrays.

    This is `open_inputs`, then `convert_inputs` with each node a section's `units`
    names. Parameters are as for `open_inputs`.
    """
    return convert_inputs(
        open_inputs(input_specs, subset_spec), input_units(input_specs)
    )


def open_inputs(
    input_specs: dict[str, IOSpec],
    subset_spec: SubsetSpec | None = None,
) -> dict[str, xr.DataArray]:
    """Open the input files as a flat dict of named DataArrays, converting nothing.

    Node names are formed from each section's variables and its
    `effective_suffix` (`{var}{suffix}`, e.g. `temperature_daily`, or
    `elevation` for a section that sets `suffix = ""`). A section label
    supplies that suffix and nothing else; an input's frequency is validated
    where a consumer declares a `xarray_annotated.temporal.Freq` contract for it.

    A section naming a variable the file does not contain raises a catena error
    reporting the section, the file, and every missing name at once.

    Each conversion a section's `units` asks for is checked from the variable's
    unit alone, so one naming a node the section does not load, or whose unit is
    missing or cannot convert, raises `InputConversionError` before any values are
    read. The conversions themselves
    are left to `convert_inputs`, which `load_inputs` applies: a caller can then
    convert block by block, or not at all, as a dry run does.

    Inputs keep the dimensions and coordinates they have in their files; nothing
    is reshaped. To check that inputs share a grid, configure the `coords_equal`
    and `crs_equal` checks (`catena.input_checks`).

    Parameters
    ----------
    input_specs:
        Mapping from section label to `IOSpec` (path, vars, suffix).
        Typically `parsed_config.input_specs`.
    subset_spec:
        If provided, slice every input file carrying its `dim` to the specified
        range. Typically `parsed_config.subset_spec`.
    """
    inputs: dict[str, xr.DataArray] = {}
    raw_datasets = load_raw_datasets(input_specs)
    if subset_spec is not None:
        raw_datasets = subset_datasets(raw_datasets, subset_spec)

    # Invariant: at most one time dimension per input dataset. A second datetime
    # axis makes "the time dimension" ambiguous (for validation, resampling, and
    # output-store construction), so reject it up front with a clear message.
    for label, ds in raw_datasets.items():
        tdims = time_dims(ds)
        if len(tdims) > 1:
            raise CatenaValueError(
                f"{io_section_name('inputs', label)} has multiple time "
                f"dimensions {sorted(tdims)}; catena requires at most one time "
                f"dimension per input dataset."
            )

    for label, spec in input_specs.items():
        ds = raw_datasets[label]
        mapping = var_mapping(label, spec, available=[str(v) for v in ds.data_vars])
        _check_requested_vars(label, spec.path, ds, mapping)
        where = io_section_name("inputs", label)
        units = spec.units or {}
        if unknown := sorted(set(units) - set(mapping)):
            raise InputConversionError(
                f"{where} 'units' names {unknown}, which this section does not "
                f"load. Its nodes are {sorted(mapping)}."
            )
        for node_name, file_var in mapping.items():
            if node_name in inputs:
                raise CatenaValueError(
                    f"input node name {node_name!r} (from {where}) collides "
                    f"with an already-loaded input."
                )
            da = ds[file_var]
            if node_name in units:
                _check_convertible(da, units[node_name], node_name, where, spec.path)
            inputs[node_name] = da

    return inputs


def assert_dim_in_inputs(inputs: dict[str, Any], dim: str, section: str) -> None:
    """Raise a catena error unless at least one input has the dimension `dim`.

    `section` names the config section that asked for `dim`, for the message.
    """
    available = sorted(
        {str(d) for val in inputs.values() for d in getattr(val, "dims", ())}
    )
    if dim not in available:
        raise CatenaValueError(
            f"[{section}] dim {dim!r} is not a dimension of any input. "
            f"Input dimensions: {available}."
        )


def subset_datasets(
    datasets: dict[str, xr.Dataset], subset_spec: SubsetSpec
) -> dict[str, xr.Dataset]:
    """Slice every dataset carrying `subset_spec.dim` to that spec's range.

    The datasets are the input files as opened (`load_raw_datasets`), so `dim` is
    a dimension of the files: for a gridded input, a spatial dimension such as `y`.
    Datasets without the dimension pass through untouched, but at least one must
    have it.
    """
    dim = subset_spec.dim
    dim_size(datasets, dim, "subset")
    sl = slice(subset_spec.start, subset_spec.stop)
    return {
        label: ds.isel({dim: sl}) if dim in ds.dims else ds
        for label, ds in datasets.items()
    }


def dim_size(datasets: dict[str, xr.Dataset], dim: str, section: str) -> int:
    """Return the length of `dim`, shared by every dataset that has it.

    Raises a catena error if no dataset has `dim`, or if they disagree on its
    length: one index range would then mean a different extent in each.
    `section` names the config section that asked for `dim`, for the message.
    """
    assert_dim_in_inputs(datasets, dim, section)
    sizes = {label: ds.sizes[dim] for label, ds in datasets.items() if dim in ds.dims}
    if len(set(sizes.values())) > 1:
        detail = ", ".join(
            f"{io_section_name('inputs', label)}={n}"
            for label, n in sorted(sizes.items())
        )
        raise CatenaValueError(
            f"Inputs disagree on the size of the [{section}] dimension {dim!r}: "
            f"{detail}. Every input carrying {dim!r} must span the same domain."
        )
    return next(iter(sizes.values()))


def _check_not_stacked(label: str, ds: xr.Dataset) -> None:
    stacked = sorted(
        str(dim) for dim in ds.dims if isinstance(ds.indexes.get(dim), pd.MultiIndex)
    )
    if stacked:
        raise CatenaValueError(
            f"{io_section_name('outputs', label)} has stacked dimension(s) "
            f"{stacked}, which cannot be written to a file. Unstack them in the "
            f"node that stacked them, e.g. with `.unstack({stacked[0]!r})`."
        )


def get_outputs(
    results: dict[str, xr.DataArray],
    output_specs: dict[str, IOSpec],
) -> dict[str, xr.Dataset]:
    """Merge model results into one Dataset per output section.

    Raises a catena error if a result has a stacked (MultiIndex) dimension, which
    no supported format can store: unstack it in the node that stacked it.

    Parameters
    ----------
    results:
        Dict returned by `driver.execute()`, keyed by Hamilton node name.
    output_specs:
        Mapping from section label to `IOSpec`.
        Typically `parsed_config.output_specs`.
    """
    out: dict[str, xr.Dataset] = {}
    for label, spec in output_specs.items():
        # (Re-)assign the file variable name to each array so merging succeeds.
        arrays = [
            results[node].rename(file_var)
            for node, file_var in var_mapping(label, spec).items()
        ]
        # Explicit, so differing coordinates keep raising if xarray's defaults change.
        merged = xr.merge(arrays, compat="no_conflicts", join="outer")
        # merge copies the first array's attrs onto the Dataset (#31).
        _check_not_stacked(label, merged)
        out[label] = merged.drop_attrs(deep=False)
    return out


def save_outputs(
    output_datasets: dict[str, xr.Dataset],
    output_specs: dict[str, IOSpec],
    subset_spec: SubsetSpec | None = None,
    provenance: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Write each output section's Dataset to disk, returning where each went.

    Parameters
    ----------
    output_datasets:
        Dict returned by `get_outputs()`.
    output_specs:
        Mapping from section label to `IOSpec`.
        Typically `parsed_config.output_specs`.
    subset_spec:
        If provided, the datasets are one slice of `subset_spec.dim` and are
        written so independent processes don't collide: NetCDF outputs go to a
        uniquely-suffixed file, and Zarr outputs are region-written into a
        pre-created shared store.
    provenance:
        Optional attributes stamped onto every written dataset (e.g. the config
        text and its hash), so a store is self-describing. Ignored for the
        subset/Zarr-region path, whose store attrs are written once by
        `create-store`.

    Returns
    -------
    dict
        The path actually written for each section label. Under `[subset]` a
        NetCDF path carries the subset's suffix, so this is not always the path
        the config asked for.
    """
    written: dict[str, Path] = {}
    for label, ds in output_datasets.items():
        path = output_specs[label].path
        if provenance:
            ds = ds.assign_attrs(provenance)
        if subset_spec is None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            _save(ds, path)
            written[label] = Path(path)
            continue

        if format_for(path).needs_store:
            save_zarr_region(ds, path, subset_spec)
            written[label] = Path(path)
        else:
            part = subset_path(path, subset_spec)
            Path(part).parent.mkdir(parents=True, exist_ok=True)
            _save(ds, part)
            written[label] = Path(part)
    return written


def assert_output_paths_writable(
    output_specs: dict[str, IOSpec],
    subset_spec: SubsetSpec | None = None,
) -> None:
    """Check every configured output destination would accept a write.

    Raises (before any computation) if a destination would fail at save time: an
    unsupported file extension, a parent directory that cannot be written to or
    created, or a subset run targeting a Zarr store that has not been pre-created
    or whose chunks its range does not align to.
    A clean pass here means `save_outputs` will accept the path. Creates nothing:
    `save_outputs` makes any missing directories. Used by `catena run --dry-run`.
    """
    for label, spec in output_specs.items():
        path = Path(spec.path)
        # Raises with the full list of formats for an unknown extension.
        fmt = format_for(spec.path)

        if subset_spec is not None:
            if fmt.needs_store:
                open_region_store(spec.path, subset_spec)
                continue  # the region write targets the existing store directly

            path = subset_path(spec.path, subset_spec)

        # Missing directories are created at save time, so test the deepest that exists.
        parent = next(p for p in path.parents if p.exists())
        if not parent.is_dir():
            raise CatenaFileNotFoundError(
                f"output {label!r} parent {str(parent)!r} is not a directory "
                f"(path {spec.path!r})."
            )
        if not os.access(parent, os.W_OK):
            raise CatenaPermissionError(
                f"output {label!r} parent directory {str(parent)!r} is not writable "
                f"(path {spec.path!r})."
            )


def get_final_vars(output_specs: dict[str, IOSpec]) -> list[str]:
    """Build Hamilton node names from output specifications.

    Converts each section's variable list into the flat list of node names
    expected by `driver.execute(final_vars=...)`.

    Parameters
    ----------
    output_specs:
        Mapping from section label to `IOSpec`.  Pass the full
        `parsed_config.output_specs` for all outputs, or a subset
        (e.g. `{"monthly": parsed.output_specs["monthly"]}`) to
        request a single section's nodes.

    Returns
    -------
    list[str]
        Flat list of Hamilton node names (e.g. `["gpp_daily", ...]`).
    """
    names: list[str] = []
    seen: set[str] = set()
    for label, spec in output_specs.items():
        for node in var_mapping(label, spec):
            if node in seen:
                where = io_section_name("outputs", label)
                raise CatenaValueError(
                    f"output node name {node!r} (from {where}) is requested "
                    f"by more than one output section."
                )
            seen.add(node)
            names.append(node)
    return names
