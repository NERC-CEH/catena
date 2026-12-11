"""Configuration management: parse a TOML file into a `ParsedConfig`.

The data model itself lives in `catena.specs`; this module owns the
TOML -> spec translation: section dispatch and path resolution.
"""

import inspect
import os
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any, Self

import tomli_w

from .errors import CatenaFileExistsError, CatenaFileNotFoundError, CatenaValueError
from .importing import (
    discover_registered_modules,
    is_file_form,
    is_valid_module_path,
    registered_module,
)
from .input_checks import CHECKS
from .specs import (
    IO_SECTIONS,
    BlockingSpec,
    CacheSpec,
    CheckSpec,
    IOSpec,
    NodeSpec,
    ParsedConfig,
    RegisteredModule,
    ResampleSpec,
    SubsetSpec,
    _validate_vars,
    expand_node_entries,
    io_section_name,
)

_TABLE_KEYS = frozenset({"vars", "units"})
_INPUT_KEYS = frozenset({"path", "vars", "suffix", "units"})
_OUTPUT_KEYS = frozenset({"path", "vars", "suffix"})


def _assert_io_keys(where: str, params: dict, known: frozenset[str]) -> None:
    """Raise if an I/O section has a key catena would otherwise ignore."""
    if unknown := sorted(set(params) - known):
        raise CatenaValueError(
            f"{where} has unrecognised key(s) {unknown}. Recognised keys: "
            f"{sorted(known)}."
        )


def _validate_input_units(where: str, units: Any) -> dict[str, str]:
    """Validate an input section's `units`: a table of node names to known units."""
    from xarray_annotated.units import assert_valid_unit

    if not isinstance(units, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in units.items()
    ):
        raise CatenaValueError(
            f"{where} 'units' must be a table of node names to units, such as "
            f'units = {{ air_temperature = "degC" }}, got {units!r}.'
        )
    for node, unit in units.items():
        try:
            assert_valid_unit(unit, f"{where} units for {node!r}")
        except ValueError as exc:
            raise CatenaValueError(str(exc)) from exc
    return units


def _io_sections(kind: str, raw: Any) -> dict[str, dict]:
    """Return the raw `kind` I/O table as a `{label: params}` mapping.

    A table whose values are all tables is labelled sections (`[inputs.daily]`);
    one with no table values is the flat form (`[inputs]`), returned under the
    label `kind`.
    """
    assert kind in IO_SECTIONS
    if not isinstance(raw, dict):
        raise CatenaValueError(
            f"'{kind}' must be a table: [{kind}] for a single file, or "
            f"[{kind}.<label>] for each of several, got {raw!r}."
        )
    labelled = [key for key, value in raw.items() if isinstance(value, dict)]
    # `vars` and `units` may be tables too, so in a flat section beside a `path`
    # string they are keys, not sections with those labels.
    if isinstance(raw.get("path"), str):
        labelled = [key for key in labelled if key not in _TABLE_KEYS]
    if not labelled:
        return {kind: raw} if raw else {}
    flat = [key for key in raw if key not in labelled]
    if flat:
        raise CatenaValueError(
            f"[{kind}] mixes keys of a single section ({flat}) with labelled "
            f"sections ({[f'{kind}.{key}' for key in labelled]}). Use [{kind}] "
            f"alone for a single file, or one [{kind}.<label>] for each file."
        )
    if kind in raw:
        raise CatenaValueError(
            f"[{kind}.{kind}] uses the label '{kind}', which is reserved for "
            f"the single-section [{kind}] form. Choose another label."
        )
    return raw


# ---------------------------------------------------------------------------
# The parser: raw TOML dict -> ParsedConfig
# ---------------------------------------------------------------------------


class Config:
    """Configuration class with loading, parsing, and serialization.

    The raw TOML data is held exactly as written. Relative paths are resolved
    against `base` (the config file's directory) as the specs are built in
    `parse`, so `dumps` round-trips: it emits the relative paths you wrote.
    """

    def __init__(self, data: dict[str, Any], base: Path | None = None) -> None:
        """Initialize with a config dict, and the base its paths resolve against."""
        # `_data` is never rewritten: paths are resolved against `_base` by
        # `_resolve` as the specs are built in `parse`. Absolutising them here
        # instead would make `dumps` emit absolute paths and break round-tripping.
        self._data = data
        self._base = base

    def __str__(self) -> str:
        """Return TOML string representation."""
        return self.dumps()

    @classmethod
    def load(cls, path: str | os.PathLike) -> Self:
        """Load a TOML file; relative paths resolve against its directory."""
        path = Path(path).resolve()
        if not path.is_file():
            raise CatenaFileNotFoundError(f"There is no config file at {path}.")
        with open(path, "rb") as f:
            try:
                data = tomllib.load(f)
            except tomllib.TOMLDecodeError as exc:
                raise CatenaValueError(f"{path} is not valid TOML: {exc}") from exc
        return cls(data, base=path.parent)

    @classmethod
    def loads(cls, toml_str: str, base: str | os.PathLike | None = None) -> Self:
        """Load config from a TOML string.

        A string has no file to anchor relative paths against, so pass `base` to
        say what they resolve against. Without it, every path in the config must be
        absolute and every `_import_path` must be a dotted module name.
        """
        return cls(tomllib.loads(toml_str), base=Path(base).resolve() if base else None)

    def _resolve(self, path: str) -> str:
        """Resolve one config path against the config file's directory."""
        if self._base is None or Path(path).is_absolute():
            return path
        return str(self._base / path)

    def dump(self, path: str | os.PathLike, overwrite_ok: bool = False) -> None:
        """Write config to a TOML file."""
        toml_str = self.dumps()
        path = Path(path)
        if path.exists() and not overwrite_ok:
            raise CatenaFileExistsError(
                f"There is already a file at {path}! "
                f"Consider passing `overwrite_ok=True`."
            )
        path.write_text(toml_str)

    def dumps(self) -> str:
        """Dump config to a TOML str."""
        return tomli_w.dumps(self._data)

    def _parse_inputs(self, data: dict, input_specs: dict) -> None:
        """Handle the [inputs] or [inputs.*] sections.

        An input section may omit `vars` entirely, which binds every variable in
        the file through the section's suffix. It may not list *no* variables,
        which would bind nothing.
        """
        for label, params in _io_sections("inputs", data.pop("inputs", {})).items():
            where = io_section_name("inputs", label)
            _assert_io_keys(where, params, _INPUT_KEYS)
            if "path" not in params:
                raise CatenaValueError(
                    f"{where} is missing a 'path' key. "
                    f"Input sections must specify a file path."
                )
            vars_ = params.get("vars")
            if vars_ is not None and len(vars_) == 0:
                raise CatenaValueError(
                    f"{where} has an empty 'vars'. Either list the "
                    f"variables to load, or omit 'vars' entirely to load every "
                    f"variable in the file."
                )
            units = params.get("units")
            input_specs[label] = IOSpec(
                path=self._resolve(params["path"]),
                vars=None if vars_ is None else _validate_vars(where, vars_),
                suffix=params.get("suffix"),
                units=None if units is None else _validate_input_units(where, units),
            )

    def _parse_outputs(self, data: dict, output_specs: dict) -> None:
        """Handle the [outputs] or [outputs.*] sections."""
        for label, params in _io_sections("outputs", data.pop("outputs", {})).items():
            where = io_section_name("outputs", label)
            _assert_io_keys(where, params, _OUTPUT_KEYS)
            vars_ = params.get("vars") or []
            if not vars_:
                raise CatenaValueError(
                    f"{where} has no 'vars'. "
                    f"Output sections must list at least one variable, "
                    f"or be removed from the config."
                )
            if "path" not in params:
                raise CatenaValueError(
                    f"{where} is missing a 'path' key. "
                    f"Output sections must specify a file path."
                )
            output_specs[label] = IOSpec(
                path=self._resolve(params["path"]),
                vars=_validate_vars(where, vars_),
                suffix=params.get("suffix"),
            )

    def _parse_nodes(self, data: dict) -> list["NodeSpec"]:
        """Handle [[node]] and [[resample]] — both generate `node` module specs.

        `[[node]]` entries are fan-out-expanded (`expand_node_entries`) and built
        into `NodeSpec` objects, and each `[[resample]]` into its own
        (`ResampleSpec.node_specs`), with a single node-name-uniqueness check across the
        combined set.
        """
        specs: list[NodeSpec] = [
            NodeSpec.from_config(concrete)
            for concrete in expand_node_entries(list(data.pop("node", [])))
        ]
        for entry in data.pop("resample", []):
            specs.extend(ResampleSpec.from_config(entry).node_specs())

        seen_names: set[str] = set()
        for spec in specs:
            if spec.name in seen_names:
                raise CatenaValueError(f"Duplicate node name '{spec.name}'")
            seen_names.add(spec.name)
        return specs

    def _parse_cache(self, data: dict) -> CacheSpec | None:
        """Handle the [cache] section.

        Returns None if there is no [cache] section, or if it sets
        `enabled = false`.
        """
        entry = data.pop("cache", None)
        if entry is None:
            return None
        if not entry.get("enabled", True):
            return None
        spec = CacheSpec.from_config(entry)
        return replace(spec, path=self._resolve(spec.path))

    def _parse_blocking(self, data: dict) -> BlockingSpec | None:
        """Handle the [blocking] section.

        Returns None if there is no [blocking] section.
        """
        entry = data.pop("blocking", None)
        if entry is None:
            return None
        return BlockingSpec.from_config(entry)

    def _parse_subset(self, data: dict) -> SubsetSpec | None:
        """Handle the [subset] section.

        Returns None if there is no [subset] section.
        """
        entry = data.pop("subset", None)
        if entry is None:
            return None
        return SubsetSpec.from_config(entry)

    def _parse_checks(
        self, data: dict, input_specs: dict[str, "IOSpec"]
    ) -> list["CheckSpec"]:
        """Handle the `[validation]` table's `checks` array.

        `[validation]` groups declared expectations to validate (as opposed to
        DAG structure). For each entry in its `checks` list this validates the
        check name (against the registry), expands `["*"]` to all input labels,
        checks every named input exists, and validates arity — all at parse time.
        Remaining inline-table keys become forwarded `kwargs`, and must be ones
        the check takes.
        """
        section = data.pop("validation", {})
        unknown_keys = set(section) - {"checks"}
        if unknown_keys:
            raise CatenaValueError(
                f"[validation] has unknown key(s) {sorted(unknown_keys)}; "
                f"only 'checks' is supported"
            )
        entries = section.get("checks", [])
        specs: list[CheckSpec] = []
        for entry in entries:
            entry = dict(entry)
            if "check" not in entry:
                raise CatenaValueError(
                    f"checks entry {entry!r} is missing a 'check' key"
                )
            name = entry.pop("check")
            if name not in CHECKS:
                raise CatenaValueError(
                    f"unknown check {name!r}; known checks: {sorted(CHECKS)}"
                )
            raw_inputs = entry.pop("inputs", None)
            if not raw_inputs:
                raise CatenaValueError(
                    f"check {name!r} is missing a non-empty 'inputs' list"
                )

            if "*" in raw_inputs:
                if raw_inputs != ["*"]:
                    raise CatenaValueError(
                        f"check {name!r}: '*' must be the sole element of 'inputs', "
                        f"got {raw_inputs!r}"
                    )
                inputs = list(input_specs)
            else:
                inputs = list(raw_inputs)
                unknown = [s for s in inputs if s not in input_specs]
                if unknown:
                    raise CatenaValueError(
                        f"check {name!r} references unknown input section(s) "
                        f"{unknown}; known: {sorted(input_specs)}"
                    )

            repeated = sorted({s for s in inputs if inputs.count(s) > 1})
            if repeated:
                raise CatenaValueError(
                    f"check {name!r} names input section(s) {repeated} more than "
                    f"once; an input always agrees with itself."
                )

            arity = CHECKS[name].arity
            if arity != "variadic" and len(inputs) != arity:
                raise CatenaValueError(
                    f"check {name!r} takes exactly {arity} input(s), "
                    f"got {len(inputs)}: {inputs}"
                )

            try:
                inspect.signature(CHECKS[name].func).bind({}, **entry)
            except TypeError as exc:
                raise CatenaValueError(
                    f"check {name!r} was given the wrong keys: {exc}."
                ) from None

            specs.append(CheckSpec(check=name, inputs=inputs, kwargs=entry))
        return specs

    def _parse_external_modules(
        self,
        data: dict,
        driver_config: dict,
        registered: list[RegisteredModule],
    ) -> list[str]:
        """Handle remaining sections as external modules.

        A section names its module with an `_import_path`, or is itself the name
        of a module an installed package registered (`catena.importing`). An
        explicit `_import_path` always wins, so a config can never be silently
        redirected by something in the environment.

        Module params share one flat `driver_config` namespace (that is how Hamilton
        resolves a node's keyword-only config arguments), so `defined_by` tracks
        which section contributed each key — enough to name *both* sides of a
        collision rather than just the key.
        """
        modules: list[str] = []
        defined_by: dict[str, str] = {}
        for section_label, params in data.items():
            if not isinstance(params, dict):
                raise CatenaValueError(
                    f"Top-level key {section_label!r} is not a recognised catena "
                    f"setting, and its value ({params!r}) is not a section. Every "
                    f"unrecognised section is treated as one of your modules, so "
                    f"this must either be removed or written as a table naming a "
                    f"module."
                )
            params = dict(params)
            import_path = params.pop("_import_path", None)
            if import_path is None:
                if (found := registered_module(section_label)) is not None:
                    registered.append(found)
                    import_path = found.import_path
                else:
                    raise CatenaValueError(_no_module_for(section_label))
            elif not is_file_form(import_path) and not is_valid_module_path(
                import_path
            ):
                raise CatenaValueError(
                    f"'_import_path = {import_path!r}' in [{section_label}] is "
                    f"neither a dotted module path nor a path to a .py file."
                )
            _merge_params(section_label, params, driver_config, defined_by)
            modules.append(import_path)
        return modules

    def parse(self) -> ParsedConfig:
        """Parse config into a ParsedConfig.

        Recognised top-level keys and sections (processed directly):
        - [inputs.*]      — I/O specs; the subsection key is an inert label, or a
                            single flat [inputs] section (label "inputs")
        - [validation]    — declared expectations to validate; `checks` holds the
                            input-Dataset compatibility checks
                            (see catena.input_checks)
        - [outputs.*]     — I/O specs, as for [inputs.*]
        - [[node]]        — config-driven custom nodes (supports for_each fan-out)
        - [[resample]]    — preset desugaring to fan-out nodes
        - [cache]         — Hamilton result caching (path, recompute, disable)
        - [blocking]      — blocked execution over one dimension (block_size, dim)
        - [subset]        — a slice of one dimension (dim, start, stop)

        All other top-level sections are treated as external modules and must
        include a '_import_path = "pkg.module"' key specifying the importable
        module path. The key is stripped before merging remaining params into
        driver_config.
        """
        data = dict(self._data)
        driver_config: dict[str, Any] = {}
        input_specs: dict[str, IOSpec] = {}
        output_specs: dict[str, IOSpec] = {}
        modules: list[str] = []
        self._parse_inputs(data, input_specs)
        checks = self._parse_checks(data, input_specs)
        self._parse_outputs(data, output_specs)
        node_specs = self._parse_nodes(data)
        if node_specs:
            modules.append("node")
        cache_spec = self._parse_cache(data)
        blocking_spec = self._parse_blocking(data)
        subset_spec = self._parse_subset(data)
        registered: list[RegisteredModule] = []
        modules += self._parse_external_modules(data, driver_config, registered)
        return ParsedConfig(
            modules=modules,
            driver_config=driver_config,
            node_specs=node_specs,
            input_specs=input_specs,
            output_specs=output_specs,
            cache_spec=cache_spec,
            blocking_spec=blocking_spec,
            subset_spec=subset_spec,
            checks=checks,
            base=self._base,
            registered_modules=registered,
        )


# ---------------------------------------------------------------------------
# Module-level entry point + path/param utilities
# ---------------------------------------------------------------------------


def load_config(config_path: str | Path) -> ParsedConfig:
    """Load and parse a TOML config file."""
    return Config.load(config_path).parse()


def _merge_params(
    section: str,
    params: dict,
    driver_config: dict,
    defined_by: dict[str, str],
) -> None:
    """Merge one section's params into the shared driver_config namespace.

    Raises on a key already contributed by another section, naming both — the user
    cannot fix a collision without knowing who they are colliding with.
    """
    for key in sorted(set(params) & set(driver_config)):
        raise CatenaValueError(
            f"Parameter {key!r} is defined by both [{defined_by[key]}] and "
            f"[{section}]. Module parameters share one flat namespace, so give the "
            f"two parameters distinct names (e.g. {defined_by[key]}_{key} and "
            f"{section}_{key}) and rename the keyword argument in each module to "
            f"match."
        )
    driver_config |= params
    defined_by.update(dict.fromkeys(params, section))


def _no_module_for(section_label: str) -> str:
    """Explain a section that names no module catena can find."""
    message = (
        f"Section [{section_label}] is missing '_import_path', and no installed "
        f"package registers a module by that name."
    )
    if known := discover_registered_modules():
        listed = ", ".join(
            f"{name} (from {mod.distribution})" for name, mod in sorted(known.items())
        )
        message += f" Registered names are: {listed}."
    return message
