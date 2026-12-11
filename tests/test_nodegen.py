"""Tests for catena.nodegen — runtime-generated Hamilton modules."""

import inspect
import sys
import types

import numpy as np
import pytest
import xarray as xr
import xarray_annotated as xra

from catena import nodegen
from catena.config import NodeSpec
from catena.errors import CatenaValueError
from catena.nodegen import _build_fn_code, _node_namespace, make_node_module
from catena.specs import RESERVED_NODE_NAMES


def test_reserved_names_match_generated_namespace():
    # The parser rejects node names in RESERVED_NODE_NAMES; that set is only
    # correct if it is exactly what the generated module's namespace binds.
    assert set(_node_namespace()) == RESERVED_NODE_NAMES


def _expr_spec(name, inputs, expression, units=None, overwrite_units=False):
    return NodeSpec(
        name=name,
        inputs=list(inputs),
        expression=expression,
        import_path=None,
        function=None,
        units=units,
        overwrite_units=overwrite_units,
    )


def _fn_spec(name, inputs, import_path, function):
    return NodeSpec(
        name=name,
        inputs=list(inputs),
        expression=None,
        import_path=import_path,
        function=function,
    )


def test_wrappers_copy_annotations():
    # From 3.14 `functools.wraps` alone drops the return hint Hamilton needs, so
    # every wrapper goes through `nodegen._wraps`; CI on 3.12 and 3.13 cannot see it.
    source = inspect.getsource(nodegen)
    assert source.count("functools.wraps(") == 1, (
        "wrap with _wraps(fn), not functools.wraps(fn)"
    )
    # An expression with units goes through every wrapper.
    fn = make_node_module([_expr_spec("f", ["a"], "a", units="K")]).f
    assert "return" in fn.__annotations__


class TestBuildFnCode:
    """_build_fn_code produces valid Python source for both spec types."""

    def test_expression_def_signature(self):
        code = _build_fn_code(_expr_spec("my_sum", ["a", "b"], "a + b"))
        assert "def my_sum(" in code

    def test_expression_parameters_typed_any(self):
        code = _build_fn_code(_expr_spec("f", ["x", "y"], "x"))
        assert "x: Any" in code
        assert "y: Any" in code

    def test_expression_return_line(self):
        code = _build_fn_code(_expr_spec("f", ["a"], "a * 2"))
        assert "return a * 2" in code

    def test_expression_bare_def_has_no_return_annotation(self):
        # The contract is attached later by make_node_module, not baked into source.
        code = _build_fn_code(_expr_spec("f", [], "0"))
        assert "->" not in code

    def test_function_spec_contains_import_module_call(self):
        code = _build_fn_code(_fn_spec("result", ["x"], "math", "sqrt"))
        assert "import_module" in code

    def test_function_spec_contains_module_path(self):
        code = _build_fn_code(_fn_spec("result", ["x"], "some.pkg", "fn"))
        assert "'some.pkg'" in code

    def test_function_spec_contains_function_name(self):
        code = _build_fn_code(_fn_spec("result", ["x"], "math", "my_func"))
        assert "'my_func'" in code

    def test_function_spec_passes_kwargs(self):
        code = _build_fn_code(_fn_spec("result", ["a", "b"], "mod", "fn"))
        assert "a=a" in code
        assert "b=b" in code


class TestMakeNodeModule:
    """make_node_module creates a Hamilton-compatible module at runtime."""

    def test_returns_module_type(self):
        mod = make_node_module([_expr_spec("f", [], "None")])
        assert isinstance(mod, types.ModuleType)

    def test_module_registered_in_sys_modules(self):
        mod = make_node_module([_expr_spec("sentinel_fn", [], "'ok'")])
        assert mod.__name__ in sys.modules

    def test_repeated_builds_do_not_accumulate_modules(self):
        # A random per-build name leaked one sys.modules entry per build, which is
        # unbounded in a long-lived process (a calibration loop, a test session).
        specs = [_expr_spec("acc_probe", ["a"], "a * 2")]
        before = {n for n in sys.modules if n.startswith("catena_node_generated")}
        for _ in range(5):
            make_node_module(specs)
        after = {n for n in sys.modules if n.startswith("catena_node_generated")}
        assert len(after - before) <= 1

    def test_different_specs_get_different_modules(self):
        a = make_node_module([_expr_spec("x", ["a"], "a")])
        b = make_node_module([_expr_spec("x", ["a"], "a * 2")])
        assert a.__name__ != b.__name__

    def test_same_specs_get_the_same_module_name(self):
        a = make_node_module([_expr_spec("y", ["a"], "a")])
        b = make_node_module([_expr_spec("y", ["a"], "a")])
        assert a.__name__ == b.__name__

    def test_expression_function_is_callable(self):
        mod = make_node_module([_expr_spec("add", ["a", "b"], "a + b")])
        assert callable(mod.add)

    def test_expression_function_evaluates_correctly(self):
        mod = make_node_module([_expr_spec("add", ["a", "b"], "a + b")])
        assert mod.add(3, 4) == 7

    def test_function_spec_dispatches_to_callable(self):
        # dict(x=42) → {"x": 42}; builtins.dict accepts arbitrary kwargs
        mod = make_node_module([_fn_spec("make_dict", ["x"], "builtins", "dict")])
        assert mod.make_dict(42) == {"x": 42}

    def test_missing_function_is_rejected_when_the_module_is_built(self):
        spec = _fn_spec("root", ["x"], "math", "sqroot")
        with pytest.raises(CatenaValueError, match=r"'root'.*no attribute 'sqroot'"):
            make_node_module([spec])

    def test_non_callable_function_is_rejected_when_the_module_is_built(self):
        spec = _fn_spec("pi", [], "math", "pi")
        with pytest.raises(CatenaValueError, match=r"'pi'.*not callable"):
            make_node_module([spec])

    def test_missing_module_is_rejected_when_the_module_is_built(self):
        spec = _fn_spec("root", ["x"], "no_such_module_xyz", "sqrt")
        with pytest.raises(CatenaValueError, match="no_such_module_xyz"):
            make_node_module([spec])

    def test_function_module_attr_set(self):
        mod = make_node_module([_expr_spec("g", [], "42")])
        assert mod.g.__module__ == mod.__name__

    def test_multiple_specs_attach_all_functions(self):
        specs = [
            _expr_spec("double", ["x"], "x * 2"),
            _expr_spec("negate", ["x"], "-x"),
        ]
        mod = make_node_module(specs)
        assert mod.double(5) == 10
        assert mod.negate(5) == -5

    def test_empty_spec_list_creates_empty_module(self):
        mod = make_node_module([])
        assert isinstance(mod, types.ModuleType)
        # No function attrs expected
        public_attrs = [a for a in dir(mod) if not a.startswith("_")]
        assert len(public_attrs) == 0


class TestNodeUnits:
    """A declared `units` makes the node a typed producer, checked when it runs."""

    def test_no_units_declares_nothing(self):
        mod = make_node_module([_expr_spec("f", ["a"], "a")])
        # A bare DataArray return and no declared unit.
        assert mod.f.__annotations__["return"] is xr.DataArray
        _, out = xra.declarations_from_signature(mod.f)
        assert out is None

    def test_declared_units_reachable_for_static_check(self):
        mod = make_node_module([_expr_spec("ratio", ["a", "b"], "a / b", units="1")])
        _, out = xra.declarations_from_signature(mod.ratio)
        assert out == xra.Declared(unit=xra.Unit("1"))

    def test_output_already_in_the_declared_unit_passes(self):
        mod = make_node_module([_expr_spec("f", ["a"], "a", units="g m-2 d-1")])
        with xra.enabled(True):
            out = mod.f(xr.DataArray([1.0], attrs={"units": "g m-2 d-1"}))
        assert out.attrs["units"] == "g m-2 d-1"

    @pytest.mark.parametrize("on", [True, False])
    def test_output_with_no_unit_is_stamped(self, on):
        mod = make_node_module([_expr_spec("f", ["a"], "a", units="t ha-1")])
        with xra.enabled(on):
            out = mod.f(xr.DataArray([1.0]))
        assert out.attrs["units"] == "t ha-1"

    def test_output_whose_inputs_disagree_is_stamped(self):
        mod = make_node_module([_expr_spec("f", ["a", "b"], "a / b", units="mm d-1")])
        with xra.enabled(True):
            out = mod.f(
                xr.DataArray([2.0], attrs={"units": "mm"}),
                xr.DataArray([1.0], attrs={"units": "d"}),
            )
        assert out.attrs["units"] == "mm d-1"

    def test_output_with_a_stale_unit_raises(self):
        mod = make_node_module([_expr_spec("f", ["a"], "a * 0.01", units="hPa")])
        with (
            xra.enabled(True),
            pytest.raises(xra.units.UnitError, match="differs from declared"),
        ):
            mod.f(xr.DataArray([1.0], attrs={"units": "Pa"}))

    def test_overwrite_units_replaces_a_stale_unit(self):
        spec = _expr_spec("f", ["a"], "a * 7.0", units="g m-2", overwrite_units=True)
        mod = make_node_module([spec])
        with xra.enabled(True):
            out = mod.f(xr.DataArray([1.0], attrs={"units": "g m-2 d-1"}))
        assert out.attrs["units"] == "g m-2"

    def test_node_declaring_nothing_is_not_stamped(self):
        mod = make_node_module([_expr_spec("f", ["a"], "a")])
        with xra.enabled(True):
            out = mod.f(xr.DataArray([1.0]))
        assert "units" not in out.attrs

    @pytest.mark.parametrize("units", [None, "hPa"])
    def test_a_quantified_result_leaves_the_node_plain(self, units):
        expression = "xra.units.convert(xra.units.quantify(a), 'hPa')"
        mod = make_node_module([_expr_spec("f", ["a"], expression, units=units)])
        with xra.enabled(True):
            out = mod.f(xr.DataArray([100.0], attrs={"units": "Pa"}))
        assert isinstance(out.data, np.ndarray)
        assert out.attrs["units"] in {"hPa", "hectopascal"}
        assert out.values.tolist() == [1.0]

    def test_a_quantified_result_is_checked_before_it_is_made_plain(self):
        expression = "xra.units.quantify(a)"
        mod = make_node_module([_expr_spec("f", ["a"], expression, units="hPa")])
        with xra.enabled(True), pytest.raises(xra.ContractError, match="'Pa'"):
            mod.f(xr.DataArray([100.0], attrs={"units": "Pa"}))

    def test_pint_relates_kinds_of_quantity_without_overwriting(self):
        # The density example in docs/guides/nodes/resampling-and-units.md.
        expression = (
            "xra.units.convert(xra.units.quantify(tp)"
            " / xra.units.get_registry()('1000 kg m-3'), 'mm d-1')"
        )
        mod = make_node_module([_expr_spec("f", ["tp"], expression, units="mm d-1")])
        with xra.enabled(True):
            out = mod.f(xr.DataArray([1e-5], attrs={"units": "kg m-2 s-1"}))
        assert isinstance(out.data, np.ndarray)
        assert out.values.tolist() == pytest.approx([0.864])

    def test_pint_refuses_a_forgotten_density(self):
        expression = "xra.units.convert(xra.units.quantify(tp), 'mm d-1')"
        mod = make_node_module([_expr_spec("f", ["tp"], expression, units="mm d-1")])
        with (
            xra.enabled(True),
            pytest.raises((TypeError, ValueError), match="millimeter / day"),
        ):
            mod.f(xr.DataArray([1e-5], attrs={"units": "kg m-2 s-1"}))

    def test_expression_states_a_changed_unit(self):
        expression = "(a * 0.01).assign_attrs(units='hPa')"
        mod = make_node_module([_expr_spec("f", ["a"], expression, units="hPa")])
        with xra.enabled(True):
            out = mod.f(xr.DataArray([100.0], attrs={"units": "Pa"}))
        assert out.attrs["units"] == "hPa"

    def test_expression_can_convert_with_xra(self):
        expression = "xra.units.convert(a, 'hPa')"
        mod = make_node_module([_expr_spec("f", ["a"], expression, units="hPa")])
        with xra.enabled(True):
            out = mod.f(xr.DataArray([100.0], attrs={"units": "Pa"}))
        assert out.attrs["units"] == "hPa"
        assert out.item() == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("extra", "match"),
        [
            ({"overwrite_units": "yes", "units": "mm"}, "true or false"),
            ({"overwrite_units": True}, "needs a declared 'units'"),
        ],
    )
    def test_invalid_overwrite_units_is_refused(self, extra, match):
        entry = {"name": "f", "inputs": ["a"], "expression": "a", **extra}
        with pytest.raises(CatenaValueError, match=match):
            NodeSpec.from_config(entry)

    def test_overwrite_units_is_read_from_config(self):
        entry = {"name": "f", "inputs": ["a"], "expression": "a", "units": "mm"}
        assert not NodeSpec.from_config(entry).overwrite_units
        spec = NodeSpec.from_config({**entry, "overwrite_units": True})
        assert spec.overwrite_units

    def test_xra_is_refused_as_a_node_name(self):
        with pytest.raises(ValueError, match="reserved"):
            NodeSpec.from_config({"name": "xra", "inputs": [], "expression": "0"})


def test_expression_syntax_error_names_the_node():
    spec = NodeSpec.from_config({"name": "bad", "inputs": ["t"], "expression": "t +"})
    with pytest.raises(CatenaValueError, match=r"\[\[node\]\] 'bad' expression 't \+'"):
        make_node_module([spec])


class TestExpressionErrors:
    """An exception from a `[[node]]` expression names the node and expression."""

    def test_names_the_node_and_chains_the_cause(self):
        mod = make_node_module([_expr_spec("f", ["a"], "a / 0 + undefined_name")])
        with pytest.raises(CatenaValueError, match=r"^\[\[node\]\] 'f': .*NameError"):
            mod.f(xr.DataArray([1.0]))

    def test_a_contract_error_is_left_alone(self):
        expression = "xra.units.check_units(a, 'Pa', 'a')"
        mod = make_node_module([_expr_spec("f", ["a"], expression)])
        with xra.enabled(True), pytest.raises(xra.ContractError):
            mod.f(xr.DataArray([1.0], attrs={"units": "K"}))

    def test_a_function_node_keeps_its_exception(self, tmp_path):
        (tmp_path / "broken.py").write_text("def broken(a):\n    return 1 / 0\n")
        spec = _fn_spec("f", ["a"], "broken.py", "broken")
        mod = make_node_module([spec], base=tmp_path)
        with pytest.raises(ZeroDivisionError):
            mod.f(xr.DataArray([1.0]))
