"""Tests for catena.build — build_driver wiring."""

import logging
import sys
import types

import numpy as np
import pytest
import xarray as xr
from hamilton import driver
from xarray_annotated import ContractError

from catena.build import build_driver, quiet_hamilton_errors
from catena.config import Config, NodeSpec
from catena.errors import CatenaValueError


class TestBuildDriverReturnType:
    def test_empty_module_list(self):
        assert isinstance(build_driver([], {}), driver.Driver)

    def test_resample_preset_builds(self):
        parsed = Config(
            {
                "resample": [
                    {"vars": ["x"], "from": "daily", "to": "weekly", "freq": "7D"}
                ]
            }
        ).parse()
        assert isinstance(
            build_driver(
                parsed.modules, parsed.driver_config, node_specs=parsed.node_specs
            ),
            driver.Driver,
        )

    def test_node_module(self):
        specs = [
            NodeSpec(
                name="y",
                inputs=["x"],
                expression="x * 2",
                import_path=None,
                function=None,
            )
        ]
        assert isinstance(build_driver(["node"], {}, node_specs=specs), driver.Driver)

    def test_allow_module_overrides_flag(self):
        specs = [
            NodeSpec(
                name="y",
                inputs=["x"],
                expression="x * 2",
                import_path=None,
                function=None,
            )
        ]
        dr = build_driver(["node"], {}, allow_module_overrides=True, node_specs=specs)
        assert isinstance(dr, driver.Driver)

    def test_importable_custom_module(self):
        """A dotted import path to a real module loads like any built-in."""
        dr = build_driver(["catena.transforms"], {})
        assert isinstance(dr, driver.Driver)


class TestBuildDriverErrors:
    def test_non_importable_custom_module_raises(self):
        with pytest.raises(ValueError, match="Could not import"):
            build_driver(["does_not_exist_pkg.module"], {})

    def test_node_module_without_specs_raises(self):
        with pytest.raises(ValueError, match="no node_specs"):
            build_driver(["node"], {})


class TestRedefinedFunctions:
    def test_a_node_named_like_a_module_function_is_refused(self):
        spec = NodeSpec(
            name="resample",
            inputs=["a"],
            expression="a",
            import_path=None,
            function=None,
        )
        with pytest.raises(
            CatenaValueError,
            match=r"'resample' is defined by \[\[node\]\] / \[\[resample\]\] "
            r"and 'catena.transforms'",
        ):
            build_driver(["node", "catena.transforms"], {}, node_specs=[spec])

    def test_overrides_allow_it(self):
        spec = NodeSpec(
            name="resample",
            inputs=["a"],
            expression="a",
            import_path=None,
            function=None,
        )
        build_driver(
            ["catena.transforms", "node"],
            {},
            node_specs=[spec],
            allow_module_overrides=True,
        )


class TestBuildDriverDoesNotMutateConfig:
    """build_driver must not write Hamilton's power-user flag into the caller's dict."""

    def test_build_driver_does_not_mutate_config(self):
        config = {"threshold": 0.5}
        pristine = dict(config)
        build_driver([], config)
        assert config == pristine


class TestBuildDriverDAGStructure:
    """Verify that the built driver exposes expected DAG nodes."""

    def test_node_driver_exposes_generated_node(self):
        specs = [
            NodeSpec(
                name="my_var",
                inputs=["a", "b"],
                expression="a + b",
                import_path=None,
                function=None,
            )
        ]
        dr = build_driver(["node"], {}, node_specs=specs)
        available = {v.name for v in dr.list_available_variables()}
        assert "my_var" in available


class TestBuildDriverFromConfig:
    def test_resolves_a_relative_module_against_the_config(self, tmp_path):
        """`base` is passed through, which a hand-written `build_driver` call omits."""
        from catena import build_driver_from_config
        from catena.config import load_config

        (tmp_path / "nodes.py").write_text("def one() -> int:\n    return 1\n")
        config = tmp_path / "config.toml"
        config.write_text('[model]\n_import_path = "nodes.py"\n')
        dr = build_driver_from_config(load_config(config))
        assert dr.execute(["one"]) == {"one": 1}


class TestExactAlignment:
    """Nodes run under `arithmetic_join="exact"`, so a coordinate mismatch raises."""

    @pytest.fixture
    def dr(self):
        spec = NodeSpec(
            name="total",
            inputs=["a", "b"],
            expression="a + b",
            import_path=None,
            function=None,
        )
        return build_driver(["node"], {}, node_specs=[spec])

    @staticmethod
    def _arrays(offset: float):
        a = xr.DataArray(np.ones(3), dims="y", coords={"y": [0.0, 1.0, 2.0]})
        return {"a": a, "b": a.assign_coords(y=a.y + offset)}

    def test_mismatched_coordinates_raise(self, dr):
        with pytest.raises(
            CatenaValueError, match=r"'total'.*AlignmentError.*'y'"
        ) as e:
            dr.execute(["total"], inputs=self._arrays(1e-9))
        assert isinstance(e.value.__cause__, xr.AlignmentError)

    def test_matching_coordinates_run(self, dr):
        result = dr.execute(["total"], inputs=self._arrays(0.0))
        assert result["total"].sizes == {"y": 3}

    def test_broadcasting_a_new_dimension_is_unaffected(self, dr):
        inputs = self._arrays(0.0)
        inputs["b"] = xr.DataArray(np.ones(2), dims="time")
        assert dr.execute(["total"], inputs=inputs)["total"].sizes == {
            "y": 3,
            "time": 2,
        }

    def test_option_is_restored_after_a_failed_run(self, dr):
        before = xr.get_options()["arithmetic_join"]
        with pytest.raises(CatenaValueError):
            dr.execute(["total"], inputs=self._arrays(1e-9))
        assert xr.get_options()["arithmetic_join"] == before


class TestQuietHamiltonErrors:
    """Hamilton's logs of a failed node, with and without `quiet_hamilton_errors`."""

    @staticmethod
    def _unquiet():
        for name in ("hamilton.driver", "hamilton.execution.graph_functions"):
            logger = logging.getLogger(name)
            for f in list(logger.filters):
                logger.removeFilter(f)

    @pytest.fixture(autouse=True)
    def loud(self):
        """Start and end each test with Hamilton's own logging, whatever ran before."""
        self._unquiet()
        yield
        self._unquiet()

    @pytest.fixture
    def quiet(self, loud):
        quiet_hamilton_errors()

    @staticmethod
    def _failing(exc: Exception, monkeypatch) -> driver.Driver:
        module = types.ModuleType("quiet_hamilton_nodes")
        monkeypatch.setitem(sys.modules, module.__name__, module)

        def broken() -> xr.DataArray:
            raise exc

        broken.__module__ = module.__name__
        module.broken = broken  # type: ignore[attr-defined]
        return driver.Builder().with_modules(module).build()

    def _logged(self, caplog, monkeypatch, exc: Exception) -> str:
        with caplog.at_level(logging.ERROR), pytest.raises(type(exc)):
            self._failing(exc, monkeypatch).execute(["broken"])
        return caplog.text

    def test_hamilton_reports_by_default(self, caplog, monkeypatch):
        text = self._logged(caplog, monkeypatch, ContractError("bad data"))
        assert "Need help with Hamilton?" in text
        assert "encountered an error" in text

    def test_a_contract_error_is_left_to_the_caller(self, caplog, monkeypatch, quiet):
        assert self._logged(caplog, monkeypatch, ContractError("bad data")) == ""

    def test_a_bug_keeps_the_failing_node(self, caplog, monkeypatch, quiet):
        text = self._logged(caplog, monkeypatch, TypeError("a bug"))
        assert "encountered an error" in text
        assert "Need help with Hamilton?" not in text


class TestQuantifiedResults:
    """A node result holding a pint quantity is refused, naming the node."""

    _MODULE = """\
import dataclasses
from typing import Any
import dask.array
import xarray as xr
import xarray_annotated as xra

def _q(a):
    return xra.units.quantify(a)

@dataclasses.dataclass(frozen=True)
class Pair:
    p: object
    n: int

def as_array(a: xr.DataArray) -> Any:
    return _q(a)

def as_list(a: xr.DataArray) -> Any:
    return [a, _q(a)]

def as_tuple(a: xr.DataArray) -> Any:
    return (_q(a),)

def as_dict(a: xr.DataArray) -> Any:
    return {"p": _q(a), "n": 1}

def as_dataclass(a: xr.DataArray) -> Any:
    return Pair(_q(a), 1)

def as_dataset(a: xr.DataArray) -> Any:
    return xr.Dataset({"p": _q(a)})

def as_quantity(a: xr.DataArray) -> Any:
    return xra.units.get_registry().Quantity(1.0, "Pa")

def as_coord(a: xr.DataArray) -> Any:
    return a.assign_coords(w=("x", _q(a).data))

def in_dask_chunks(a: xr.DataArray) -> Any:
    reg = xra.units.get_registry()
    data = dask.array.from_array(a.values, chunks=1).map_blocks(
        lambda c: reg.Quantity(c, "Pa")
    )
    return a.copy(data=data)

def plain(a: xr.DataArray) -> Any:
    return xra.units.dequantify(_q(a) * 2)

def plain_list(a: xr.DataArray) -> Any:
    return [a, a]
"""

    @pytest.fixture
    def run(self, tmp_path):
        (tmp_path / "quantified_nodes.py").write_text(self._MODULE)
        dr = build_driver(["quantified_nodes.py"], {}, base=tmp_path)
        a = xr.DataArray([100.0, 200.0], dims="x", attrs={"units": "Pa"})
        return lambda name: dr.execute([name], inputs={"a": a})[name]

    @pytest.mark.parametrize(
        "name",
        [
            "as_array",
            "as_list",
            "as_tuple",
            "as_dict",
            "as_dataclass",
            "as_dataset",
            "as_quantity",
            "as_coord",
            "in_dask_chunks",
        ],
    )
    def test_refused(self, run, name):
        with pytest.raises(CatenaValueError, match=f"'{name}' returned a pint"):
            run(name)

    @pytest.mark.parametrize("name", ["plain", "plain_list"])
    def test_plain_results_pass(self, run, name):
        run(name)

    def _node(self, expression):
        spec = NodeSpec(
            name="f",
            inputs=["a"],
            expression=expression,
            import_path=None,
            function=None,
        )
        dr = build_driver(["node"], {}, node_specs=[spec])
        a = xr.DataArray([100.0], attrs={"units": "Pa"})
        return dr.execute(["f"], inputs={"a": a})["f"]

    def test_a_node_array_is_dequantified_for_it(self):
        out = self._node("xra.units.quantify(a)")
        assert isinstance(out.data, np.ndarray)

    def test_a_node_record_is_refused(self):
        with pytest.raises(CatenaValueError, match="'f' returned a pint"):
            self._node("{'p': xra.units.quantify(a)}")
