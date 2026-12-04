"""Tests for `catena.build_graph` and the styling it applies.

The heavy post-processing (`separate_config_inputs`, `relabel_with_units`,
`color_edges_by_frequency`) pattern-matches Hamilton's rendered Graphviz body,
so most of these are canaries: if Hamilton changes how it renders, the patterns
stop matching and every feature **silently degrades to a no-op**. Testing them
against `build_graph` rather than through the CLI keeps them pointed at the
library, where the behaviour lives.
"""

import re
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import xarray as xr
import xarray_annotated as xra
from dotdoc import graph_html
from dotdoc.hamilton import compose_styles

from catena import build_graph
from catena.build import build_driver, build_driver_from_config
from catena.config import load_config
from catena.errors import CatenaValueError
from catena.graph import (
    ContractFaultWarning,
    GraphStyle,
    _import_function,
    _node_maps,
    assign_freq_colors,
    color_edges_by_frequency,
    make_style_function,
    relabel_with_units,
    separate_config_inputs,
)
from catena.graph_style import (
    DEFAULT_PALETTE,
    FREQ_COLOR_CYCLE,
    GraphvizSpec,
    load_graphviz_spec,
)
from catena.pipeline import prepare_config

requires_dot = pytest.mark.skipif(
    not shutil.which("dot"), reason="graphviz not installed"
)


class TestBuildGraph:
    """`build_graph` returns the styled Digraph; nothing is written to disk."""

    @requires_dot
    def test_returns_a_digraph_without_writing(self, config_toml, tmp_path):
        digraph = build_graph(config_toml)
        assert digraph.source
        assert not list(tmp_path.glob("*.dot"))

    @requires_dot
    def test_accepts_a_parsed_config(self, config_toml):
        """A caller may parse, adjust the spec, then visualise it in memory."""
        digraph = build_graph(load_config(config_toml))
        assert "mean_temperature_weekly" in digraph.source

    @requires_dot
    def test_style_file_pins_a_frequency_colour(self, config_toml, tmp_path):
        style = tmp_path / "style.toml"
        # The config's node declares freq = "7D"; pinning it overrides the cycle.
        style.write_text('[palette]\n"7D" = "#123456"\n')
        assert "#123456" in build_graph(config_toml, style=style).source


class TestGraphvizBodySurgery:
    """Canaries for the post-processing that rewrites Hamilton's rendered body.

    These assert the surgery actually applied, so a rendering change upstream
    fails loudly here instead of quietly producing a plain graph.
    """

    @pytest.fixture
    def dot_source(self, config_toml):
        return build_graph(config_toml).source

    @requires_dot
    def test_dot_contains_declared_units(self, dot_source):
        # The declared unit replaced the DataArray type ...
        assert "<i>degC</i>" in dot_source
        # ... and no node with a declared unit still shows the type it replaced.
        for line in dot_source.splitlines():
            if line.strip().startswith("mean_temperature_weekly "):
                assert "DataArray" not in line


class TestFreqColorAssignment:
    """Colours are assigned to declared frequencies from a cycle, not a fixed table."""

    def test_distinct_freqs_get_distinct_colours(self):
        colors = assign_freq_colors(
            {"a": "7D", "b": "1ME", "c": "7D"}, dict(DEFAULT_PALETTE)
        )
        assert set(colors) == {"7D", "1ME"}
        assert colors["7D"] != colors["1ME"]

    def test_colours_come_from_the_cycle_in_first_seen_order(self):
        colors = assign_freq_colors({"a": "1ME", "b": "7D"}, dict(DEFAULT_PALETTE))
        assert colors["1ME"] == FREQ_COLOR_CYCLE[0]
        assert colors["7D"] == FREQ_COLOR_CYCLE[1]

    def test_palette_entry_pins_a_frequency(self):
        colors = assign_freq_colors({"a": "7D"}, {**DEFAULT_PALETTE, "7D": "#123456"})
        assert colors["7D"] == "#123456"

    def test_no_frequencies_no_colours(self):
        assert assign_freq_colors({}, dict(DEFAULT_PALETTE)) == {}


class TestCustomStyleFunction:
    def _mock_node(self, tags=None, type_=None, name=""):
        node = MagicMock()
        node.tags = tags or {}
        node.type = type_ or object
        node.name = name
        return node

    def _style(
        self,
        output_vars: "set[str] | frozenset[str]" = frozenset(),
        freq_map: "dict[str, str] | None" = None,
    ):
        freq_map = freq_map if freq_map is not None else {}
        colors = assign_freq_colors(freq_map, dict(DEFAULT_PALETTE))
        return (
            make_style_function(GraphvizSpec(), set(output_vars), freq_map, colors),
            colors,
        )

    def test_declared_freq_node_coloured_and_labelled(self):
        # The fill comes from the node's *declared* frequency, not its name.
        node = self._mock_node(type_=xr.DataArray, name="gpp_smoothed")
        style_fn, colors = self._style(freq_map={"gpp_smoothed": "7D"})
        style, _, label = style_fn(node=node, node_class="default")
        assert style["fillcolor"] == colors["7D"]
        assert label == "7D"

    def test_output_node_gets_highlight_border(self):
        node = self._mock_node(type_=xr.DataArray, name="gpp_monthly")
        style_fn, colors = self._style({"gpp_monthly"}, freq_map={"gpp_monthly": "1ME"})
        style, _, label = style_fn(node=node, node_class="default")
        assert style["color"] == DEFAULT_PALETTE["output"]
        assert "penwidth" in style
        # frequency fill is retained alongside the output border
        assert style["fillcolor"] == colors["1ME"]
        assert label == "output"

    def test_node_without_a_declared_freq_has_empty_style(self):
        # A name suffix alone means nothing now — only declarations count.
        node = self._mock_node(type_=xr.DataArray, name="gpp_daily")
        style_fn, _ = self._style()
        style, _, label = style_fn(node=node, node_class="default")
        assert style == {}
        assert label is None


class TestGraphPostProcessing:
    def test_relabel_replaces_type_with_unit(self):
        digraph = SimpleNamespace(
            body=[
                "\tgpp_weekly [label=<<b>gpp_weekly</b><br /><br /><i>DataArray</i>>]\n",
                "\tlatitude [label=<<b>latitude</b><br /><br /><i>DataArray</i>>]\n",
            ]
        )
        relabel_with_units(digraph, {"gpp_weekly": "g m-2 d-1"})  # type: ignore[arg-type]
        assert "<i>g m-2 d-1</i>" in digraph.body[0]
        # nodes without a declared unit keep their original type
        assert "<i>DataArray</i>" in digraph.body[1]

    def test_relabel_input_table_rows(self):
        row = "<tr><td>temperature_daily</td><td>DataArray</td></tr>"
        other = "<tr><td>latitude</td><td>DataArray</td></tr>"
        digraph = SimpleNamespace(
            body=[f'\t_inputs [label=<<table border="0">{row}{other}</table>>]\n']
        )
        relabel_with_units(digraph, {"temperature_daily": "degC"})  # type: ignore[arg-type]
        assert "<td>temperature_daily</td><td>degC</td>" in digraph.body[0]
        # rows for inputs without a declared unit are untouched
        assert "<td>latitude</td><td>DataArray</td>" in digraph.body[0]

    def test_relabel_input_row_of_a_widened_type(self):
        """An untyped second consumer makes Hamilton render an input as `Any`."""
        row = "<tr><td>precipitation</td><td>Any</td></tr>"
        other = "<tr><td>scale</td><td>Any</td></tr>"
        digraph = SimpleNamespace(
            body=[f'\t_inputs [label=<<table border="0">{row}{other}</table>>]\n']
        )
        relabel_with_units(digraph, {"precipitation": "mm"})  # type: ignore[arg-type]
        assert "<td>precipitation</td><td>mm</td>" in digraph.body[0]
        assert "<td>scale</td><td>Any</td>" in digraph.body[0]

    @requires_dot
    def test_input_with_an_untyped_consumer_shows_its_unit(self, tmp_path):
        (tmp_path / "typed.py").write_text(
            "from typing import Annotated\n\n"
            "import xarray as xr\n"
            "import xarray_annotated as xra\n\n\n"
            "@xra.check_annotations\n"
            "def wet(precipitation: Annotated[xr.DataArray, xra.Unit('mm')]) -> xr.DataArray:\n"
            "    return precipitation\n"
        )
        config = tmp_path / "config.toml"
        config.write_text(
            """\
[typed]
_import_path = "typed.py"

[[node]]
name = "doubled"
inputs = ["precipitation"]
expression = "precipitation * 2"
"""
        )
        source = build_graph(config).source
        assert "<td>precipitation</td><td>mm</td>" in source

    def test_color_edges_by_source_frequency(self):
        digraph = SimpleNamespace(
            body=[
                "\ttemperature_weekly -> gpp_weekly\n",
                "\tlatitude -> gpp_weekly\n",
            ]
        )
        color_edges_by_frequency(
            digraph,  # type: ignore[arg-type]
            {"temperature_weekly": "7D"},
            {"7D": "#8da0cb"},
        )
        assert 'color="#8da0cb"' in digraph.body[0]
        # edges from unknown-frequency sources are untouched
        assert "color=" not in digraph.body[1]


class TestConfigInputs:
    """A node's config inputs get a table of their own, apart from its data."""

    @pytest.fixture
    def config_source(self, tmp_path) -> str:
        (tmp_path / "scaling.py").write_text(
            "import xarray as xr\n\n\n"
            "def scaled(\n"
            "    precipitation: xr.DataArray, *, factor: float = 2.0, mode: str = 'a'\n"
            ") -> xr.DataArray:\n"
            "    return precipitation * factor\n\n\n"
            "def flagged(scaled: xr.DataArray, *, strict: bool = False) -> xr.DataArray:\n"
            "    return scaled\n"
        )
        config = tmp_path / "config.toml"
        config.write_text('[scaling]\n_import_path = "scaling.py"\nfactor = 3.0\n')
        return build_graph(config).source

    @staticmethod
    def _line(source: str, node_id: str) -> str:
        return next(
            line
            for line in source.splitlines()
            if line.strip().startswith(f"{node_id} [")
        )

    @requires_dot
    def test_config_leaves_the_input_table(self, config_source):
        inputs = self._line(config_source, "_scaled_inputs")
        assert "<td>precipitation</td>" in inputs
        assert "factor" not in inputs
        assert "mode" not in inputs

    @requires_dot
    def test_config_table_shows_values(self, config_source):
        config = self._line(config_source, "_scaled_config")
        assert "shape=note" in config
        # set in the config, else the signature default
        assert "<td>factor</td><td>3.0</td>" in config
        assert "<td>mode</td><td>&quot;a&quot;</td>" in config
        assert "_scaled_config -> scaled" in config_source

    @requires_dot
    def test_input_table_of_only_config_is_removed(self, config_source):
        assert "_flagged_inputs" not in config_source
        assert "<td>strict</td><td>false</td>" in self._line(
            config_source, "_flagged_config"
        )

    @requires_dot
    def test_floating_config_box_is_dropped_once_tabled(self, config_source):
        assert not any(
            line.strip().startswith("factor [") for line in config_source.splitlines()
        )

    @requires_dot
    def test_catena_own_hamilton_setting_is_not_drawn(self, config_source):
        assert "hamilton.enable_power_user_mode" not in config_source

    @requires_dot
    def test_legend_has_a_config_entry(self, config_source):
        legend = config_source.split("cluster__legend", 1)[1]
        assert "config [" in legend

    def test_no_config_inputs_leaves_the_body_alone(self):
        body = [
            '\t_f_inputs [label=<<table border="0"><tr><td>x</td><td>1</td></tr></table>>]\n'
        ]
        digraph = SimpleNamespace(body=list(body))
        separate_config_inputs(digraph, {})  # type: ignore[arg-type]
        assert digraph.body == body


_VIEWS_MODULE = """\
from typing import Annotated

import xarray as xr
from xarray_annotated import Freq, Unit

DailyK = Annotated[xr.DataArray, Unit("K"), Freq("D")]
DailyC = Annotated[xr.DataArray, Unit("degC"), Freq("D")]
Rain = Annotated[xr.DataArray, Unit("mm"), Freq("D")]


def daily_a(temperature: DailyK, precipitation: Rain, *, offset: float = 0.0) -> DailyC:
    return temperature - 273.15 + offset


def daily_b(temperature: DailyK, precipitation: Rain, *, offset: float = 0.0) -> DailyC:
    return temperature - 273.15 + offset


def combine(daily_a: DailyC) -> Annotated[xr.DataArray, Unit("degC")]:
    return daily_a


def weekly(
    combine: Annotated[xr.DataArray, Unit("degC")],
) -> Annotated[xr.DataArray, Unit("degC"), Freq("7D")]:
    return combine.resample(time="7D").mean()


def unrelated(precipitation: Rain) -> Rain:
    return precipitation
"""


def _styled(dr, view: str, *args, outputs=(), **kwargs):
    """Draw `view` with catena's styling."""
    style = GraphStyle.from_driver(dr, outputs=outputs)
    return style.apply(getattr(dr, view)(*args, **style.hamilton_kwargs(), **kwargs))


def _node_line(source: str, node_id: str) -> str:
    return next(
        line for line in source.splitlines() if line.strip().startswith(f"{node_id} [")
    )


@pytest.fixture(scope="module")
def views_driver(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("views")
    (tmp_path / "views.py").write_text(_VIEWS_MODULE)
    config = tmp_path / "config.toml"
    config.write_text('[views]\n_import_path = "views.py"\n')
    parsed, _ = prepare_config(config)
    return build_driver(
        modules=parsed.modules,
        config=parsed.driver_config,
        node_specs=parsed.node_specs,
        base=parsed.base,
        registered=parsed.registered_modules,
    )


@pytest.fixture(scope="module")
def upstream(views_driver) -> str:
    return _styled(
        views_driver, "display_upstream_of", "weekly", outputs=["weekly"]
    ).source


@pytest.fixture(scope="module")
def path(views_driver) -> str:
    return _styled(views_driver, "visualize_path_between", "daily_a", "weekly").source


@requires_dot
class TestHamiltonViews:
    """catena's styling applied to Hamilton's other display methods.

    Hamilton's views share one renderer, so the body surgery should hold for a
    pruned or path view as it does for the whole DAG.
    """

    def test_upstream_view_draws_only_what_the_node_needs(self, upstream):
        assert "weekly [" in upstream
        assert "daily_a [" in upstream
        assert "daily_b [label" not in upstream
        assert "unrelated" not in upstream

    def test_upstream_view_omits_config_of_undrawn_nodes(self, upstream):
        # The dangling edge would make Graphviz draw a bare `daily_b` node.
        assert "daily_b" not in upstream

    def test_upstream_view_keeps_units(self, upstream):
        assert "<i>degC</i>" in _node_line(upstream, "daily_a")
        inputs = _node_line(upstream, "_daily_a_inputs")
        assert "<td>temperature</td><td>K</td>" in inputs
        assert "<td>precipitation</td><td>mm</td>" in inputs

    def test_upstream_view_separates_config(self, upstream):
        assert "offset" not in _node_line(upstream, "_daily_a_inputs")
        assert "<td>offset</td><td>0.0</td>" in _node_line(upstream, "_daily_a_config")

    def test_upstream_view_fills_by_frequency_and_outlines_outputs(self, upstream):
        assert FREQ_COLOR_CYCLE[0] in _node_line(upstream, "daily_a")
        assert DEFAULT_PALETTE["output"] in _node_line(upstream, "weekly")

    def test_upstream_view_colours_edges_by_declared_frequency(self, upstream):
        edge = next(ln for ln in upstream.splitlines() if "daily_a -> combine" in ln)
        assert f'color="{FREQ_COLOR_CYCLE[0]}"' in edge

    def test_upstream_view_renders(self, views_driver):
        digraph = _styled(views_driver, "display_upstream_of", "weekly")
        assert digraph.pipe(format="svg")

    def test_path_view_keeps_hamiltons_path_colour(self, path):
        edge = next(ln for ln in path.splitlines() if "daily_a -> combine" in ln)
        # catena's frequency colour is there, but Hamilton's red comes last and wins
        assert edge.rstrip().endswith("color=red]")
        assert "color=red" in _node_line(path, "combine")

    def test_path_view_renders(self, views_driver):
        digraph = _styled(views_driver, "visualize_path_between", "daily_a", "weekly")
        assert digraph.pipe(format="svg")

    def test_deduplicated_inputs_keep_each_nodes_config(self, views_driver):
        source = _styled(
            views_driver, "display_all_functions", deduplicate_inputs=True
        ).source
        tables = [
            ln for ln in source.splitlines() if "_inputs [" in ln and "<table" in ln
        ]
        shared = [ln for ln in tables if "<td>temperature</td>" in ln]
        assert len(shared) == 1, "Hamilton should draw one shared input table"
        assert "offset" not in shared[0]
        assert "<td>offset</td>" in _node_line(source, "_daily_a_config")
        assert "<td>offset</td>" in _node_line(source, "_daily_b_config")
        assert "_daily_a_config -> daily_a" in source
        assert "_daily_b_config -> daily_b" in source

    def test_undeclared_frequency_is_not_inferred(self, views_driver):
        # `combine` declares no frequency, so neither it nor its edge is coloured,
        # in any view.
        for source in (
            _styled(views_driver, "display_all_functions").source,
            _styled(views_driver, "display_upstream_of", "combine").source,
        ):
            assert "subgraph cluster_" not in source.replace("cluster__legend", "")
            assert 'fillcolor="#b4d8e4"' in _node_line(source, "combine")
        whole = _styled(views_driver, "display_all_functions").source
        edge = next(ln for ln in whole.splitlines() if "combine -> weekly" in ln)
        assert "color=" not in edge

    def test_hide_inputs_hides_config_tables(self, views_driver):
        source = _styled(views_driver, "display_all_functions", hide_inputs=True).source
        assert "_inputs [" not in source
        assert "_config [" not in source

    def test_output_legend_swatch_has_no_frequency_fill(self, views_driver):
        source = _styled(
            views_driver, "display_all_functions", outputs=["daily_a", "weekly"]
        ).source
        legend = source.split("cluster__legend", 1)[1]
        swatch = next(
            ln for ln in legend.splitlines() if ln.strip().startswith("output [")
        )
        assert FREQ_COLOR_CYCLE[0] not in swatch
        assert FREQ_COLOR_CYCLE[1] not in swatch

    def test_frequency_only_outputs_have_gets_a_swatch(self, views_driver):
        source = _styled(
            views_driver, "display_all_functions", outputs=["weekly"]
        ).source
        legend = _legend(source)
        assert set(_swatches(legend)) == {"D", "7D"}
        assert f'fillcolor="{FREQ_COLOR_CYCLE[1]}"' in _swatches(legend)["7D"]

    def test_swatches_only_show_drawn_frequencies(self, views_driver):
        source = _styled(views_driver, "display_upstream_of", "daily_a").source
        assert set(_swatches(_legend(source))) == {"D"}

    def test_custom_style_does_not_leak_into_swatches(self, views_driver):
        style = GraphStyle.from_driver(views_driver)
        dashed = compose_styles(
            style.node_style,
            lambda *, node, node_class: ({"style": "dashed"}, node_class, None),
        )
        kwargs = {**style.hamilton_kwargs(), "custom_style_function": dashed}
        source = style.apply(views_driver.display_all_functions(**kwargs)).source
        for swatch in _swatches(_legend(source)).values():
            assert 'style="rounded,filled"' in swatch


def _legend(source: str) -> str:
    return source.split("cluster__legend", 1)[1].split("}", 1)[0]


def _swatches(legend: str) -> dict[str, str]:
    """The legend's frequency swatches, by frequency."""
    swatches = {}
    for line in legend.splitlines():
        match = re.match(r'\s*"(?P<freq>[^"]+)" \[', line)
        if match:
            swatches[match["freq"]] = line
    return swatches


_LINKS_MODULE = '''\
from typing import Annotated, TypedDict

import xarray as xr
from hamilton.function_modifiers import config, extract_fields
from xarray_annotated import Coords, Dims, Dtype, Freq, Unit


class Parts(TypedDict):
    left: xr.DataArray
    right: xr.DataArray


@extract_fields({"left": xr.DataArray, "right": xr.DataArray})
def split(whole: xr.DataArray) -> Parts:
    """Split the whole in two.

    Longer description that the tooltip leaves out.
    """
    return {"left": whole, "right": whole}


@config.when(method="equilibrate")
def start__equilibrate(
    left: xr.DataArray,
) -> Annotated[
    xr.DataArray, Unit("K"), Dims("time", "x"), Dtype("float64"), Coords("time"), Freq("D")
]:
    """Spin up to equilibrium."""
    return left


def undocumented(right: xr.DataArray) -> xr.DataArray:
    return right
'''


def _url(node, fn) -> str | None:
    return None if fn is None else f"api.html#{fn.__qualname__}"


@pytest.fixture(scope="module")
def links_driver(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("links")
    (tmp_path / "links.py").write_text(_LINKS_MODULE)
    config = tmp_path / "config.toml"
    config.write_text('[links]\n_import_path = "links.py"\nmethod = "equilibrate"\n')
    parsed, _ = prepare_config(config)
    return build_driver(
        modules=parsed.modules,
        config=parsed.driver_config,
        base=parsed.base,
        registered=parsed.registered_modules,
    )


@pytest.fixture(scope="module")
def links_source(links_driver) -> str:
    style = GraphStyle.from_driver(links_driver, link=_url, outputs=["split"])
    return style.apply(
        links_driver.display_all_functions(**style.hamilton_kwargs())
    ).source


@requires_dot
class TestLinks:
    def test_function_node_links_to_its_function(self, links_source):
        assert 'URL="api.html#split"' in _node_line(links_source, "split")

    def test_field_nodes_are_not_linked(self, links_source):
        assert "URL=" not in _node_line(links_source, "left")
        assert "URL=" not in _node_line(links_source, "right")

    def test_config_when_node_links_by_qualname(self, links_source):
        assert 'URL="api.html#start__equilibrate"' in _node_line(links_source, "start")

    def test_legend_entries_carry_no_links(self, links_source):
        legend = links_source.split("cluster__legend", 1)[1]
        assert "URL=" not in legend
        assert "tooltip=" not in legend

    def test_inputs_are_not_linked(self, links_source):
        assert "URL=" not in _node_line(links_source, "_split_inputs")

    def test_link_returning_none_draws_no_link(self, links_driver):
        style = GraphStyle.from_driver(
            links_driver, link=lambda node, fn: None if node.name == "split" else "x"
        )
        source = links_driver.display_all_functions(**style.hamilton_kwargs()).source
        assert "URL=" not in _node_line(source, "split")
        assert "URL=" in _node_line(source, "undocumented")

    def test_generated_nodes_are_not_linked(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text(
            '[[node]]\nname = "y"\ninputs = ["x"]\nexpression = "x + 1"\n'
        )
        source = build_graph(config, link=lambda node, fn: "x").source
        assert "URL=" not in _node_line(source, "y")

    def test_style_file_names_a_link_function(self, tmp_path, monkeypatch):
        (tmp_path / "docs_links.py").write_text(
            "def api_url(node, fn):\n    return 'docs/' + node.name\n"
        )
        (tmp_path / "links.py").write_text(_LINKS_MODULE)
        monkeypatch.syspath_prepend(str(tmp_path))
        style = tmp_path / "style.toml"
        style.write_text('link_function = "docs_links:api_url"\ntooltips = false\n')
        config = tmp_path / "config.toml"
        config.write_text(
            '[links]\n_import_path = "links.py"\nmethod = "equilibrate"\n'
        )
        source = build_graph(config, style=style).source
        line = _node_line(source, "split")
        assert 'URL="docs/split"' in line
        assert "tooltip=" not in line

    def test_style_function_is_composed_over_the_builtin(self, tmp_path, monkeypatch):
        (tmp_path / "my_style.py").write_text(
            "def style(*, node, node_class):\n"
            "    return {'fontcolor': 'navy'}, node_class, None\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        style = tmp_path / "style.toml"
        style.write_text('style_function = "my_style:style"\n')
        (tmp_path / "views.py").write_text(_VIEWS_MODULE)
        config = tmp_path / "config.toml"
        config.write_text('[views]\n_import_path = "views.py"\n')
        source = build_graph(config, style=style).source
        line = _node_line(source, "weekly")
        assert "fontcolor=navy" in line
        # the built-in frequency fill is still there underneath
        assert FREQ_COLOR_CYCLE[1] in line or FREQ_COLOR_CYCLE[0] in line


@requires_dot
def test_style_function_can_style_by_tag(tmp_path, monkeypatch):
    (tmp_path / "tagged.py").write_text(
        "from hamilton.function_modifiers import tag\n\n\n"
        "@tag(stage='qc')\n"
        "def checked(raw: float) -> float:\n"
        "    return raw\n"
    )
    (tmp_path / "by_tag.py").write_text(
        "def style(*, node, node_class):\n"
        "    if node.tags.get('stage') == 'qc':\n"
        "        return {'style': 'dashed'}, node_class, None\n"
        "    return {}, node_class, None\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    style = tmp_path / "style.toml"
    style.write_text('style_function = "by_tag:style"\n')
    config = tmp_path / "config.toml"
    config.write_text('[tagged]\n_import_path = "tagged.py"\n')
    assert "style=dashed" in _node_line(
        build_graph(config, style=style).source, "checked"
    )


@pytest.fixture(scope="module")
def tooltips_source(links_driver) -> str:
    style = GraphStyle.from_driver(links_driver)
    return style.apply(
        links_driver.display_all_functions(**style.hamilton_kwargs())
    ).source


@requires_dot
class TestTooltips:
    def test_tooltip_is_the_first_docstring_paragraph(self, tooltips_source):
        line = _node_line(tooltips_source, "split")
        assert 'tooltip="Split the whole in two."' in line

    def test_tooltip_needs_no_link(self, tooltips_source):
        assert "URL=" not in tooltips_source

    def test_tooltip_lists_the_declared_contract(self, tooltips_source):
        line = _node_line(tooltips_source, "start")
        assert (
            'tooltip="Spin up to equilibrium.\\nunit: K\\ndims: {time, x}'
            '\\ndtype: float64\\ncoords: time\\nfreq: D"'
        ) in line

    def test_undocumented_undeclared_node_gets_no_tooltip(self, tooltips_source):
        assert "tooltip=" not in _node_line(tooltips_source, "undocumented")
        assert "tooltip=" not in _node_line(tooltips_source, "left")

    def test_inputs_get_no_tooltip(self, tooltips_source):
        assert "tooltip=" not in _node_line(tooltips_source, "_split_inputs")

    def test_backslashes_are_escaped(self, tmp_path):
        """A `\\n` in a docstring is text, not a Graphviz line break."""
        config = tmp_path / "config.toml"
        config.write_text(
            r"""[[node]]
name = "y"
inputs = ["x"]
expression = 'x.str.strip(r"\n")'
"""
        )
        line = _node_line(build_graph(config).source, "y")
        assert r'tooltip="x.str.strip(r\"\\n\")"' in line

    def test_expression_node_shows_its_expression(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text(
            '[[node]]\nname = "y"\ninputs = ["x"]\nexpression = "x + 1"\nunits = "K"\n'
        )
        line = _node_line(build_graph(config).source, "y")
        assert 'tooltip="x + 1\\nunit: K"' in line

    def test_function_node_names_its_function(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text(
            '[[node]]\nname = "y"\ninputs = ["x"]\n'
            '_import_path = "catena.transforms"\nfunction = "resample"\n'
        )
        line = _node_line(build_graph(config).source, "y")
        assert 'tooltip="Calls resample from catena.transforms."' in line

    def test_style_file_turns_tooltips_off(self, tmp_path):
        config = tmp_path / "config.toml"
        config.write_text('[[node]]\nname = "y"\ninputs = ["x"]\nexpression = "x"\n')
        style = tmp_path / "style.toml"
        style.write_text("tooltips = false\n")
        assert "tooltip=" not in build_graph(config, style=style).source


@pytest.fixture(scope="module")
def linked_digraph(links_driver):
    style = GraphStyle.from_driver(links_driver, link=_url)
    return style.apply(links_driver.display_all_functions(**style.hamilton_kwargs()))


@requires_dot
def test_dotdoc_overlays_each_linked_node(linked_digraph):
    overlays = re.findall(
        r'<a href="([^"]+)"[^>]*data-preview', graph_html(linked_digraph)
    )
    assert sorted(overlays) == [
        "api.html#split",
        "api.html#start__equilibrate",
        "api.html#undocumented",
    ]


_RENAMED_MODULE = """
from typing import Annotated

import xarray as xr
import xarray_annotated as xra
from hamilton.function_modifiers import parameterize_sources


def nee() -> Annotated[xr.DataArray, xra.Unit("umol m-2 s-1")]:
    return xr.DataArray([1.0])


def flux() -> xr.DataArray:
    return xr.DataArray([1.0])


@parameterize_sources(mass_nee={"flux": "nee"})
def to_mass(
    flux: Annotated[xr.DataArray, xra.Unit("umol m-2 s-1")],
) -> Annotated[xr.DataArray, xra.Unit("g m-2 d-1")]:
    return flux
"""


@pytest.fixture(scope="module")
def renamed_driver(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("renamed")
    (tmp_path / "renamed.py").write_text(_RENAMED_MODULE)
    config = tmp_path / "config.toml"
    config.write_text('[renamed]\n_import_path = "renamed.py"\n')
    parsed, _ = prepare_config(config)
    return build_driver(
        modules=parsed.modules,
        config=parsed.driver_config,
        base=parsed.base,
        registered=parsed.registered_modules,
    )


class TestRenamedNodes:
    """Units on nodes that `@parameterize_sources` names, read off the nodes."""

    def test_output_with_no_annotated_consumer_has_its_unit(self, renamed_driver):
        units, _ = _node_maps(renamed_driver)
        assert units["mass_nee"] == "g m-2 d-1"

    def test_parameter_name_does_not_label_a_node(self, renamed_driver):
        units, _ = _node_maps(renamed_driver)
        assert "flux" not in units
        assert "to_mass" not in units

    @requires_dot
    def test_drawn_label_shows_the_unit(self, renamed_driver):
        style = GraphStyle.from_driver(renamed_driver)
        source = style.apply(
            renamed_driver.display_all_functions(**style.hamilton_kwargs())
        ).source
        assert "<i>g m-2 d-1</i>" in _node_line(source, "mass_nee")


@requires_dot
class TestOutputsOnly:
    """`build_graph` draws only what the outputs need unless asked for more."""

    @staticmethod
    def _config(tmp_path, outputs: str = "") -> Path:
        (tmp_path / "views.py").write_text(_VIEWS_MODULE)
        config = tmp_path / "config.toml"
        config.write_text('[views]\n_import_path = "views.py"\n' + outputs)
        return config

    _WEEKLY = '[outputs.products]\npath = "out.nc"\nvars = {weekly = "weekly"}\n'

    def test_draws_only_what_the_outputs_need(self, tmp_path):
        source = build_graph(self._config(tmp_path, self._WEEKLY)).source
        assert "weekly [label" in source
        assert "daily_b" not in source
        assert "unrelated" not in source

    def test_outputs_only_false_draws_every_node(self, tmp_path):
        config = self._config(tmp_path, self._WEEKLY)
        source = build_graph(config, outputs_only=False).source
        assert "daily_b [label" in source
        assert "unrelated [label" in source

    def test_no_outputs_draws_every_node(self, tmp_path):
        source = build_graph(self._config(tmp_path)).source
        assert "unrelated [label" in source

    def test_unknown_output_is_a_user_error(self, tmp_path):
        outputs = '[outputs.products]\npath = "out.nc"\nvars = {nonexistent = "x"}\n'
        with pytest.raises(CatenaValueError, match="nonexistent"):
            build_graph(self._config(tmp_path, outputs))


def _drawn(source: str) -> set[str]:
    """The nodes a DOT source draws, input and config tables included."""
    return set(re.findall(r"^\s*(\w+) \[label", source, re.MULTILINE))


@requires_dot
class TestViews:
    """`build_graph` reaches Hamilton's other views and input options."""

    @pytest.fixture
    def config(self, tmp_path) -> Path:
        return TestOutputsOnly._config(tmp_path, TestOutputsOnly._WEEKLY)

    def test_upstream_of(self, config):
        source = build_graph(config, upstream_of=["combine"]).source
        assert _drawn(source) == {
            "combine",
            "daily_a",
            "_daily_a_inputs",
            "_daily_a_config",
        }

    def test_downstream_of(self, config):
        source = build_graph(config, downstream_of=["daily_a"]).source
        assert _drawn(source) == {
            "daily_a",
            "combine",
            "weekly",
            "_daily_a_inputs",
            "_daily_a_config",
        }

    def test_between(self, config):
        source = build_graph(config, between=("daily_a", "weekly")).source
        assert {"daily_a", "combine", "weekly"} <= _drawn(source)
        assert "daily_b" not in source

    def test_views_keep_catenas_styling(self, config):
        source = build_graph(config, downstream_of=["daily_a"]).source
        assert "<i>degC</i>" in _node_line(source, "weekly")
        assert DEFAULT_PALETTE["output"] in _node_line(source, "weekly")

    def test_hide_inputs(self, config):
        source = build_graph(config, hide_inputs=True).source
        assert _drawn(source) == {"daily_a", "combine", "weekly"}
        assert "input [" not in _legend(source)

    def test_hide_inputs_drops_config_boxes(self, tmp_path):
        config = TestOutputsOnly._config(tmp_path, "offset = 1.0\n")
        assert "offset" in build_graph(config).source
        assert "offset" not in build_graph(config, hide_inputs=True).source

    def test_deduplicate_inputs(self, config):
        source = build_graph(config, outputs_only=False, deduplicate_inputs=True).source
        tables = [ln for ln in source.splitlines() if "<td>temperature</td>" in ln]
        assert len(tables) == 1
        assert {"_daily_a_config", "_daily_b_config"} <= _drawn(source)

    def test_one_view_at_a_time(self, config):
        with pytest.raises(CatenaValueError, match="upstream_of and between"):
            build_graph(config, upstream_of=["combine"], between=("daily_a", "weekly"))

    def test_a_view_is_not_every_node(self, config):
        with pytest.raises(CatenaValueError, match="every node"):
            build_graph(config, outputs_only=False, downstream_of=["daily_a"])

    @pytest.mark.parametrize(
        "view",
        [
            {"upstream_of": ["nope"]},
            {"downstream_of": ["combine", "nope"]},
            {"between": ("nope", "weekly")},
        ],
    )
    def test_unknown_node_is_a_user_error(self, config, view):
        with pytest.raises(CatenaValueError, match="'nope'"):
            build_graph(config, **view)

    def test_no_path_is_a_user_error(self, config):
        with pytest.raises(CatenaValueError, match="leads to 'weekly'"):
            build_graph(config, between=("unrelated", "weekly"))


class TestGraphvizSpec:
    def test_none_returns_defaults(self):
        spec = load_graphviz_spec(None)
        assert spec.palette == DEFAULT_PALETTE
        assert spec.style_function is None
        assert spec.show_legend is True

    def test_partial_palette_is_deep_merged(self, tmp_path):
        f = tmp_path / "style.toml"
        f.write_text('[palette]\n"7D" = "#000000"\n')
        spec = load_graphviz_spec(f)
        assert spec.palette["7D"] == "#000000"
        # untouched categories fall back to the defaults
        assert spec.palette["output"] == DEFAULT_PALETTE["output"]

    def test_graph_attr_collected_into_kwargs(self, tmp_path):
        f = tmp_path / "style.toml"
        f.write_text('[graph_attr]\nrankdir = "TB"\n')
        spec = load_graphviz_spec(f)
        assert spec.graphviz_kwargs == {"graph_attr": {"rankdir": "TB"}}

    def test_unknown_key_raises(self, tmp_path):
        f = tmp_path / "style.toml"
        f.write_text("bogus = 1\n")
        with pytest.raises(ValueError, match="Unknown key"):
            load_graphviz_spec(f)


class TestImportStyleFunction:
    def test_imports_module_function(self):
        import os.path

        assert _import_function("os.path:join", "style_function") is os.path.join

    def test_rejects_malformed_path(self):
        with pytest.raises(ValueError, match="module:function"):
            _import_function("not_a_reference", "style_function")


class TestStrayGraphvizSection:
    def test_science_config_rejects_graphviz_section(self, tmp_path):
        # Styling belongs in a `graph --style` file, not the science config. It used
        # to be swallowed silently, which masks typos; now it is an error.
        cfg = tmp_path / "config.toml"
        cfg.write_text(
            "[graphviz]\nshow_legend = true\n"
            '[[node]]\nname = "y"\ninputs = ["x"]\nexpression = "x * 2"\n'
        )
        with pytest.raises(ValueError, match="_import_path"):
            load_config(cfg)


_CONFLICT_MODULE = """\
from typing import Annotated

import xarray as xr
from xarray_annotated import Unit


def kelvin(temperature: Annotated[xr.DataArray, Unit("K")]) -> Annotated[
    xr.DataArray, Unit("K")
]:
    return temperature


def celsius(kelvin: Annotated[xr.DataArray, Unit("degC")]) -> Annotated[
    xr.DataArray, Unit("degC")
]:
    return kelvin


def rainfall(rain: Annotated[xr.DataArray, Unit("mm")]) -> Annotated[
    xr.DataArray, Unit("mm")
]:
    return rain


def rainfall_m(rain: Annotated[xr.DataArray, Unit("m")]) -> Annotated[
    xr.DataArray, Unit("m")
]:
    return rain


def fine(celsius: Annotated[xr.DataArray, Unit("degC")]) -> Annotated[
    xr.DataArray, Unit("degC")
]:
    return celsius


def malformed(fine: Annotated[xr.DataArray, Unit("not_a_unit")]) -> xr.DataArray:
    return fine
"""


@pytest.fixture(scope="module")
def conflict_config(tmp_path_factory) -> Path:
    tmp_path = tmp_path_factory.mktemp("conflict")
    (tmp_path / "conflict.py").write_text(_CONFLICT_MODULE)
    config = tmp_path / "config.toml"
    config.write_text('[conflict]\n_import_path = "conflict.py"\n')
    return config


@pytest.fixture(scope="module")
def conflict_source(conflict_config) -> str:
    with xra.enabled(True), pytest.warns(ContractFaultWarning):
        return build_graph(conflict_config).source


def _edge_line(source: str, src: str, dst: str) -> str:
    return next(
        line
        for line in source.splitlines()
        if line.strip().startswith(f"{src} -> {dst}")
    )


@requires_dot
class TestContractConflicts:
    """A DAG with contract faults is drawn, each fault outlined."""

    conflict = DEFAULT_PALETTE["fault"]

    @pytest.fixture(autouse=True)
    def _contracts_on(self):
        # conftest switches xarray-annotated off for the session.
        with xra.enabled(True):
            yield

    def test_build_driver_refuses_the_dag(self, conflict_config):
        with pytest.raises(CatenaValueError, match="malformed contract declaration"):
            build_driver_from_config(load_config(conflict_config))

    def test_warning_names_each_conflict(self, conflict_config):
        with pytest.warns(ContractFaultWarning) as caught:
            build_graph(conflict_config)
        (message,) = [str(w.message) for w in caught]
        assert "'kelvin'" in message
        assert "'rain'" in message
        assert "malformed contract declaration" in message

    @pytest.mark.parametrize(
        "node", ["kelvin", "celsius", "rainfall", "rainfall_m", "malformed"]
    )
    def test_ends_are_outlined(self, conflict_source, node):
        line = _node_line(conflict_source, node)
        assert f'color="{self.conflict}"' in line
        assert "peripheries=2" in line

    def test_uninvolved_node_is_not_outlined(self, conflict_source):
        line = _node_line(conflict_source, "fine")
        assert self.conflict not in line
        assert "peripheries" not in line

    def test_edge_between_ends_is_coloured_last(self, conflict_source):
        line = _edge_line(conflict_source, "kelvin", "celsius")
        assert line.rstrip().endswith(f'color="{self.conflict}" penwidth=3]')

    @pytest.mark.parametrize(
        ("src", "dst"), [("celsius", "fine"), ("fine", "malformed")]
    )
    def test_other_edges_are_not_coloured(self, conflict_source, src, dst):
        assert self.conflict not in _edge_line(conflict_source, src, dst)

    def test_tooltip_names_the_malformed_declaration(self, conflict_source):
        line = _node_line(conflict_source, "malformed")
        assert "malformed contract declaration" in line

    def test_tooltip_names_the_conflict(self, conflict_source):
        line = _node_line(conflict_source, "celsius")
        assert "'kelvin': output of kelvin and input of celsius" in line

    @pytest.mark.parametrize(
        ("node", "unit"), [("rainfall", "mm"), ("rainfall_m", "m")]
    )
    def test_input_table_shows_its_consumers_unit(self, conflict_source, node, unit):
        table = _node_line(conflict_source, f"_{node}_inputs")
        assert f"<td>rain</td><td>{unit}</td>" in table

    def test_legend_has_a_conflict_entry(self, conflict_source):
        assert '"contract fault" [' in _legend(conflict_source)

    def test_graph_style_lists_the_faults(self, conflict_config):
        dr = build_driver_from_config(
            load_config(conflict_config), check_contracts=False
        )
        faults = {(f.kind, f.node) for f in GraphStyle.from_driver(dr).faults}
        assert faults == {
            ("contract_conflict", "kelvin"),
            ("contract_conflict", "rain"),
            ("contract_malformed", "fine"),
        }

    def test_palette_colour_can_be_overridden(self, conflict_config, tmp_path):
        f = tmp_path / "style.toml"
        f.write_text('[palette]\nfault = "#123456"\n')
        with pytest.warns(ContractFaultWarning):
            source = build_graph(conflict_config, style=f).source
        assert 'color="#123456"' in _node_line(source, "celsius")

    def test_no_warning_without_conflicts(self, views_driver, tmp_path):
        (tmp_path / "views.py").write_text(_VIEWS_MODULE)
        config = tmp_path / "config.toml"
        config.write_text('[views]\n_import_path = "views.py"\n')
        with warnings.catch_warnings():
            warnings.simplefilter("error", ContractFaultWarning)
            source = build_graph(config).source
        assert DEFAULT_PALETTE["fault"] not in source
