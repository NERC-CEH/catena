"""Build a styled Graphviz visualisation of a configured pipeline.

`build_graph` returns a `graphviz.Digraph`, which renders inline in a notebook.
Write it with `digraph.source` or render it with `digraph.pipe(format=...)`.
It draws what the outputs need, the whole DAG, or what is upstream of,
downstream of, or between named nodes.

`GraphStyle` applies the same styling to any of Hamilton's `Driver` display
methods: pass `GraphStyle.hamilton_kwargs` to the method, then
`GraphStyle.apply` to the digraph it returns.

**Everything shown is read off the built DAG's contracts.**
Node fills and edge colours come from declared `xarray_annotated.temporal.Freq`
contracts, and node labels carry each node's declared unit in place of the
near-universal `DataArray` type text. A node with no declared frequency is
left uncoloured.

Each node's data inputs and config inputs are drawn as separate tables. A config
input is one the driver config sets, or a keyword-only parameter of the node's
function; its table shows the value in use, from the config or else the default.
Hovering over a node in SVG output shows the first paragraph of its docstring
and its declared contract.

Styling defaults live in `catena.graph_style`; a `--style` TOML file is
deep-merged over them, and may name a `style_function` composed over the
built-in one, and a `link_function` that links nodes to their documentation.

To place a linked graph in a documentation page, render it with
`dotdoc.graph_html`.
"""

import html
import importlib
import inspect
import re
import warnings
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hamilton import graph_types
from hamilton.driver import Driver
from hamilton.settings import ENABLE_POWER_USER_MODE
from xarray_annotated import Declared, declaration_from_hint

from .build import build_driver_from_config
from .contract_check import _collect_declarations, _dag_contract_faults
from .errors import CatenaValueError
from .faults import Fault
from .graph_style import FREQ_COLOR_CYCLE, GraphvizSpec, load_graphviz_spec
from .io import get_final_vars
from .nodegen import GENERATED_MODULE_PREFIX
from .pipeline import ConfigSource, prepare_config

if TYPE_CHECKING:
    # graphviz ships in the optional `viz` extra, and `catena.build_graph` is
    # re-exported from the package root, so importing it here would make
    # `import catena` fail for anyone who did not install that extra. dotdoc,
    # in the same extra, imports graphviz, so it too is imported where used.
    import graphviz
    from dotdoc.hamilton import LinkFunction, StyleFunction

__all__ = ["ContractFaultWarning", "GraphStyle", "build_graph"]


class ContractFaultWarning(UserWarning):
    """Warning that a drawn DAG has contract faults."""


def make_style_function(
    spec: GraphvizSpec,
    output_vars: set[str],
    freq_map: dict[str, str],
    freq_colors: dict[str, str],
) -> "StyleFunction":
    """Build the default `custom_style_function` for `display_all_functions`.

    Nodes are filled by their **declared frequency** (`freq_map`, read off the DAG's
    contracts — not guessed from name suffixes), and nodes corresponding to requested
    outputs additionally get a thick coloured border so the pipeline's end products
    stand out.  Units are *not* handled here (the style hook cannot set a node's
    label); they are injected later by `relabel_with_units`.
    """
    from dotdoc.hamilton import compose_styles, fill_by

    def outline(
        *, node: graph_types.HamiltonNode, node_class: str
    ) -> tuple[dict, str | None, str | None]:
        if node.name not in output_vars:
            return {}, node_class, None
        attrs = {"color": spec.palette["output"], "penwidth": "2.5"}
        return attrs, node_class, "output"

    return compose_styles(
        fill_by(lambda node: freq_map.get(node.name), freq_colors), outline
    )


def _format_declared(decl: Declared) -> list[str]:
    """Return one `facet: value` line per facet `decl` declares."""
    lines = []
    if decl.unit is not None:
        lines.append(f"unit: {decl.unit.unit}")
    if decl.dims is not None:
        names = ", ".join(decl.dims.names)
        lines.append(f"dims: ({names})" if decl.dims.ordered else f"dims: {{{names}}}")
    if decl.dtype is not None:
        lines.append(f"dtype: {decl.dtype.dtype}")
    if decl.coords is not None:
        lines.append(f"coords: {', '.join(decl.coords.names)}")
    if decl.freq is not None:
        lines.append(f"freq: {decl.freq.freq}")
    return lines


def _tooltip_style(dr: Driver, faults: Mapping[str, list[str]]) -> "StyleFunction":
    """Build the style function giving each function node its tooltip.

    A tooltip is the first paragraph of the docstring of the function that
    defines the node, then the node's declared output contract, one facet per
    line, then each contract fault the node is at. Field nodes get the
    contract and faults only.
    """
    from dotdoc import summary
    from dotdoc.hamilton import tooltip_style

    produced, _ = _collect_declarations(dr)

    def tooltip(node: graph_types.HamiltonNode, fn: Callable | None) -> list[str]:
        if node.is_external_input:
            return []
        lines = [doc] if fn is not None and (doc := summary(fn)) else []
        if node.name in produced:
            lines.extend(_format_declared(produced[node.name][0]))
        lines.extend(faults.get(node.name, ()))
        return lines

    return tooltip_style(dr, tooltip)


def _skip_generated(link: "LinkFunction") -> "LinkFunction":
    """Wrap `link` to give no link to a function generated by `nodegen`."""

    def wrapped(node: graph_types.HamiltonNode, fn: Callable | None) -> str | None:
        if fn is not None and fn.__module__.startswith(GENERATED_MODULE_PREFIX):
            return None
        return link(node, fn)

    return wrapped


def _import_function(path: str, key: str) -> Callable:
    """Import a `"module:function"` reference given under `key`."""
    module_name, _, attr = path.partition(":")
    if not module_name or not attr:
        raise CatenaValueError(
            f"{key} must be of the form 'module:function', got {path!r}."
        )
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def _node_maps(dr: Driver) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(name -> unit, name -> frequency)` maps for the DAG's nodes.

    Both are read from the declarations the contract checks use. A node's
    *produced* declaration takes precedence over a *consumed* one (an input
    parameter's), so pure input nodes are covered too.

    The frequency map comes from **declared** `xarray_annotated.temporal.Freq`
    contracts (`"7D"`, `"1ME"`), not from name suffixes. Section labels are inert
    (`catena.io.load_inputs`), so a pipeline whose resample targets are called
    `raw`/`smoothed` is grouped exactly as well as one using `daily`/`weekly`.
    """
    produced, consumed = _collect_declarations(dr)
    units: dict[str, str] = {}
    freqs: dict[str, str] = {}
    for name, consumers in consumed.items():
        for decl, _ in consumers:
            if decl.unit is not None:
                units.setdefault(name, decl.unit.unit)
            if decl.freq is not None:
                freqs.setdefault(name, decl.freq.freq)
    for name, (decl, _) in produced.items():
        if decl.unit is not None:
            units[name] = decl.unit.unit
        if decl.freq is not None:
            freqs[name] = decl.freq.freq
    return units, freqs


def _input_units(dr: Driver) -> dict[tuple[str, str], str]:
    """Return `(consumer, input) -> unit` for each declared unit on a node's input.

    Two consumers of one input may declare different units for it, so each
    node's input table shows the unit that node declares.
    """
    units: dict[tuple[str, str], str] = {}
    for node in dr.graph.get_nodes():
        if node.user_defined:
            continue
        for dep, (hint, _) in node.input_types.items():
            decl = declaration_from_hint(hint)
            if decl is not None and decl.unit is not None:
                units[node.name, dep] = decl.unit.unit
    return units


def assign_freq_colors(
    freq_map: dict[str, str], palette: dict[str, str]
) -> dict[str, str]:
    """Map each distinct declared frequency to a colour.

    Frequencies are arbitrary strings, not a fixed vocabulary, so colours are
    drawn from a qualitative **cycle** in first-seen order rather than looked up in a
    fixed `daily`/`weekly`/`monthly` table. A `[palette]` entry naming a
    frequency (`"7D" = "#ff7f00"`) pins that one, for users who want stable colours
    across renders.
    """
    colors: dict[str, str] = {}
    taken = 0
    for freq in dict.fromkeys(freq_map.values()):  # distinct, first-seen order
        if freq in palette:
            colors[freq] = palette[freq]
        else:
            colors[freq] = FREQ_COLOR_CYCLE[taken % len(FREQ_COLOR_CYCLE)]
            taken += 1
    return colors


# A single `<td>name</td><td>type</td>` cell pair inside an input table. The type is
# not always `DataArray`: an untyped second consumer widens it to `Any`.
_INPUT_ROW_RE = re.compile(r"<td>(?P<name>[^<]+)</td><td>[^<]*</td>")


def _config_inputs(
    dr: Driver, driver_config: Mapping[str, Any]
) -> dict[str, dict[str, str]]:
    """Return `node -> {config input -> displayed value}` for the DAG's nodes.

    A config input is an external input that is a keyword-only parameter of the
    consuming function, or that the driver config sets. Its value is the
    config's, else the signature default, else `required`.
    """
    result: dict[str, dict[str, str]] = {}
    for n in dr.graph.nodes.values():
        if n.user_defined or not n.originating_functions:
            continue
        params = inspect.signature(n.originating_functions[0]).parameters
        found: dict[str, str] = {}
        for name in n.input_types:
            dep = dr.graph.nodes.get(name)
            if dep is None or not dep.user_defined:
                continue
            param = params.get(name)
            if name in driver_config:
                found[name] = _format_config_value(driver_config[name])
            elif param is None or param.kind is not param.KEYWORD_ONLY:
                continue
            elif param.default is not param.empty:
                found[name] = _format_config_value(param.default)
            else:
                found[name] = "required"
        if found:
            result[n.name] = found
    return result


def _format_config_value(value: Any) -> str:
    """Render a config value as it would be written in TOML."""
    if value is None:
        return "unset"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return f'"{value}"'
    return str(value)


# Hamilton's own style for config nodes, plus the margin its input tables use.
_CONFIG_STYLE = "fontname=Helvetica margin=0.15 shape=note style=filled"
_LEGEND_CONFIG = "\t\tconfig [fontname=Helvetica shape=note style=filled]\n"
_TABLE_ROW_RE = re.compile(r"<tr><td>(?P<name>[^<]+)</td><td>[^<]*</td></tr>")


def _node_id(line: str) -> str:
    return line.split(" [", 1)[0].strip().strip('"')


def _config_table(target: str, keys: dict[str, str]) -> list[str]:
    """Return the DOT lines for `target`'s config table and its edge."""
    rows = "".join(
        f"<tr><td>{html.escape(key)}</td><td>{html.escape(value)}</td></tr>"
        for key, value in keys.items()
    )
    name = f"_{target}_config"
    return [
        f'\t{name} [label=<<table border="0">{rows}</table>> {_CONFIG_STYLE}]\n',
        f"\t{name} -> {target}\n",
    ]


def separate_config_inputs(
    digraph: "graphviz.Digraph", config_inputs: dict[str, dict[str, str]]
) -> None:
    """Move each node's config inputs into a table of their own, in-place.

    Hamilton lists every external input of a node in one `_<fn>_inputs`
    table, so data and config read alike. Here the config rows leave that
    table for a `_<fn>_config` table in Hamilton's config style, which shows
    each value rather than its type. Hamilton's free-floating box for a config
    key is dropped, as is the one for the Hamilton setting `catena.build_driver`
    adds, and an input table left empty is removed along with its edge.

    Only nodes in `digraph` get a config table, so a pruned view stays pruned.
    If Hamilton drew no input tables at all (`hide_inputs=True`), no config
    tables are drawn either, and the config boxes are dropped too.
    """
    drawn = {
        _node_id(line)
        for line in digraph.body
        if " -> " not in line and "[label=" in line
    }
    hidden = {key for keys in config_inputs.values() for key in keys}
    if any(node_id.endswith("_inputs") for node_id in drawn):
        config_inputs = {t: k for t, k in config_inputs.items() if t in drawn}
    else:
        config_inputs = {}
    hidden.add(ENABLE_POWER_USER_MODE)
    shown = {key for keys in config_inputs.values() for key in keys}

    # Strip the config rows first, so the edges of emptied tables are known
    # whichever order Hamilton wrote the definitions and edges in.
    tables: dict[int, str] = {}
    emptied: set[str] = set()
    for i, line in enumerate(digraph.body):
        if " -> " in line or "[label=<<table" not in line:
            continue
        node_id = _node_id(line)
        target = node_id.removeprefix("_").removesuffix("_inputs")
        if not node_id.endswith("_inputs") or target not in config_inputs:
            continue
        tables[i] = _TABLE_ROW_RE.sub(
            lambda m, keys=config_inputs[target]: (
                "" if m.group("name") in keys else m.group(0)
            ),
            line,
        )
        if "<tr>" not in tables[i]:
            emptied.add(node_id)

    body: list[str] = []
    pending = dict(config_inputs)
    in_legend = False
    legend_at: int | None = None
    legend_has_config = False
    for i, line in enumerate(digraph.body):
        if "subgraph cluster__legend" in line:
            in_legend = True
            legend_at = len(body)
        if in_legend:
            legend_has_config |= line.strip().startswith("config [")
            in_legend = line.strip() != "}"
            body.append(line)
        elif " -> " in line:
            if line.split(" -> ", 1)[0].strip().strip('"') not in emptied:
                body.append(line)
        elif "[label=" in line and _node_id(line) in hidden and "shape=note" in line:
            continue
        elif i in tables:
            target = _node_id(line).removeprefix("_").removesuffix("_inputs")
            if _node_id(line) not in emptied:
                body.append(tables[i])
            body.extend(_config_table(target, pending.pop(target)))
        else:
            body.append(line)

    # A node whose external inputs are all config has no input table.
    for target, keys in pending.items():
        body.extend(_config_table(target, keys))

    if shown and legend_at is not None and not legend_has_config:
        # Hamilton orders the legend config first, after the graph attributes.
        body.insert(legend_at + 2, _LEGEND_CONFIG)
    digraph.body[:] = body


_FILL_RE = re.compile(r'fillcolor=(?:"[^"]*"|\S+) ?')


def clean_legend(digraph: "graphviz.Digraph") -> None:
    """Strip per-node attributes from Hamilton's legend, in place.

    Hamilton draws a legend entry with the style of the last node that named
    it, so the `output` swatch would carry that node's frequency fill and any
    entry its link. Links and tooltips are dropped from every entry (see
    `dotdoc.hamilton.clean_legend`), and the `output` swatch keeps only its
    outline. The `input` entry is dropped when no input table is drawn, as
    with `hide_inputs=True`.
    """
    from dotdoc.hamilton import clean_legend as drop_links

    drop_links(digraph)
    has_inputs = any(
        _node_id(line).endswith("_inputs")
        for line in digraph.body
        if " -> " not in line and "[label=" in line
    )
    in_legend = False
    for i, line in enumerate(digraph.body):
        if "subgraph cluster__legend" in line:
            in_legend = True
        if not in_legend:
            continue
        if line.strip() == "}":
            break
        if not has_inputs and line.strip().startswith("input ["):
            digraph.body[i] = ""
        elif line.strip().startswith("output ["):
            digraph.body[i] = _FILL_RE.sub("", line).replace(" ]", "]")


# Hamilton's own style for a function node, which the swatches copy.
_SWATCH_ATTRS = 'fontname=Helvetica margin=0.15 shape=rectangle style="rounded,filled"'


def draw_frequency_swatches(
    digraph: "graphviz.Digraph", freq_map: dict[str, str], freq_colors: dict[str, str]
) -> None:
    """Give the legend one swatch for each frequency of a drawn node, in place.

    Hamilton draws a legend entry for each node class, in the style of the last
    node of that class. An output node is in the `output` class, so a frequency
    only outputs have would get no entry, and a custom style function's
    attributes would leak into an entry. The swatches are drawn afresh instead,
    in order of first appearance in the DAG.
    """
    body = digraph.body
    start = next(
        (i for i, line in enumerate(body) if "subgraph cluster__legend" in line), None
    )
    if start is None:
        return
    end = next(i for i in range(start, len(body)) if body[i].strip() == "}")
    drawn = {_node_id(line) for line in (*body[:start], *body[end + 1 :])}
    shown = {freq_map[name] for name in drawn if name in freq_map}
    entries = [line for line in body[start + 1 : end] if _node_id(line) not in shown]
    swatches = [
        f'\t\t"{freq}" [fillcolor="{color}" {_SWATCH_ATTRS}]\n'
        for freq, color in freq_colors.items()
        if freq in shown
    ]
    body[start + 1 : end] = [*entries, *swatches]


def relabel_with_units(
    digraph: "graphviz.Digraph",
    unit_map: dict[str, str],
    input_units: Mapping[tuple[str, str], str] | None = None,
) -> None:
    """Rewrite node labels in-place so the unit replaces the `DataArray` type.

    Hamilton renders every function node's label as `name` over the type string
    `DataArray` (it strips the `Annotated` wrapper), and groups inputs into
    tables of `name`/type rows.  Since virtually every node is a `DataArray`,
    that type text is noise; here we swap it for the declared unit in both places.
    Nodes with no declared unit keep their original (informative) type.

    A row of node `X`'s input table (`_X_inputs`) shows the unit `X` declares for
    that input, from `input_units` keyed by `(X, input)`, or else `unit_map`'s.
    """
    input_units = input_units or {}

    def _row(match: "re.Match[str]", consumer: str) -> str:
        name = match.group("name")
        unit = input_units.get((consumer, name), unit_map.get(name))
        if unit is None:
            return match.group(0)
        return f"<td>{name}</td><td>{html.escape(unit)}</td>"

    for i, line in enumerate(digraph.body):
        if "[label=<" not in line:
            continue
        name = line.split("[label=", 1)[0].strip().strip('"')
        unit = unit_map.get(name)
        if unit:
            line = line.replace("<i>DataArray</i>", f"<i>{html.escape(unit)}</i>", 1)
        if "<table" in line:
            consumer = name.removeprefix("_").removesuffix("_inputs")
            line = _INPUT_ROW_RE.sub(lambda m, c=consumer: _row(m, c), line)
        digraph.body[i] = line


def color_edges_by_frequency(
    digraph: "graphviz.Digraph", freq_map: dict[str, str], freq_colors: dict[str, str]
) -> None:
    """Colour each edge in-place by the declared frequency of its source node."""
    for i, line in enumerate(digraph.body):
        if " -> " not in line:
            continue
        src = line.split(" -> ", 1)[0].strip().strip('"')
        freq = freq_map.get(src)
        if freq is None:
            continue
        color = freq_colors[freq]
        if "[" in line:
            digraph.body[i] = line.replace("[", f'[color="{color}" ', 1)
        else:
            digraph.body[i] = line.rstrip("\n") + f' [color="{color}"]\n'


def _fault_style(nodes: Iterable[str], color: str) -> "StyleFunction":
    """Build the style function giving the nodes at a contract fault a double border."""
    # Double borders are reserved for faults: no other built-in style may draw one.
    nodes = frozenset(nodes)

    def outline(
        *, node: graph_types.HamiltonNode, node_class: str
    ) -> tuple[dict, str | None, str | None]:
        if node.name not in nodes:
            return {}, node_class, None
        attrs = {"color": color, "peripheries": "2", "penwidth": "2"}
        return attrs, node_class, "contract fault"

    return outline


def color_fault_edges(
    digraph: "graphviz.Digraph", edges: Iterable[tuple[str, str]], color: str
) -> None:
    """Colour and thicken in-place each drawn edge between two ends of a conflict."""
    edges = frozenset(edges)
    for i, line in enumerate(digraph.body):
        if " -> " not in line:
            continue
        src, rest = line.split(" -> ", 1)
        dst = re.split(r"[\s\[]", rest.strip(), maxsplit=1)[0]
        if (src.strip().strip('"'), dst.strip('"')) not in edges:
            continue
        attrs = f'color="{color}" penwidth=3'
        # Appended last, so it wins over a colour set earlier on the line.
        if line.rstrip().endswith("]"):
            digraph.body[i] = line.rstrip()[:-1] + f" {attrs}]\n"
        else:
            digraph.body[i] = line.rstrip("\n") + f" [{attrs}]\n"


class GraphStyle:
    """catena's styling for a driver's DAG, applicable to any Hamilton view.

    Build it once from a driver, pass `hamilton_kwargs` to any of Hamilton's
    display methods, then `apply` it to the digraph that method returns:

    ```python
    style = GraphStyle.from_driver(dr, outputs=["gpp_weekly"])
    digraph = dr.visualize_path_between(
        "nee_raw", "gpp_weekly", **style.hamilton_kwargs()
    )
    style.apply(digraph)
    ```

    Everything shown is read off the whole DAG, so a node is styled the same
    in every view that draws it.

    The DAG may have contract faults: build the driver with
    `check_contracts=False` to draw one that has. The nodes at each fault (both
    ends of a conflict, or the node with a malformed declaration) are outlined
    in the palette's `fault` colour, as is the edge between a conflict's ends
    where there is one, and each node's tooltip names its faults.

    Attributes
    ----------
    faults
        Each contract fault in the DAG: a `catena.faults.Fault` of kind
        `contract_conflict` or `contract_malformed`.
    """

    def __init__(
        self,
        *,
        spec: GraphvizSpec,
        outputs: frozenset[str],
        units: dict[str, str],
        input_units: dict[tuple[str, str], str] | None = None,
        freqs: dict[str, str],
        freq_colors: dict[str, str],
        config_inputs: dict[str, dict[str, str]],
        tooltip_style: "StyleFunction | None",
        link_style: "StyleFunction | None",
        faults: Iterable[tuple[Fault, tuple[str, ...]]] = (),
    ) -> None:
        self.spec = spec
        self.outputs = outputs
        self._units = units
        self._input_units = input_units or {}
        self._freqs = freqs
        self._freq_colors = freq_colors
        self._config_inputs = config_inputs
        self._tooltip_style = tooltip_style
        self._link_style = link_style
        self._faults = tuple(faults)
        self.faults: list[Fault] = [fault for fault, _ in self._faults]

    @classmethod
    def from_driver(
        cls,
        dr: Driver,
        *,
        outputs: Iterable[str] = (),
        spec: GraphvizSpec | None = None,
        link: "LinkFunction | None" = None,
    ) -> "GraphStyle":
        """Read the styling off `dr`'s DAG.

        Parameters
        ----------
        dr
            The driver whose DAG will be drawn.
        outputs
            Node names to outline as the pipeline's end products.
        spec
            Styling options; the defaults when omitted. See `catena.graph_style`.
        link
            Link each node to its documentation; see `dotdoc.hamilton.link_style`.
            Nodes generated from `[[node]]` and `[[resample]]` entries get no
            link. Overrides the spec's `link_function`.
        """
        from dotdoc.hamilton import link_style

        spec = spec if spec is not None else GraphvizSpec()
        if link is None and spec.link_function is not None:
            link = _import_function(spec.link_function, "link_function")
        units, freqs = _node_maps(dr)
        faults = _dag_contract_faults(dr)
        fault_notes: dict[str, list[str]] = {}
        for fault, ends in faults:
            for end in dict.fromkeys(ends):
                fault_notes.setdefault(end, []).append(str(fault))
        return cls(
            spec=spec,
            outputs=frozenset(outputs),
            units=units,
            input_units=_input_units(dr),
            freqs=freqs,
            freq_colors=assign_freq_colors(freqs, spec.palette),
            config_inputs=_config_inputs(dr, dr.graph.config),
            tooltip_style=(_tooltip_style(dr, fault_notes) if spec.tooltips else None),
            link_style=None if link is None else link_style(dr, _skip_generated(link)),
            faults=faults,
        )

    @property
    def node_style(self) -> "StyleFunction":
        """The Hamilton `custom_style_function` for this DAG.

        catena's frequency fill, output outline and tooltips, then the spec's
        `style_function`, the fault outline and the links, each composed over
        the last.
        """
        from dotdoc.hamilton import compose_styles

        styles = [
            make_style_function(
                self.spec, set(self.outputs), self._freqs, self._freq_colors
            )
        ]
        if self._tooltip_style is not None:
            styles.append(self._tooltip_style)
        if self.spec.style_function is not None:
            styles.append(_import_function(self.spec.style_function, "style_function"))
        if self._faults:
            styles.append(
                _fault_style(
                    (end for _, ends in self._faults for end in ends),
                    self.spec.palette["fault"],
                )
            )
        if self._link_style is not None:
            styles.append(self._link_style)
        return compose_styles(*styles)

    def hamilton_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for any of Hamilton's `Driver` display methods."""
        return {
            "custom_style_function": self.node_style,
            "graphviz_kwargs": self.spec.graphviz_kwargs,
            "show_legend": self.spec.show_legend,
        }

    def apply(self, digraph: "graphviz.Digraph") -> "graphviz.Digraph":
        """Style a digraph Hamilton drew from this DAG, in place.

        Separates config inputs into their own tables, puts each declared unit
        in place of the `DataArray` type, colours each edge by its source
        node's declared frequency, or by the conflict on it, and draws the
        legend's frequency swatches afresh, without per-node attributes.

        Returns
        -------
        graphviz.Digraph
            `digraph` itself, for chaining.
        """
        separate_config_inputs(digraph, self._config_inputs)
        relabel_with_units(digraph, self._units, self._input_units)
        color_edges_by_frequency(digraph, self._freqs, self._freq_colors)
        color_fault_edges(
            digraph,
            (
                (ends[0], ends[1])
                for fault, ends in self._faults
                if fault.kind == "contract_conflict"
            ),
            self.spec.palette["fault"],
        )
        clean_legend(digraph)
        draw_frequency_swatches(digraph, self._freqs, self._freq_colors)
        return digraph


def build_graph(
    config: ConfigSource,
    *,
    style: str | Path | None = None,
    allow_overrides: bool = False,
    link: "LinkFunction | None" = None,
    outputs_only: bool = True,
    upstream_of: Iterable[str] = (),
    downstream_of: Iterable[str] = (),
    between: tuple[str, str] | None = None,
    hide_inputs: bool = False,
    deduplicate_inputs: bool = False,
) -> "graphviz.Digraph":
    """Build a styled visualisation of the DAG a config describes.

    Each node shows its declared unit, requested outputs are highlighted, and
    nodes and edges are coloured by declared temporal frequency.

    A DAG with contract faults is drawn all the same, each fault
    outlined as `GraphStyle` describes, so the drawing shows where a run would
    fail.

    By default only what the `[outputs.*]` sections need is drawn; a config
    with no outputs draws the whole DAG. `upstream_of`, `downstream_of` and
    `between` draw another of Hamilton's views instead; give at most one.

    Parameters
    ----------
    config
        Path to a TOML config file, or a `ParsedConfig` to visualise directly.
    style
        Optional TOML file overriding the default styling. See
        `catena.graph_style`.
    allow_overrides
        Allow a later module to override a node defined by an earlier one.
    link
        Link each node to its documentation; see `GraphStyle.from_driver`.
    outputs_only
        Draw only the nodes the requested outputs depend on. `False` draws
        every node the config's modules define.
    upstream_of
        Draw only these nodes and what they depend on.
    downstream_of
        Draw only these nodes and what depends on them.
    between
        Draw only the paths from the first node to the second.
    hide_inputs
        Leave out the tables of data inputs and config.
    deduplicate_inputs
        Draw each data input once, shared by every node that uses it, in place
        of one table per node.

    Returns
    -------
    graphviz.Digraph
        The styled graph. Write it with `digraph.source` (DOT) or render it
        with `digraph.pipe(format=...)`.

    Warns
    -----
    ContractFaultWarning
        If the DAG has contract faults, naming each one.

    Attention
    ---------
    This requires the `viz` extra:
    `pip install "ukceh-catena[viz] @ git+https://github.com/NERC-CEH/catena"`.
    """
    parsed, _ = prepare_config(config)

    dr = build_driver_from_config(
        parsed, allow_module_overrides=allow_overrides, check_contracts=False
    )
    outputs = get_final_vars(parsed.output_specs)
    graph_style = GraphStyle.from_driver(
        dr,
        outputs=outputs,
        spec=load_graphviz_spec(Path(style) if style is not None else None),
        link=link,
    )

    upstream_of, downstream_of = tuple(upstream_of), tuple(downstream_of)
    views = {
        "upstream_of": upstream_of,
        "downstream_of": downstream_of,
        "between": between,
    }
    chosen = [name for name, nodes in views.items() if nodes]
    if len(chosen) > 1:
        raise CatenaValueError(
            f"Draw one view at a time: got both {' and '.join(chosen)}."
        )
    if chosen and not outputs_only:
        raise CatenaValueError(
            f"{chosen[0]} draws part of the DAG, so it cannot be combined with "
            "drawing every node."
        )

    kwargs = {
        **graph_style.hamilton_kwargs(),
        "hide_inputs": hide_inputs,
        "deduplicate_inputs": deduplicate_inputs,
    }
    if upstream_of:
        _require_nodes(dr, upstream_of, "upstream_of")
        digraph = dr.display_upstream_of(*upstream_of, **kwargs)
    elif downstream_of:
        _require_nodes(dr, downstream_of, "downstream_of")
        digraph = dr.display_downstream_of(*downstream_of, **kwargs)
    elif between:
        start, end = between
        _require_nodes(dr, between, "between")
        if not dr.what_is_the_path_between(start, end):
            raise CatenaValueError(
                f"Cannot draw between {start!r} and {end!r}: nothing downstream of "
                f"{start!r} leads to {end!r}."
            )
        digraph = dr.visualize_path_between(start, end, **kwargs)
    elif outputs_only and outputs:
        _require_nodes(
            dr,
            outputs,
            "the outputs",
            hint="Check the [outputs.*] sections, or draw every node instead.",
        )
        digraph = dr.display_upstream_of(*outputs, **kwargs)
    else:
        digraph = dr.display_all_functions(**kwargs)
    if digraph is None:
        raise CatenaValueError(
            "Failed to build the graph visualisation. Is graphviz installed? "
            "Install the visualisation extra with "
            '`pip install "ukceh-catena[viz] @ '
            'git+https://github.com/NERC-CEH/catena"`.'
        )
    if graph_style.faults:
        warnings.warn(
            "contract fault(s) in DAG, outlined in the graph:\n"
            + "\n".join(f"  {fault}" for fault in graph_style.faults),
            ContractFaultWarning,
            stacklevel=2,
        )
    return graph_style.apply(digraph)


def _require_nodes(
    dr: Driver, names: Iterable[str], what: str, hint: str = "Check for typos."
) -> None:
    """Raise unless every name is a node of the driver's DAG."""
    missing = [repr(name) for name in names if name not in dr.graph.nodes]
    if missing:
        raise CatenaValueError(
            f"Cannot draw {what}: no node is called {', '.join(missing)}. {hint}"
        )
