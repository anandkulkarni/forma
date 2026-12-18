"""Pure figure descriptions and an optional headless Matplotlib renderer."""

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

import sympy as sp

from .syntax import FormaError
from .values import Scalar, fmt, integer, show, term


@dataclass(frozen=True)
class Table:
    columns: dict


@dataclass(frozen=True)
class Layer:
    name: str
    options: dict
    arg: object = None


@dataclass(frozen=True)
class Figure:
    kind: str
    data: object
    domains: tuple
    options: dict
    layers: tuple = ()

    def add_layer(self, layer, at):
        if not isinstance(layer, Layer):
            raise FormaError(at, "E_TYPE", "Append a geometry, mapping or style to a plot.")
        for previous in self.layers:
            if previous.name == layer.name == "facet":
                raise FormaError(at, "E_ARG", "Use one facet per plot.")
            if (
                previous.name == layer.name == "scale"
                and previous.options.keys() & layer.options.keys()
            ):
                raise FormaError(at, "E_ARG", "Use one scale per axis.")
        if layer.name == "facet" or layer.name == "band":
            if self.kind != "table":
                raise FormaError(at, "E_TYPE", "This layer needs a table.")
            for col in [layer.arg] if layer.name == "facet" else layer.options.values():
                self.column(col, at)
        if layer.name == "scale" and any(
            v not in ("linear", "log") for v in layer.options.values()
        ):
            raise FormaError(at, "E_UNSUPPORTED", "Available scales are linear and log.")
        if layer.name == "theme" and layer.arg != "paper":
            raise FormaError(at, "E_UNSUPPORTED", "Only the paper theme is available.")
        return replace(self, layers=(*self.layers, layer))

    def column(self, name, at):
        if name not in self.data.columns:
            raise FormaError(at, "E_NAME", f"No table column named {name}.")
        return self.data.columns[name]


def plot(engine, name, pos, kw, at, env):
    data = engine.eval(pos[0], env)
    opts = {k: engine.eval(v, env) for k, v in kw.items()}
    if isinstance(data, Table):
        if name != "plot" or len(pos) != 1 or not {"x", "y"} <= opts.keys():
            raise FormaError(at, "E_ARG", "A table plot needs x and y mappings.")
        fig = Figure("table", data, (), opts)
        for key in ("x", "y"):
            fig.column(opts[key], at)
        color = opts.get("color")
        if isinstance(color, Layer) and color.name == "col":
            fig.column(color.arg, at)
        return fig
    if len(pos) < 2 or kw:
        raise FormaError(at, "E_ARG", "Supply a variable and interval for a formula plot.")
    domains = tuple(engine.domain(p, env) for p in pos[1:])
    series = data if isinstance(data, tuple) else (data,)
    if name == "parametric" and len(series) != 2 or len(domains) == 2 and len(series) != 1:
        raise FormaError(at, "E_SHAPE", "Wrong number of components for this plot.")
    if not series or not all(isinstance(x, Scalar) for x in series):
        raise FormaError(at, "E_TYPE", "Plot scalar expressions or a vector of expressions.")
    return Figure(name, series, domains, opts)


def graphic(engine, name, args, kw, at):
    if name == "table":
        if (
            not kw
            or any(not isinstance(v, tuple) for v in kw.values())
            or len({len(v) for v in kw.values()}) != 1
        ):
            raise FormaError(at, "E_SHAPE", "A table needs equal-length vector columns.")
        return Table(kw)
    if name not in ("display", "save"):
        return Layer(name, kw, args[0] if args else None)
    fig = args[0]
    if not isinstance(fig, Figure):
        raise FormaError(at, "E_TYPE", "Expected a figure.")
    if name == "save":
        if not isinstance(args[1], str):
            raise FormaError(at, "E_ARG", "Supply an output filename.")
        path = Path(args[1])
    else:
        engine.session.output_dir.mkdir(parents=True, exist_ok=True)
        while True:
            engine.session.figure_count += 1
            path = engine.session.output_dir / f"forma-{engine.session.figure_count}.svg"
            if not path.exists():
                break
    if path.suffix.lower() not in (".svg", ".png", ".pdf"):
        raise FormaError(at, "E_ARG", "Choose SVG, PNG or PDF output.")
    size = [integer(kw.get(k, d), at) for k, d in (("width", 860), ("height", 480))]
    if min(size) < 100 or max(size) > 8192:
        raise FormaError(at, "E_ARG", "Use dimensions between 100 and 8192 pixels.")
    try:
        summary = render(fig, path, size, at)
    except ImportError as exc:
        raise FormaError(at, "E_UNSUPPORTED", "Install the plots extra for rendering.") from exc
    if name == "display":
        engine.session.output(f"{path}  {summary}")
    return None


def segments(values, x, interval, at, parametric=False):
    """Partition at exclusions first. Midpoint refinement never reconnects separate paths."""
    domain = sp.Interval(interval.lo, interval.hi)
    for v in values:
        if v.term.free_symbols - {x}:
            raise FormaError(at, "E_ARG", "Supply values for the other plot parameters.")
        try:
            domain = domain.intersect(sp.calculus.util.continuous_domain(v.term, x, sp.S.Reals))
            for guard in v.guards:
                if guard.free_symbols - {x}:
                    raise FormaError(at, "E_ARG", "Unresolved plot condition.")
                domain = domain.intersect(guard.as_set())
        except NotImplementedError as exc:
            raise FormaError(
                at, "E_UNSUPPORTED", "Cannot isolate the curve's discontinuities."
            ) from exc
    chunks = domain.args if isinstance(domain, sp.Union) else (domain,)
    funcs = [sp.lambdify(x, v.term, "math", dummify=True) for v in values]
    gaps = int(domain != sp.Interval(interval.lo, interval.hi))
    paths = []

    def sample(t):
        try:
            point = tuple(float(f(t)) for f in funcs)
            if all(map(isfinite, point)):
                return point if parametric else (t, point[0])
        except (ValueError, TypeError, ArithmeticError):
            pass
        return None

    def interior(a, b, pa, pb, depth):
        mid = (a + b) / 2
        pm = sample(mid)
        if pm is None:
            yield None
        elif (
            pa
            and pb
            and depth < 6
            and any(abs((l + r) / 2 - m) > 0.001 * max(1, abs(m)) for l, r, m in zip(pa, pb, pm))
        ):
            yield from interior(a, mid, pa, pm, depth + 1)
            yield pm
            yield from interior(mid, b, pm, pb, depth + 1)

    for chunk in chunks:
        if chunk is sp.EmptySet:
            continue
        if not isinstance(chunk, sp.Interval):
            raise FormaError(
                at, "E_UNSUPPORTED", "Need nondegenerate intervals for line rendering."
            )
        low, high = float(chunk.start), float(chunk.end)
        margin = (high - low) / 400
        if chunk.left_open:
            low += margin
        if chunk.right_open:
            high -= margin
        prev, point = low, sample(low)
        samples = [point]
        for i in range(1, 97):
            t = low + (high - low) * i / 96
            q = sample(t)
            samples.extend(interior(prev, t, point, q, 0))
            samples.append(q)
            prev, point = t, q
        path = []
        for q in samples:
            if q is None:
                gaps += 1
                if path:
                    paths.append(path)
                    path = []
            else:
                path.append(q)
        if path:
            paths.append(path)
    return paths, gaps


PALETTE = ("#006c73", "#b14a21", "#6843a3", "#194d93", "#a52b5f")


def geometries(fig):
    return [
        layer
        for layer in fig.layers
        if layer.name in ("points", "line", "band", "bars", "histogram")
    ]


def draw(ax, x, y, geoms, label, color, at, fig=None, indices=None):
    for layer in geoms:
        opts = {
            k: float(term(v, at)) if isinstance(v, Scalar) else v for k, v in layer.options.items()
        }
        if layer.name == "line":
            ax.plot(x, y, color=color, label=label, linewidth=opts.get("width", 2))
        elif layer.name == "points":
            ax.scatter(x, y, color=color, label=label, s=opts.get("size", 4) ** 2, zorder=3)
        elif layer.name == "bars":
            ax.bar(x, y, color=color, label=label)
        elif layer.name == "histogram":
            ax.hist(y, bins=int(opts.get("bins", 10)), color=color, label=label)
        elif layer.name == "band":
            bands = [
                [float(term(fig.column(opts[k], at)[i], at)) for i in indices]
                for k in ("low", "high")
            ]
            ax.fill_between(x, *bands, color=color, label=label, alpha=0.25)
        label = None


def render(fig, path, size, at):
    from matplotlib.figure import Figure as Canvas
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import matplotlib as mpl

    labels, scale, facet = {}, {}, None
    for layer in fig.layers:
        if layer.name == "labels":
            labels.update(layer.options)
        if layer.name == "scale":
            scale.update(layer.options)
        if layer.name == "facet":
            facet = layer.arg
    groups = [None] if not facet else list(dict.fromkeys(fig.column(facet, at)))
    if not groups:
        raise FormaError(at, "E_DOMAIN", "There are no observations to facet.")
    canvas = Canvas(figsize=(size[0] / 100, size[1] / 100), dpi=100, layout="constrained")
    FigureCanvasAgg(canvas)
    title = labels.get("title")
    if title:
        canvas.suptitle(title, fontsize=16, weight="bold", color="#182c3a")
    gaps = 0
    series = []
    for j, group in enumerate(groups):
        ax = canvas.add_subplot(
            1, len(groups), j + 1, projection="3d" if fig.kind == "surface" else None
        )
        if group is not None:
            ax.set_title(f"{facet} = {show(group)}", loc="left", weight="bold")
        geoms = geometries(fig)
        if fig.kind == "table":
            xlabel, ylabel = fig.options["x"], fig.options["y"]
            xs, ys = fig.column(xlabel, at), fig.column(ylabel, at)
            colors = fig.options.get("color")
            mapping = isinstance(colors, Layer)
            keys = fig.column(colors.arg, at) if mapping else [None] * len(xs)
            for i, key in enumerate(dict.fromkeys(keys)):
                ids = [
                    k
                    for k, v in enumerate(keys)
                    if v == key and (not facet or fig.column(facet, at)[k] == group)
                ]
                if not ids:
                    continue
                label = show(key) if mapping else ylabel
                series.append(label)
                color = PALETTE[i % len(PALETTE)] if mapping or not colors else colors
                coords = [
                    [float(term(v[k], at)) if isinstance(v[k], Scalar) else v[k] for k in ids]
                    for v in (xs, ys)
                ]
                draw(ax, *coords, geoms or [Layer("points", {})], label, color, at, fig, ids)
            if mapping and colors.arg != facet:
                ax.legend(frameon=False)
        elif len(fig.domains) == 2:
            import numpy as np

            (x, ix), (y, iy) = fig.domains
            xlabel, ylabel = show(x), show(y)
            if fig.data[0].guards or fig.data[0].term.free_symbols - {x.term, y.term}:
                raise FormaError(at, "E_UNSUPPORTED", "Field plot needs a total, closed formula.")
            xs, ys = np.meshgrid(*[np.linspace(float(d.lo), float(d.hi), 100) for d in (ix, iy)])
            f = sp.lambdify((x.term, y.term), fig.data[0].term, "numpy", dummify=True)
            z = np.broadcast_to(f(xs, ys), xs.shape)
            draw_field = {
                "heatmap": ax.pcolormesh,
                "contour": ax.contour,
                "surface": getattr(ax, "plot_surface", None),
            }
            field = draw_field[fig.kind](xs, ys, z, cmap="viridis")
            canvas.colorbar(field, ax=ax, shrink=0.8)
            series.append(show(fig.data[0]))
        else:
            x, domain = fig.domains[0]
            param = fig.kind == "parametric"
            xlabel, ylabel = ("x", "y") if param else (show(x), "f(" + show(x) + ")")
            for i, values in enumerate([fig.data] if param else [(v,) for v in fig.data]):
                paths, omitted = segments(values, x.term, domain, at, param)
                gaps += omitted
                label = ", ".join(fmt(v.term) for v in values)
                series.append(label)
                for path_data in paths:
                    draw(
                        ax,
                        *zip(*path_data),
                        geoms or [Layer("line", {})],
                        label,
                        PALETTE[i % len(PALETTE)],
                        at,
                    )
                    label = None
            if paths:
                ax.legend(frameon=False)
        xlabel, ylabel = labels.get("x", xlabel), labels.get("y", ylabel)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        for axis, kind in scale.items():
            if kind == "log" and getattr(ax.dataLim, axis + "min") <= 0:
                raise FormaError(at, "E_DOMAIN", "A logarithmic scale requires positive values.")
            getattr(ax, "set_" + axis + "scale")(kind)
        ax.set_axisbelow(True)
        ax.grid(True, color="#dde6ea", linewidth=0.75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#81949d")
        ax.tick_params(colors="#334b59")
    summary = f"{xlabel} / {ylabel}, series {', '.join(series)}, gaps {gaps}"
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "forma", "text.usetex": False}):
        canvas.savefig(path, metadata={"Title": title or summary})
    return summary
