"""Pure figure descriptions and an optional headless Matplotlib renderer."""

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

import sympy as sp

from .syntax import FormaError
from .values import Scalar, fmt, integer, show, term

THEMES = ("paper", "minimal", "classic")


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
        if layer.name == "theme" and layer.arg not in THEMES:
            raise FormaError(at, "E_UNSUPPORTED", f"Available themes are {', '.join(THEMES)}.")
        return replace(self, layers=(*self.layers, layer))

    def column(self, name, at):
        if name not in self.data.columns:
            raise FormaError(at, "E_NAME", f"No table column named {name}.")
        return self.data.columns[name]


def plot(engine, name, pos, kw, at, env):
    data = engine.eval(pos[0], env)
    opts = {k: engine.eval(v, env) for k, v in kw.items()}
    if isinstance(data, Table):
        if name != "plot" or len(pos) != 1 or "x" not in opts:
            raise FormaError(
                at, "E_ARG", "A table plot needs x and y mappings (or x for histogram)."
            )
        fig = Figure("table", data, (), opts)
        fig.column(opts["x"], at)
        if "y" in opts:
            fig.column(opts["y"], at)
        color = opts.get("color")
        if isinstance(color, Layer) and color.name == "col":
            fig.column(color.arg, at)
        elif "color" in opts and not isinstance(color, str):
            raise FormaError(at, "E_TYPE", "Use a color string or a column mapping.")
        return fig
    if len(pos) < 2 or (opts.keys() - {"color"}):
        raise FormaError(at, "E_ARG", "Supply a variable and interval for a formula plot.")
    if "color" in opts and not isinstance(opts["color"], str):
        raise FormaError(at, "E_TYPE", "Formula plot color must be a constant color string.")
    domains = tuple(engine.domain(p, env) for p in pos[1:])
    series = data if isinstance(data, tuple) else (data,)
    if name == "parametric" and len(series) != 2 or len(domains) == 2 and len(series) != 1:
        raise FormaError(at, "E_SHAPE", "Wrong number of components for this plot.")
    if not series or not all(isinstance(x, Scalar) for x in series):
        raise FormaError(at, "E_TYPE", "Plot scalar expressions or a vector of expressions.")
    return Figure(name, series, domains, opts)


def graphic(engine, name, args, kw, at):
    if name == "histogram" and integer(kw.get("bins", 10), at) < 1:
        raise FormaError(at, "E_ARG", "A histogram needs a positive number of bins.")
    if name == "table":
        if (
            not kw
            or any(not isinstance(v, tuple) for v in kw.values())
            or len({len(v) for v in kw.values()}) != 1
        ):
            raise FormaError(at, "E_SHAPE", "A table needs equal-length vector columns.")
        return Table(kw)
    if name not in ("display", "save", "show"):
        return Layer(name, kw, args[0] if args else None)
    fig = args[0]
    if not isinstance(fig, Figure):
        raise FormaError(at, "E_TYPE", "Expected a figure.")
    size = [integer(kw.get(k, d), at) for k, d in (("width", 860), ("height", 480))]
    if min(size) < 100 or max(size) > 8192:
        raise FormaError(at, "E_ARG", "Use dimensions between 100 and 8192 pixels.")
    if name == "show":
        from .preview import preview

        return preview(engine.session, fig, kw.get("target", "auto"), size, at)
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
            and any(abs((l + r) / 2 - m) > 0.001 * max(1, abs(m)) for l, r, m in zip(pa, pb, pm))
        ):
            # A vertical tangent at a valid endpoint (e.g. sqrt at 0)
            # needs extra bisections only along the edge of the interval.
            if depth < 6 or (depth < 12 and (a == low or b == high)):
                yield from interior(a, mid, pa, pm, depth + 1)
                yield pm
                yield from interior(mid, b, pm, pb, depth + 1)
            else:
                # Let the path builder count the unresolved interval and break the line.
                yield None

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


def _guard_mask(guard, x_sym, y_sym, xs, ys, np, at):
    """Evaluate a 2D scalar guard expression to a boolean numpy mask over (xs, ys)."""
    if guard is sp.true:
        return np.ones(xs.shape, dtype=bool)
    if guard is sp.false:
        return np.zeros(xs.shape, dtype=bool)
    if isinstance(guard, sp.And):
        mask = np.ones(xs.shape, dtype=bool)
        for arg in guard.args:
            mask &= _guard_mask(arg, x_sym, y_sym, xs, ys, np, at)
        return mask
    if isinstance(guard, sp.Or):
        mask = np.zeros(xs.shape, dtype=bool)
        for arg in guard.args:
            mask |= _guard_mask(arg, x_sym, y_sym, xs, ys, np, at)
        return mask
    if isinstance(guard, sp.Not):
        return ~_guard_mask(guard.args[0], x_sym, y_sym, xs, ys, np, at)
    if isinstance(
        guard,
        (
            sp.Equality,
            sp.Unequality,
            sp.GreaterThan,
            sp.StrictGreaterThan,
            sp.LessThan,
            sp.StrictLessThan,
        ),
    ):
        lhs_f = sp.lambdify((x_sym, y_sym), guard.lhs, "numpy", dummify=True)
        rhs_f = sp.lambdify((x_sym, y_sym), guard.rhs, "numpy", dummify=True)
        with np.errstate(all="ignore"):
            left = np.broadcast_to(np.asarray(lhs_f(xs, ys)), xs.shape)
            right = np.broadcast_to(np.asarray(rhs_f(xs, ys)), xs.shape)
            finite = np.isfinite(left) & np.isfinite(right)
            finite &= np.isreal(left) & np.isreal(right)
            left, right = np.real(left), np.real(right)
            if isinstance(guard, sp.Unequality):
                return finite & (left != right)
            if isinstance(guard, sp.Equality):
                return finite & (left == right)
            if isinstance(guard, sp.GreaterThan):
                return finite & (left >= right)
            if isinstance(guard, sp.StrictGreaterThan):
                return finite & (left > right)
            if isinstance(guard, sp.LessThan):
                return finite & (left <= right)
            if isinstance(guard, sp.StrictLessThan):
                return finite & (left < right)
    raise FormaError(at, "E_UNSUPPORTED", "Cannot evaluate 2D field guard condition.")


def _field_axis(symbol, domain, guards, np):
    """Include the origin and explicit one-variable exclusions even between grid points."""
    lo, hi = float(domain.lo), float(domain.hi)
    axis = np.linspace(lo, hi, 101)
    extra = [0.0] if lo < 0 < hi else []
    for guard in guards:
        if isinstance(guard, sp.Unequality) and guard.free_symbols == {symbol}:
            try:
                holes = sp.solveset(
                    guard.lhs - guard.rhs, symbol, sp.Interval(domain.lo, domain.hi)
                )
            except NotImplementedError:
                continue
            if isinstance(holes, sp.FiniteSet):
                extra.extend(float(v) for v in holes)
    return np.unique(np.append(axis, extra)) if extra else axis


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
            values = x if y is None else y
            ax.hist(values, bins=int(opts.get("bins", 10)), color=color, label=label, alpha=0.85)
        elif layer.name == "band":
            bands = [
                [float(term(fig.column(opts[k], at)[i], at)) for i in indices]
                for k in ("low", "high")
            ]
            ax.fill_between(x, *bands, color=color, label=label, alpha=0.25)
        label = None


def _style_axes(ax, theme):
    ax.set_axisbelow(True)
    if theme == "minimal":
        ax.grid(True, color="#e6ecef", linewidth=0.6)
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        ax.tick_params(colors="#334b59", length=0)
    elif theme == "classic":
        ax.grid(True, color="#cfd8dc", linewidth=0.6, linestyle="--")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#263238")
        ax.tick_params(colors="#263238")
    else:
        ax.grid(True, color="#dde6ea", linewidth=0.75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#81949d")
        ax.tick_params(colors="#334b59")


def render(fig, path, size, at):
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure as Canvas

    labels, scale, facet, theme = {}, {}, None, "paper"
    for layer in fig.layers:
        if layer.name == "labels":
            labels.update(layer.options)
        if layer.name == "scale":
            scale.update(layer.options)
        if layer.name == "facet":
            facet = layer.arg
        if layer.name == "theme":
            theme = layer.arg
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
            xlabel = fig.options["x"]
            has_y = "y" in fig.options
            if not has_y and (not geoms or any(g.name != "histogram" for g in geoms)):
                raise FormaError(at, "E_ARG", "A table plot needs x and y mappings.")
            ylabel = fig.options["y"] if has_y else "count"
            xs = fig.column(xlabel, at)
            ys = fig.column(ylabel, at) if has_y else None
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
                label = show(key) if mapping else (ylabel if has_y else xlabel)
                series.append(label)
                color = PALETTE[i % len(PALETTE)] if mapping or not colors else colors
                x_vals = [
                    float(term(xs[k], at)) if isinstance(xs[k], Scalar) else xs[k] for k in ids
                ]
                y_vals = (
                    [float(term(ys[k], at)) if isinstance(ys[k], Scalar) else ys[k] for k in ids]
                    if has_y
                    else None
                )
                draw(ax, x_vals, y_vals, geoms or [Layer("points", {})], label, color, at, fig, ids)
            if mapping and colors.arg != facet:
                ax.legend(frameon=False)
        elif len(fig.domains) == 2:
            import numpy as np

            (x, ix), (y, iy) = fig.domains
            xlabel, ylabel = show(x), show(y)
            datum = fig.data[0]
            if datum.term.free_symbols - {x.term, y.term}:
                raise FormaError(at, "E_ARG", "Supply values for the other plot parameters.")
            for guard in datum.guards:
                if guard.free_symbols - {x.term, y.term}:
                    raise FormaError(at, "E_ARG", "Unresolved plot condition.")
            xs, ys = np.meshgrid(
                _field_axis(x.term, ix, datum.guards, np),
                _field_axis(y.term, iy, datum.guards, np),
            )
            valid = np.ones(xs.shape, dtype=bool)
            for guard in datum.guards:
                valid &= _guard_mask(guard, x.term, y.term, xs, ys, np, at)
            f = sp.lambdify((x.term, y.term), datum.term, "numpy", dummify=True)
            with np.errstate(all="ignore"):
                raw = np.broadcast_to(np.asarray(f(xs, ys)), xs.shape)
                if np.iscomplexobj(raw):
                    valid &= np.isreal(raw)
                    z = np.real(raw).astype(float, copy=True)
                else:
                    z = raw.astype(float, copy=True)
            valid &= np.isfinite(z)
            omitted = int(z.size - np.count_nonzero(valid))
            if omitted == z.size:
                raise FormaError(at, "E_DOMAIN", "No valid samples in the plotted field.")
            gaps += omitted
            z = np.where(valid, z, np.nan)
            draw_field = {
                "heatmap": ax.pcolormesh,
                "contour": ax.contour,
                "surface": getattr(ax, "plot_surface", None),
            }
            payload = z if fig.kind == "surface" else np.ma.masked_invalid(z)
            field = draw_field[fig.kind](xs, ys, payload, cmap="viridis")
            canvas.colorbar(field, ax=ax, shrink=0.8)
            series.append(show(datum))
        else:
            x, domain = fig.domains[0]
            param = fig.kind == "parametric"
            xlabel, ylabel = ("x", "y") if param else (show(x), "f(" + show(x) + ")")
            fixed_color = fig.options.get("color")
            any_paths = False
            for i, values in enumerate([fig.data] if param else [(v,) for v in fig.data]):
                paths, omitted = segments(values, x.term, domain, at, param)
                gaps += omitted
                label = ", ".join(fmt(v.term) for v in values)
                series.append(label)
                color = fixed_color or PALETTE[i % len(PALETTE)]
                for path_data in paths:
                    if len(path_data) < 2 and all(g.name == "line" for g in geoms):
                        continue
                    any_paths = True
                    draw(
                        ax,
                        *zip(*path_data),
                        geoms or [Layer("line", {})],
                        label,
                        color,
                        at,
                    )
                    label = None
            if any_paths:
                ax.legend(frameon=False)
        xlabel, ylabel = labels.get("x", xlabel), labels.get("y", ylabel)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        for axis, kind in scale.items():
            if kind == "log" and getattr(ax.dataLim, axis + "min") <= 0:
                raise FormaError(at, "E_DOMAIN", "A logarithmic scale requires positive values.")
            getattr(ax, "set_" + axis + "scale")(kind)
        _style_axes(ax, theme)
    summary = f"{xlabel} / {ylabel}, series {', '.join(series)}, gaps {gaps}"
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "forma", "text.usetex": False}):
        canvas.savefig(path, metadata={"Title": title or summary})
    return summary
