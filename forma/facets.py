"""Repeated triangular bevels on affine 3D patches and a perspective depth buffer."""

from .graphics import Figure
from .syntax import FormaError
from .tape import number
from .values import flatten, shape


def mesh(frames, tiles, options, at):
    """A patch is an origin and two edge vectors. Tile coordinates are local to it."""
    for data, cols in ((frames, 3), (tiles, 2)):
        if shape(data)[1:] != (3, cols):
            raise FormaError(at, "E_SHAPE", f"Expected a stack of 3 by {cols} matrices.")
    if len(frames) * len(tiles) > 100000:
        raise FormaError(at, "E_LIMIT", "Use at most 100000 triangles before beveling.")
    settings = {
        "rim": (0.35, 0.55, 0.85),
        "fill": (0.18, 0.25, 0.46),
        "shine": (1, 1, 1),
        "view": (1, 2, 3),
        "up": (0, 1, 0),
        "rise": 0.02,
        "inset": 0.5,
    }
    for key, value in options.items():
        if key in ("rise", "inset"):
            settings[key] = number(value, at)
        else:
            if shape(value) != (3,):
                raise FormaError(at, "E_SHAPE", f"Expected three components for {key}.")
            v = tuple(number(x, at) for x in value)
            if key in ("rim", "fill", "shine") and not (0 <= min(v) <= max(v) <= 1):
                raise FormaError(at, "E_DOMAIN", "RGB components must be between 0 and 1.")
            settings[key] = v
    if not 0 < settings["inset"] < 1 or not 0 <= settings["rise"] <= 1:
        raise FormaError(at, "E_DOMAIN", "Use 0 < inset < 1 and 0 <= rise <= 1.")
    points = [tuple(number(x, at) for x in flatten(a)) for a in (frames, tiles)]
    return Figure("mesh", points, (), settings)


def geometry(fig, at):
    import numpy as np

    opts = fig.options
    frames = np.reshape(fig.data[0], (-1, 3, 3))
    tiles = np.reshape(fig.data[1], (-1, 3, 2))
    origin = frames[:, None, :1, :]
    points = (origin + tiles @ frames[:, None, 1:, :]).reshape(-1, 3, 3)
    center = points.mean(1, keepdims=True)
    outer = points * (1 + opts["rise"])
    inner = center + opts["inset"] * (points - center)
    # Form a sloping quadrilateral along each edge and split it into two triangles.
    rim = np.stack((outer, np.roll(outer, -1, 1), np.roll(inner, -1, 1), inner), axis=2)
    triangles = np.concatenate(
        (inner, rim[:, :, (0, 1, 2)].reshape(-1, 3, 3), rim[:, :, (0, 2, 3)].reshape(-1, 3, 3))
    )
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    if not np.isfinite(triangles).all() or (np.linalg.norm(normal, axis=1) < 1e-14).any():
        raise FormaError(at, "E_DOMAIN", "Triangles need finite coordinates and nonzero area.")
    # Use the parent patch's winding even where an individual bevel leans inward.
    sign = np.where((normal[: len(inner)] * center[:, 0]).sum(1) < 0, -1, 1)
    winding = np.concatenate((sign, np.tile(np.repeat(sign, 3), 2)))
    return triangles, normal * winding[:, None], len(inner)


def project(fig, at):
    import numpy as np

    from .lighting import _unit

    opts = fig.options
    vertices, normals, count = geometry(fig, at)
    direction = _unit(np.array(opts["view"], dtype=float))
    right = np.cross(opts["up"], direction)
    if np.linalg.norm(right) < 1e-10:
        raise FormaError(at, "E_DOMAIN", "Choose independent view and up vectors.")
    right = _unit(right)
    basis = np.stack((right, np.cross(direction, right), direction)).T
    v = vertices @ basis
    normals = _unit(normals @ basis)
    radius = np.linalg.norm(v, axis=2).max()
    eye = np.array([0, 0, radius * 7])
    centers = v.mean(1)
    sight = _unit(eye - centers)
    visible = (normals * sight).sum(1) > 0
    recessed = np.arange(len(v)) < count

    # A directional key and an off-axis soft reflection on the bevels.
    light = _unit(np.array([1.0, 1.0, 1.64]))
    diffuse = normals @ light
    reflection = _unit(np.array([1.0, 1.0, 1.0]))
    gloss = np.maximum(0, (normals * _unit(reflection + sight)).sum(1)) ** 28
    gloss *= np.clip(1 - 0.55 * (centers[:, 0] + centers[:, 1]) / radius, 0.4, 2)
    bounce = np.maximum(0, normals @ _unit(np.array([-1.0, -1.0, -0.9])))
    edge = np.maximum(0, 0.17 + 0.84 * diffuse) + 0.21 * bounce
    rim = edge[:, None] * opts["rim"]
    inset = np.maximum(0, 0.42 + 0.84 * diffuse)[:, None] * opts["fill"]
    colors = np.where(recessed[:, None], inset, rim)
    colors += np.where(recessed, 0.48, 0.27)[:, None] * gloss[:, None] * opts["shine"]
    colors = np.clip(np.round(255 * colors), 0, 255).astype(np.uint8)
    depth = 1 / (eye[2] - v[:, :, 2:])
    xy = v[:, :, :2] * depth
    extent = np.max(np.abs(xy))
    xy *= 0.47425 / extent
    return np.concatenate((xy, depth), axis=2)[visible], colors[visible]


def raster(triangles, colors, width, height):
    """Interpolate reciprocal depth on scanlines so interleaved spikes occlude correctly."""
    import numpy as np

    depth = np.full(width * height, -np.inf)
    rgba = np.zeros((width * height, 4), dtype=np.uint8)
    triangles = triangles.copy()
    triangles[:, :, :2] *= (min(width, height), -min(width, height))
    triangles[:, :, :2] += ((width - 1) / 2, (height - 1) / 2)
    for start in range(0, len(triangles), 512):
        tri = triangles[start : start + 512]
        sorted_y = np.argsort(tri[:, :, 1], axis=1)
        a, b, c = np.take_along_axis(tri, sorted_y[:, :, None], axis=1).transpose(1, 0, 2)
        top = np.ceil(a[:, 1]).astype(int)
        rows = np.ceil(c[:, 1]).astype(int) - top
        ids = np.repeat(np.arange(len(tri)), rows)
        y = np.arange(len(ids)) + (top + rows - rows.cumsum())[ids]
        mid = (y < b[ids, 1])[:, None]
        p, q = np.where(mid, a[ids], b[ids]), np.where(mid, b[ids], c[ids])

        def edge(u, v, y=y):
            return u + (v - u) * ((y - u[:, 1]) / (v[:, 1] - u[:, 1]))[:, None]

        e, f = edge(a[ids], c[ids]), edge(p, q)
        left = np.ceil(np.minimum(e[:, 0], f[:, 0])).astype(int)
        lengths = np.ceil(np.maximum(e[:, 0], f[:, 0])).astype(int) - left
        row = np.repeat(np.arange(len(ids)), lengths)
        x = np.arange(len(row)) + (left + lengths - lengths.cumsum())[row]
        index = y[row] * width + x
        t = (x - e[row, 0]) / (f[row, 0] - e[row, 0])
        z = e[row, 2] + t * (f[row, 2] - e[row, 2])
        np.maximum.at(depth, index, z)
        win = depth[index] == z
        rgba[index[win], :3] = colors[start + ids[row[win]]]
        rgba[index[win], 3] = 255
    return rgba.reshape(height, width, 4)


def draw(fig, path, size, at):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure as Canvas
    from PIL import Image

    width, height = size
    if width * height > 10_000_000:
        raise FormaError(at, "E_LIMIT", "Use at most ten megapixels for a beveled mesh.")
    scale = 3 if width * height <= 1_000_000 else 2 if width * height <= 2_000_000 else 1
    pixels = raster(*project(fig, at), width * scale, height * scale)
    image = Image.fromarray(pixels).resize((width, height), Image.Resampling.BOX)
    canvas = Canvas(figsize=(width / 100, height / 100), dpi=100)
    FigureCanvasAgg(canvas)
    canvas.figimage(image)
    canvas.savefig(path, transparent=True)
    return f"Beveled mesh, {len(fig.data[0]) // 9} patches, {len(fig.data[1]) // 6} tiles, gaps 0"
