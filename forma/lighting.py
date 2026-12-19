"""Orthographic projection and Gouraud shading for the MATLAB surface theme.

Camera, material and light settings from the MathWorks example
https://www.mathworks.com/help/matlab/visualize/creating-the-matlab-logo.html
"""

import numpy as np

from .syntax import FormaError

_ASPECT = np.array([1, 1, 0.9])
_CAMERA = np.array([-145.5, -229.7, 283.6])
_TARGET = np.array([77.4, 60.2, 63.9])
_FACE = np.array([0.9, 0.2, 0.2])


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(length > 0, length, 1)


def _illuminate(points, normals, view):
    """Evaluate the point and directional lights at each vertex."""
    color = np.broadcast_to(0.3 * _FACE, points.shape).copy()
    lights = (
        (_unit(np.array([160, 400, 80]) / _ASPECT - points), [0, 0.8, 0.8]),
        # Transform the direction as a light-plane normal, the point as a position.
        (_unit(np.array([0.5, -1, 0.4]) * _ASPECT), [0.8, 0.8, 0]),
    )
    for direction, rgb in lights:
        diffuse = np.sum(normals * direction, axis=-1, keepdims=True)
        reflection = 2 * diffuse * normals - direction
        specular = np.maximum(0, np.sum(reflection * view, axis=-1, keepdims=True)) ** 7
        color += np.where(diffuse > 0, (0.6 * diffuse * _FACE + specular) * rgb, 0)
    return np.clip(color, 0, 1)


def _mesh(points, at):
    """Keep complete cells and accumulate area-weighted normals at their vertices."""
    p = points.reshape(-1, 3)
    indices = np.arange(len(p)).reshape(points.shape[:2])
    corners = indices[:-1, :-1].ravel()[:, None] + [0, 1, indices.shape[1] + 1, indices.shape[1]]
    corners = corners[np.isfinite(p[corners]).all(axis=(1, 2))]
    if not len(corners):
        raise FormaError(at, "E_DOMAIN", "No complete surface cells in the plotted field.")
    a, b, c, d = corners.T
    faces = np.cross(p[c] - p[a], p[d] - p[b])
    normals = np.zeros_like(p)
    for vertex in corners.T:
        np.add.at(normals, vertex, faces)
    triangles = np.concatenate([corners[:, (0, 1, 2)], corners[:, (0, 2, 3)]])
    return triangles, _unit(normals)


def draw_surface(ax, xs, ys, z, at):
    from matplotlib.collections import TriMesh
    from matplotlib.tri import Triangulation

    # Normalize the display coordinates only. Keep zero at the base of the membrane.
    def axis(values):
        span = values.max() - values.min()
        if not 0 < span < np.inf:
            raise FormaError(at, "E_DOMAIN", "Lighting needs a finite nondegenerate domain.")
        return 1 + 200 * ((values - values.min()) / span)

    peak = np.nanmax(np.abs(z))
    points = np.stack((axis(xs), axis(ys), z / (peak or 1) * 160), axis=-1) / _ASPECT
    triangles, normals = _mesh(points, at)
    # Do not pass excluded coordinates (NaNs) to the triangulation or lighting code.
    used, index = np.unique(triangles.ravel(), return_inverse=True)
    triangles = index.reshape(triangles.shape)
    points = points.reshape(-1, 3)[used]
    normals = normals[used]
    eye = (_CAMERA - _TARGET) / _ASPECT
    view = _unit(eye)
    right = _unit(np.cross([0, 0, 1], view))
    up = np.cross(view, right)
    x, y, depth = ((points - _TARGET / _ASPECT) @ np.array([right, up, view]).T).T
    colors = _illuminate(points, normals, view)

    # Draw far faces first. Supplying the connectivity preserves holes in the input.
    order = np.argsort(depth[triangles].mean(axis=1))
    mesh = TriMesh(Triangulation(x, y, triangles[order]))
    mesh.set_facecolors(colors)
    mesh.set_rasterized(True)
    ax.add_collection(mesh, autolim=False)
    ax.set_axis_off()
    half = np.linalg.norm(eye) * np.tan(np.deg2rad(36.7 / 2))
    ratio = ax.bbox.width / ax.bbox.height
    half = max(half, np.max(abs(y)) * 1.02, np.max(abs(x)) * 1.02 / ratio)
    ax.set(xlim=(-half * ratio, half * ratio), ylim=(-half, half))
