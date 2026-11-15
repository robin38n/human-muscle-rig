"""Voxel and signed-distance tools on one global lattice.

All grids share the lattice `index -> world = (index + 0.5) * h`, so sub-grids of different
structures line up and can be combined with plain array operations.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage import measure

from . import meshops


@dataclass(frozen=True)
class Grid:
    """Axis-aligned block of the global lattice: `lo` is the index of its first voxel."""

    lo: tuple[int, int, int]
    shape: tuple[int, int, int]
    h: float

    @classmethod
    def around(cls, lo_world, hi_world, h, pad=4):
        lo = np.floor(np.asarray(lo_world) / h).astype(int) - pad
        hi = np.ceil(np.asarray(hi_world) / h).astype(int) + pad
        return cls(tuple(int(v) for v in lo), tuple(int(v) for v in hi - lo), h)

    @classmethod
    def union(cls, grids):
        lo = np.min([g.lo for g in grids], axis=0)
        hi = np.max([np.add(g.lo, g.shape) for g in grids], axis=0)
        return cls(tuple(int(v) for v in lo), tuple(int(v) for v in hi - lo), grids[0].h)

    @property
    def origin(self):
        """World position of the corner of voxel (0, 0, 0)."""
        return np.asarray(self.lo, dtype=np.float64) * self.h

    def centers(self, axis):
        return (self.lo[axis] + np.arange(self.shape[axis]) + 0.5) * self.h

    def world(self, index):
        return (np.asarray(index, dtype=np.float64) + np.asarray(self.lo) + 0.5) * self.h

    def index(self, world):
        """Continuous index coordinates of world points (voxel centres sit at integers)."""
        return np.asarray(world, dtype=np.float64) / self.h - np.asarray(self.lo) - 0.5

    def slices_in(self, outer):
        """Slices that place this grid inside `outer` (which must contain it)."""
        off = np.subtract(self.lo, outer.lo)
        return tuple(slice(int(o), int(o + n)) for o, n in zip(off, self.shape))


def paste(target, target_grid, block, block_grid, op=np.logical_or):
    """Combine `block` into `target` where the two grids overlap."""
    lo = np.maximum(target_grid.lo, block_grid.lo)
    hi = np.minimum(np.add(target_grid.lo, target_grid.shape), np.add(block_grid.lo, block_grid.shape))
    if np.any(hi <= lo):
        return
    ts = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(lo, hi, target_grid.lo))
    bs = tuple(slice(int(a - o), int(b - o)) for a, b, o in zip(lo, hi, block_grid.lo))
    target[ts] = op(target[ts], block[bs])


def crop(array, array_grid, grid, fill=False):
    """Read the part of `array` that lies in `grid` (padding with `fill` outside)."""
    out = np.full(grid.shape, fill, dtype=array.dtype)
    paste(out, grid, array, array_grid, op=lambda a, b: b)
    return out


def voxelize(V, F, grid, chunk=4_000_000):
    """Solid occupancy of a closed, outward-oriented mesh by winding number along z.

    Overlapping closed components count as their union. A tiny irrational offset keeps
    column centres off triangle edges.
    """
    P = grid.index(V)
    px, py, pz = P[:, 0] + 1.2345e-4, P[:, 1] + 2.3456e-4, P[:, 2]
    nx, ny, nz = grid.shape
    ax, ay, az = px[F], py[F], pz[F]
    x0 = np.clip(np.ceil(ax.min(1)), 0, nx).astype(np.int64)
    x1 = np.clip(np.floor(ax.max(1)), -1, nx - 1).astype(np.int64)
    y0 = np.clip(np.ceil(ay.min(1)), 0, ny).astype(np.int64)
    y1 = np.clip(np.floor(ay.max(1)), -1, ny - 1).astype(np.int64)
    wx, wy = np.maximum(x1 - x0 + 1, 0), np.maximum(y1 - y0 + 1, 0)
    count = wx * wy
    acc = np.zeros((nx, ny, nz + 1), dtype=np.int16)
    order = np.flatnonzero(count)
    start = 0
    while start < len(order):
        stop = start + max(1, np.searchsorted(np.cumsum(count[order[start:]]), chunk, side="right"))
        tris = order[start:stop]
        start = stop
        n = count[tris]
        tri = np.repeat(tris, n)
        local = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        ix = x0[tri] + local % wx[tri]
        iy = y0[tri] + local // wx[tri]
        xa, xb, xc = ax[tri, 0], ax[tri, 1], ax[tri, 2]
        ya, yb, yc = ay[tri, 0], ay[tri, 1], ay[tri, 2]
        area2 = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)
        w0 = (xb - ix) * (yc - iy) - (xc - ix) * (yb - iy)
        w1 = (xc - ix) * (ya - iy) - (xa - ix) * (yc - iy)
        w2 = area2 - w0 - w1
        sign = np.sign(area2)
        hit = (area2 != 0) & (w0 * sign >= 0) & (w1 * sign >= 0) & (w2 * sign >= 0)
        tri, ix, iy, w0, w1, w2, area2, sign = (a[hit] for a in (tri, ix, iy, w0, w1, w2, area2, sign))
        depth = (w0 * az[tri, 0] + w1 * az[tri, 1] + w2 * az[tri, 2]) / area2
        k = np.clip(np.ceil(depth), 0, nz).astype(np.int64)
        # going up +z we enter the solid where the outward normal points down (area2 < 0)
        np.add.at(acc, (ix, iy, k), (-sign).astype(np.int16))
    return np.cumsum(acc, axis=2)[:, :, :nz] > 0


def surface(V, F, grid):
    """Voxels that the surface of a mesh passes through, from points sampled closer than a voxel apart."""
    P = grid.index(V)
    tri = P[F]
    longest = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    out = np.zeros(grid.shape, bool)
    steps = np.maximum(np.ceil(longest / 0.6).astype(int), 1)
    for k in np.unique(steps):
        a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = a + b <= k
        w = np.stack([a[keep], b[keep], k - a[keep] - b[keep]], axis=1) / k  # barycentric sample grid
        points = np.einsum("sc,tcd->tsd", w, tri[steps == k]).reshape(-1, 3)
        index = np.round(points).astype(int)
        index = index[((index >= 0) & (index < grid.shape)).all(axis=1)]
        out[tuple(index.T)] = True
    return out


def sdf(occ, h, smooth=0.8):
    """Signed distance (positive outside) from an occupancy grid, lightly smoothed."""
    outside = ndimage.distance_transform_edt(~occ) - 0.5
    inside = ndimage.distance_transform_edt(occ) - 0.5
    d = np.where(occ, -inside, outside)
    if smooth:
        d = ndimage.gaussian_filter(d, smooth)
    return (d * h).astype(np.float32)


def mesh(field, grid, level=0.0):
    """Closed triangle mesh of the `level` surface of a signed-distance field."""
    if field.min() >= level or field.max() <= level:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    V, F, _, _ = measure.marching_cubes(field, level=level, gradient_direction="ascent")
    V = grid.world(V)
    F = F.astype(np.int64)
    if meshops.volume(V, F) < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def ball(radius_vox):
    r = int(np.ceil(radius_vox))
    z, y, x = np.ogrid[-r : r + 1, -r : r + 1, -r : r + 1]
    return x * x + y * y + z * z <= radius_vox * radius_vox


def sample(field, grid, points, order=1, outside=0.0):
    """Interpolate a grid at world points."""
    idx = grid.index(points).T
    return ndimage.map_coordinates(field, idx, order=order, mode="constant", cval=outside)
