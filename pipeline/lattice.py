"""The half-body voxel lattice shared by the geometry stage and the generators."""

from dataclasses import dataclass, field

import numpy as np

from . import voxel

H = 0.00125  # lattice spacing in metres


@dataclass
class Body:
    """The right half-body on the lattice. `label` holds, per voxel, the owning structure (0 = free)."""

    grid: voxel.Grid
    label: np.ndarray
    dist: np.ndarray  # signed distance of the owning structure at claim time (bones: -inf)
    inside: np.ndarray  # within the skin
    depth: np.ndarray  # metres below the skin
    index: dict = field(default_factory=dict)  # structure id -> label value
    raw: dict = field(default_factory=dict)  # structure id -> source occupancy before competition
    edge: dict = field(default_factory=dict)  # structure id -> how far from the midline it reaches, per row (metres)
    solid: dict = field(default_factory=dict)  # structure id -> (grid, mask): meshed as is, may overlap others
    part: np.ndarray | None = None  # per voxel, 1-based index into `parts` for bone voxels
    parts: list = field(default_factory=list)  # (structure id, part key) of every rigid bone part

    def number(self, sid):
        return self.index.setdefault(sid, len(self.index) + 1)

    def mask(self, *ids):
        return np.isin(self.label, [self.index[i] for i in ids if i in self.index])

    def claim(self, sid, region, over=()):
        """Give `region` to a structure where voxels are free or owned by one of `over`."""
        allowed = (self.label == 0) | self.mask(*over) if over else self.label == 0
        region = region & allowed & self.inside
        self.label[region] = self.number(sid)
        self.dist[region] = -H
        return region

    def window(self, lo, hi):
        """The block of the lattice between two index corners, as a body of its own that shares the voxels.

        Generators only look at one region of the body; working on a window keeps their memory and time
        independent of the size of the whole lattice.
        """
        block = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        grid = voxel.Grid(tuple(int(g + a) for g, a in zip(self.grid.lo, lo)), self.label[block].shape, self.grid.h)
        return Body(
            grid,
            self.label[block],
            self.dist[block],
            self.inside[block],
            self.depth[block],
            self.index,
            {k: v[block] for k, v in self.raw.items()},
            {k: v[block[1]] for k, v in self.edge.items()},
            solid=self.solid,
            part=self.part[block],
            parts=self.parts,
        )

    def bone(self, sid, *keys):
        """Voxels of the named parts of a bone structure (all its parts when no key is given)."""
        numbers = [i for i, (s, k) in enumerate(self.parts, start=1) if s == sid and (not keys or k in keys)]
        return np.isin(self.part, numbers)

    def coords(self, axis):
        """World coordinate of every voxel along one axis, shaped for broadcasting."""
        shape = [1, 1, 1]
        shape[axis] = -1
        return self.grid.centers(axis).reshape(shape)


def grow_inward(occ, depth, distance, h=H):
    """Voxels within `distance` of `occ` that lie deeper below the skin than the nearest occupied voxel."""
    out = np.zeros_like(occ)
    if occ.any():
        at = np.argwhere(voxel.within(occ, distance, h) & ~occ)
        nearest = voxel.Nearest(occ)(at)
        d = np.sqrt(((at - nearest) ** 2).sum(axis=1))
        at = at[depth[tuple(at.T)] >= depth[tuple(nearest.T)] + 0.5 * d * h]
        out[tuple(at.T)] = True
    return out
