"""The half-body voxel lattice shared by the geometry stage and the generators, and what that stage saves of the body
at work, for whoever reads it: the lattice (`load`), its meshes and the bones as they lie on it.
"""

import functools
import io
import zipfile
from dataclasses import dataclass, field

import numpy as np

from . import bp3d, older, voxel
from .paths import BUILD, CARRIED

H = 0.00125  # lattice spacing in metres
SURFACE_OFFSET = 0.0003  # structures are meshed slightly inflated so neighbours close up
SKIN = ("FJ2810", "skin")


@dataclass
class Body:
    """The right half-body on the lattice. `label` holds, per voxel, the owning structure (0 = free)."""

    grid: voxel.Grid
    label: np.ndarray
    dist: np.ndarray | None  # signed distance of the owning structure at claim time (bones: -inf); not saved
    inside: np.ndarray  # within the skin
    depth: np.ndarray | None  # metres below the skin; not saved
    index: dict = field(default_factory=dict)  # structure id -> label value
    raw: dict = field(default_factory=dict)  # structure id -> source occupancy before competition
    edge: dict = field(default_factory=dict)  # structure id -> how far from the midline it reaches, per row (metres)
    solid: dict = field(default_factory=dict)  # structure id -> (grid, mask): meshed as is, may overlap others
    part: np.ndarray | None = None  # per voxel, 1-based index into `parts` for bone voxels
    parts: list = field(default_factory=list)  # (structure id, part key) of every rigid bone part

    def number(self, sid):
        return self.index.setdefault(sid, len(self.index) + 1)

    @property
    def ids(self):
        """The structures by their number, "" for free voxels."""
        return ["", *self.index]

    def mask(self, *ids):
        return np.isin(self.label, [self.index[i] for i in ids if i in self.index])

    def claim(self, sid, region, over=()):
        """Give `region` to a structure where voxels are free or owned by one of `over`."""
        allowed = (self.label == 0) | self.mask(*over) if over else self.label == 0
        region = region & allowed & self.inside
        self.label[region] = self.number(sid)
        self.dist[region] = -H
        return region

    def compete(self, number, block, at, d):
        """Give a structure those of the voxels `at` (indices in `block`, slices of the lattice) in which it lies, `d`,
        deeper than the one that has them."""
        win = d < self.dist[block][at]
        at = tuple(a[win] for a in at)
        self.label[block][at] = number
        self.dist[block][at] = d[win]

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


def blocks(a, f):
    """An array over the lattice in blocks of f voxels that end at the midline, padded to whole ones: (the view
    (nx, f, ny, f, nz, f), the padding of each axis)."""
    pads = [((-a.shape[0]) % f, 0), (0, (-a.shape[1]) % f), (0, (-a.shape[2]) % f)]
    a = np.pad(a, pads)
    nx, ny, nz = (n // f for n in a.shape)
    return a.reshape(nx, f, ny, f, nz, f), pads


def filled(a, f):
    """How many of the voxels of every block of f a mask holds."""
    parts = blocks(a, f)[0]
    return sum(parts[:, i, :, j, :, k].astype(np.uint8) for i, j, k in np.ndindex(f, f, f))


def whole(a, shape, f):
    """An array over blocks of f voxels (`blocks`) back on a lattice of that shape."""
    pad = (-shape[0]) % f
    a = np.repeat(np.repeat(np.repeat(a, f, 0), f, 1), f, 2)
    return a[pad : pad + shape[0], : shape[1], : shape[2]]


def on_right(points):
    """World points of either side on the right half, which the lattice holds."""
    out = np.array(points, np.float64)
    out[:, 0] = -np.abs(out[:, 0])
    return out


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


# ------------------------------------------------------------------------------------------------- what is saved


def savez(path, arrays, compressed=False):
    """An .npz of these arrays that holds the same bytes whenever they hold the same values (np.savez stamps each
    with the time it was written): what is made from it stands when the geometry is built again to the same."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED) as archive:
        for name, array in arrays.items():
            data = io.BytesIO()
            np.lib.format.write_array(data, np.asanyarray(array), allow_pickle=False)
            entry = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = archive.compression
            archive.writestr(entry, data.getvalue())


def load(folder=BUILD):
    """The lattice as the geometry stage saved it, without `dist` and `depth`."""
    data = np.load(folder / "body.npz")
    label = data["label"]  # unpacked each time it is asked for
    grid = voxel.Grid(tuple(int(v) for v in data["lo"]), label.shape, float(data["h"]))
    out = Body(grid, label, None, data["inside"], None, {str(sid): i for i, sid in enumerate(data["ids"], 1)})
    out.part, out.parts = data["part"], [tuple(p.split("|")) for p in data["parts"]]
    for name in data.files:
        if name.startswith("solid|") and name.endswith("|lo"):
            mask = data[name[:-2] + "mask"]
            out.solid[name.split("|")[1]] = voxel.Grid(tuple(int(v) for v in data[name]), mask.shape, grid.h), mask
    return out


def load_meshes(folder=BUILD):
    data = np.load(folder / "meshes.npz")
    out = {}
    for name in data.files:
        sid, key, kind = name.split("|")
        if kind == "V":
            out.setdefault(sid, []).append((key, data[name], data[f"{sid}|{key}|F"]))
    return out


def source_mesh(part):
    """A part as BodyParts3D has it, one of release 3.0 on the skeleton of 4.0: the male body's."""
    return (older.carried if part.older else bp3d.load)(part.element, part.name)


def part_mesh(part):
    """A part of the body at work: the source's, or a bone of it as carried to this body."""
    V, F = source_mesh(part)
    return (_carried_bones()[part.element], F) if CARRIED else (V, F)


@functools.cache
def _carried_bones():
    return dict(np.load(BUILD / "bones.npz"))
