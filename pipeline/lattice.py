import functools
import zipfile
from dataclasses import dataclass, field

import numpy as np

from . import bp3d, native, older, voxel
from .paths import BUILD, CARRIED

H = 0.00125
SURFACE_OFFSET = 0.0003
SKIN = ("FJ2810", "skin")


@dataclass
class Body:
    grid: voxel.Grid
    label: np.ndarray
    dist: np.ndarray | None
    inside: np.ndarray
    depth: np.ndarray | None
    index: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    edge: dict = field(default_factory=dict)
    solid: dict = field(default_factory=dict)
    part: np.ndarray | None = None
    parts: list = field(default_factory=list)

    def number(self, sid):
        return self.index.setdefault(sid, len(self.index) + 1)

    @property
    def ids(self):
        return ["", *self.index]

    def mask(self, *ids):
        return voxel.among(self.label, [self.index[i] for i in ids if i in self.index])

    def claim(self, sid, region, over=()):
        allowed = (self.label == 0) | self.mask(*over) if over else self.label == 0
        region = region & allowed & self.inside
        self.label[region] = self.number(sid)
        self.dist[region] = -H
        return region

    def compete(self, number, block, at, d):
        win = d < self.dist[block][at]
        at = tuple(a[win] for a in at)
        self.label[block][at] = number
        self.dist[block][at] = d[win]

    def window(self, lo, hi):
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
            part=None if self.part is None else self.part[block],
            parts=self.parts,
        )

    def bone(self, sid, *keys):
        numbers = [i for i, (s, k) in enumerate(self.parts, start=1) if s == sid and (not keys or k in keys)]
        return voxel.among(self.part, numbers)

    def coords(self, axis):
        shape = [1, 1, 1]
        shape[axis] = -1
        return self.grid.centers(axis).reshape(shape)


def blocks(a, f):
    pads = [((-a.shape[0]) % f, 0), (0, (-a.shape[1]) % f), (0, (-a.shape[2]) % f)]
    a = np.pad(a, pads)
    nx, ny, nz = (n // f for n in a.shape)
    return a.reshape(nx, f, ny, f, nz, f), pads


def filled(a, f):
    out = np.empty([-(-n // f) for n in a.shape], np.uint8)
    native.compiled("blocks", "filled")(np.ascontiguousarray(a), a.shape, f, out)
    return out


def whole(a, shape, f):
    out = np.empty(shape, bool)
    native.compiled("blocks", "whole")(np.ascontiguousarray(a), shape, f, out)
    return out


def bounds(mask):
    held = [np.flatnonzero(mask.any(axis=other)) for other in ((1, 2), (0, 2), (0, 1))]
    return np.array([at[0] for at in held]), np.array([at[-1] + 1 for at in held])


def on_right(points):
    out = np.array(points, np.float64)
    out[:, 0] = -np.abs(out[:, 0])
    return out


def grow_inward(occ, depth, distance, h=H):
    out = np.zeros(occ.shape, bool)
    at, nearest, squares = voxel.around(occ, distance, h)
    deeper = depth.take(at) >= depth.take(nearest) + 0.5 * np.sqrt(squares) * h
    out.put(at[deeper], True)
    return out


class Runs:
    def compress(self, data):
        data = np.frombuffer(data, np.uint8)
        out = np.empty(len(data) + len(data) // 8 + 16, np.uint8)
        return out[: native.compiled("blocks", "deflated")(data, out)].tobytes()

    def flush(self):
        return b"\x03\x00"


def savez(path, arrays, compressed=False):
    kind = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with zipfile.ZipFile(path, "w", kind) as archive:
        for name, array in arrays.items():
            array = np.asanyarray(array)
            entry = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type, entry.compress_level = kind, 1
            with archive.open(entry, "w") as out:
                if compressed and array.dtype in (bool, np.uint16):
                    out._compressor = Runs()
                np.lib.format.write_array(out, array, allow_pickle=False)


def load(folder=BUILD):
    data = np.load(folder / "body.npz")
    label = data["label"]
    grid = voxel.Grid(tuple(int(v) for v in data["lo"]), label.shape, float(data["h"]))
    out = Body(grid, label, None, data["inside"], None, {str(sid): i for i, sid in enumerate(data["ids"], 1)})
    out.part, out.parts = data["part"], [tuple(p.split("|")) for p in data["parts"]]
    for name in data.files:
        if name.startswith("solid|") and name.endswith("|lo"):
            mask = data[name[:-2] + "mask"]
            out.solid[name.split("|")[1]] = voxel.Grid(tuple(int(v) for v in data[name]), mask.shape, grid.h), mask
    return out


def load_ids(folder=BUILD):
    return list(np.load(folder / "body.npz")["ids"])


def load_meshes(folder=BUILD, before=False):
    out = {}
    with np.load(folder / "meshes.npz") as data:
        for name in data.files:
            sid, key, kind = name.split("|")
            if kind == "V":
                original = f"{sid}|{key}|before"
                V = data[original if before and original in data else name]
                out.setdefault(sid, []).append((key, V, data[f"{sid}|{key}|F"]))
    return out


def source_mesh(part):
    return (older.carried if part.older else bp3d.load)(part.element, part.name)


def part_mesh(part):
    V, F = source_mesh(part)
    return (_carried_bones()[part.element], F) if CARRIED else (V, F)


@functools.cache
def _carried_bones():
    return dict(np.load(BUILD / "bones.npz"))
