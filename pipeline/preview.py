"""Quick look at the geometry stage output: each structure in its own colour."""

import colorsys
import zlib

import numpy as np

from . import blender_ops, catalog, geometry, meshops
from .paths import BUILD

LAYER_BASE = {"bones": (0.90, 0.87, 0.78), "connective": (0.82, 0.86, 0.92)}


def structure_color(s):
    if s.layer in LAYER_BASE:
        return LAYER_BASE[s.layer]
    hue = (zlib.crc32(s.id.encode()) % 360) / 360
    return colorsys.hsv_to_rgb(hue, 0.45, 0.80)


def assemble(meshes, structures, only=None, color=structure_color):
    """One mesh per layer with per-vertex colours, both body sides. `only` keeps listed ids plus the bones."""
    layers = {}
    for s in structures:
        if s.id not in meshes or (only and s.layer != "bones" and s.id not in only):
            continue
        rgb = color(s)
        for _, V, F in meshes[s.id]:
            sides = [(V, F)] + ([meshops.mirror_x(V, F)] if s.paired else [])
            for Vs, Fs in sides:
                bucket = layers.setdefault(s.layer, {"V": [], "F": [], "color": [], "n": 0})
                bucket["V"].append(Vs)
                bucket["F"].append(Fs + bucket["n"])
                bucket["color"].append(np.tile(rgb, (len(Vs), 1)))
                bucket["n"] += len(Vs)
    return [
        {"V": np.concatenate(b["V"]), "F": np.concatenate(b["F"]), "color": np.concatenate(b["color"])}
        for b in layers.values()
    ]


def run(name="preview", only=None):
    structures = catalog.load()
    layers = assemble(geometry.load_meshes(), structures, only)
    allv = np.concatenate([layer["V"] for layer in layers])
    lo, hi = allv.min(0), allv.max(0)
    out = BUILD / "renders"
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for view, azimuth in {"front": 0, "front_q": 35, "side": 90, "back_q": 145, "back": 180}.items():
        files.append(
            blender_ops.render(
                layers, out / f"{name}_{view}.png", azimuth, 6, (lo + hi) / 2, (hi[1] - lo[1]) * 1.06, (760, 900)
            )
        )
    print("\n".join(files))
    return files
