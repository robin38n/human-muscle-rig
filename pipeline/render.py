"""Reference renders of the verification shots, straight from the pipeline's own skinning (Blender Cycles)."""

import json

import numpy as np

from . import build, cache, catalog, fixtures, model, pose
from .paths import BUILD, ROOT

SOFT = ("muscles", "connective", "shell")


def shot_layers(release, motion, shot, spec, variant="full", patches=()):
    """Posed layers with palette colours for one shot, and the equipment it stands on or hangs from.

    The figure is placed as the rigged model is; `patches` (the metadata's) take the highlight by the patch rule.
    """
    m = release.model(variant)
    q, root = fixtures.shot_pose(release.rigged, release.clips, motion, shot)
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))
    instances = release.rigged.instances + release.lite.instances
    cell_of = {i.id: i.cell for i in instances}
    cells = set(fixtures.painted(shot["highlightCells"], patches, cell_of, shot["mode"]))
    solid_only = shot["mode"] in ("isolate", "xray")  # soft tissue: only highlighted structures are drawn solid
    colors = {}
    if shot.get("roles"):  # normal view only: the fasciae over a structure take its role too
        surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
        colors = fixtures.role_paint(shot["roles"], spec["roleColors"], patches, cell_of, surfaces)
    colors |= {c: tuple(spec["highlightColor"]) for c in cells}
    palette = model.palette_image(colors, sorted(cells) if solid_only else ())
    out = []
    for name, layer in m.layers.items():
        row = np.clip(np.round(layer.occlusion * (model.PALETTE_ROWS - 1)).astype(int), 0, model.PALETTE_ROWS - 1)
        color = palette[row, layer.cell.astype(int) * model.CELL_PX, :3] / 255.0
        V = pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, matrices)
        if solid_only and name in SOFT:
            lit = np.isin(layer.cell[layer.F[:, 0]], list(cells))
            out.append({"V": V, "F": layer.F[lit], "color": color, "alpha": 1.0})
            if shot["mode"] == "xray":  # everything else as a translucent veil
                out.append({"V": V, "F": layer.F[~lit], "color": color, "alpha": spec["xrayOpacity"]})
        else:
            out.append({"V": V, "F": layer.F, "color": color, "alpha": 1.0})
    return out + prop_layers(motion.setups.get(shot.get("setup"), {}), spec["propColor"])


def prop_layers(setup, color):
    """The props of a setup, {id: Prop}, as solid layers of one colour (sRGB 0-255)."""
    out = []
    for prop in setup.values():
        V, F = prop.mesh()
        out.append({"V": V, "F": F, "color": np.tile(np.array(color) / 255.0, (len(V), 1)), "alpha": 1.0})
    return out


def run(only=None, release=None, draw=True):
    """Blender reference renders of every shot (or those whose name starts with `only`) in build/renders/blender/,
    those of the lighter model (`lite` in rig/shots.yaml) beside them.

    They are a check, not an export: a shot whose scene is unchanged keeps its render. With `draw` off, Blender
    does not run at all and renders that no longer match their scene are removed, so nothing shows an old one.
    """
    release = release or build.models()
    motion = pose.Motion.of(release.rigged)
    spec = fixtures.shots(release)
    patches = build.listed_patches(release.patches)
    out = BUILD / "renders" / "blender"
    out.mkdir(parents=True, exist_ok=True)
    code = [*cache.sources("blender_ops"), ROOT / "uv.lock"]
    files, unchanged, removed = [], 0, 0
    for variant, shots in (("full", spec["shots"]), ("lite", spec["lite"])):
        for shot in shots:
            if only and not shot["name"].startswith(only):
                continue
            layers = shot_layers(release, motion, shot, spec, variant, patches)
            view = (
                shot["view"]["azimuth"],
                shot["view"]["elevation"],
                shot["frame"]["center"],
                shot["frame"]["height"],
                tuple(spec["size"]),
            )
            path = out / f"{shot['name']}.png"
            key, stamp = cache.key(layers, view, *code), path.with_suffix(".key")
            if cache.valid(stamp, key, path):
                files.append(str(path))
                unchanged += 1
            elif draw:
                from . import blender_ops  # loaded only when something is drawn

                files.append(blender_ops.render(layers, path, *view))
                stamp.write_text(key)
            else:
                removed += path.exists()
                path.unlink(missing_ok=True)
                stamp.unlink(missing_ok=True)
    json.dump([f.split("/")[-1] for f in files], open(out / "index.json", "w"))
    drawn = len(files) - unchanged
    note = "" if draw else f"; Blender skipped (--blender draws), {removed} outdated removed"
    print(f"{len(files)} renders in {out}: {drawn} drawn, {unchanged} unchanged{note}")
    return files
