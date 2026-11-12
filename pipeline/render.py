"""Reference renders of the verification shots, straight from the pipeline's own skinning (Blender Cycles)."""

import json

import numpy as np

from . import blender_ops, build, fixtures, model, pose
from .paths import BUILD

SOFT = ("muscles", "connective", "shell")


def shot_layers(m, clips, shot, spec):
    """Posed layers with palette colours for one shot."""
    if shot["clip"]:
        clip = next(c for c in clips if c["name"] == shot["clip"])
        frame = int(round(shot["time"] * pose.FPS))
        q, root = clip["rotations"][frame], clip["root_translation"][frame]
    else:
        q, root = np.tile([0.0, 0.0, 0.0, 1.0], (len(m.skeleton.names), 1)), np.zeros(3)
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))
    cells = set(shot["highlightCells"])
    solid_only = shot["mode"] in ("isolate", "xray")  # soft tissue: only highlighted structures are drawn solid
    colors = {c: tuple(spec["highlightColor"]) for c in cells}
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
    return out


def run(only=None, m=None):
    """Render every shot (or those whose name starts with `only`) to build/renders/blender/."""
    m = m or model.build()
    clips = build.sample_clips(m, pose.Motion(m.skeleton))
    spec = fixtures.shots(m, clips)
    out = BUILD / "renders" / "blender"
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for shot in spec["shots"]:
        if only and not shot["name"].startswith(only):
            continue
        files.append(
            blender_ops.render(
                shot_layers(m, clips, shot, spec),
                out / f"{shot['name']}.png",
                shot["view"]["azimuth"],
                shot["view"]["elevation"],
                shot["frame"]["center"],
                shot["frame"]["height"],
                tuple(spec["size"]),
            )
        )
    json.dump([f.split("/")[-1] for f in files], open(out / "index.json", "w"))
    print(f"{len(files)} renders in {out}")
    return files
