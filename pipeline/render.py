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
        q = clip["rotations"][int(round(shot["time"] * pose.FPS))]
        root = clip["root_translation"]
    else:
        q, root = np.tile([0.0, 0.0, 0.0, 1.0], (len(m.skeleton.names), 1)), np.zeros(3)
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))
    cells = set(shot["highlightCells"])
    lifted = sorted(cells) if shot["mode"] == "isolate" else ()
    palette = model.palette_image({c: tuple(spec["highlightColor"]) for c in cells}, lifted)
    out = []
    for name, layer in m.layers.items():
        row = np.clip(np.round(layer.occlusion * (model.PALETTE_ROWS - 1)).astype(int), 0, model.PALETTE_ROWS - 1)
        color = palette[row, layer.cell.astype(int) * model.CELL_PX, :3] / 255.0
        F = layer.F
        if shot["mode"] == "isolate" and name in SOFT:
            F = F[np.isin(layer.cell[F[:, 0]], list(cells))]
        alpha = spec["xrayOpacity"] if shot["mode"] == "xray" and name in SOFT else 1.0
        V = pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, matrices)
        out.append({"V": V, "F": F, "color": color, "alpha": alpha})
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
