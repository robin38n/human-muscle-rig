"""Reference renders of the assembled model in chosen poses, straight from the pipeline's own skinning."""

import numpy as np

from . import blender_ops, model, pose
from .paths import BUILD

VIEWS = {"front": 0, "front_q": 35, "side": 90, "back_q": 145, "back": 180}
HIGHLIGHT = (214, 48, 38)


def ground_offset(m, motion, ground):
    """Root translation that puts the lowest point of the unposed figure on the floor."""
    if ground == "standing":
        return np.zeros(3)
    q = np.tile([0.0, 0.0, 0.0, 1.0], (len(m.skeleton.names), 1))
    q[0] = pose.quat(pose.GROUND[ground][:3], pose.GROUND[ground][3])
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q))
    low = min(pose.skin(layer.V, layer.joints, layer.weights, matrices)[:, 1].min() for layer in m.layers.values())
    return np.array([0.0, -low, 0.0])


def posed_layers(m, local_q, root_translation, palette, alpha=None):
    """Layers for blender_ops.render: skinned positions and per-vertex colours looked up in the palette."""
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, local_q, root_translation))
    out = []
    for name, layer in m.layers.items():
        V = pose.skin(layer.V, layer.joints, layer.weights, matrices)
        row = np.clip(np.round(layer.occlusion * (model.PALETTE_ROWS - 1)).astype(int), 0, model.PALETTE_ROWS - 1)
        color = palette[row, layer.cell.astype(int) * model.CELL_PX, :3] / 255.0
        out.append({"V": V, "F": layer.F, "color": color, "alpha": (alpha or {}).get(name, 1.0)})
    return out


def highlight_palette(m, groups=(), ids=()):
    cells = {
        i.cell: HIGHLIGHT for i in m.instances if i.structure.group in groups or i.id in ids or i.structure.id in ids
    }
    return model.palette_image(cells)


def render_pose(m, motion, pose_name, name, groups=(), ids=(), alpha=None, views=VIEWS, resolution=(640, 760)):
    local_q, ground = motion.local(pose_name)
    layers = posed_layers(m, local_q, ground_offset(m, motion, ground), highlight_palette(m, groups, ids), alpha)
    allv = np.concatenate([layer["V"] for layer in layers])
    lo, hi = allv.min(0), allv.max(0)
    out = BUILD / "renders"
    out.mkdir(parents=True, exist_ok=True)
    size = max(
        hi[1] - lo[1], (hi[0] - lo[0]) * resolution[1] / resolution[0], (hi[2] - lo[2]) * resolution[1] / resolution[0]
    )
    return blender_ops.render(
        layers, str(out / name), views, target=(lo + hi) / 2, height=size * 1.08, resolution=resolution
    )


def run():
    m = model.build()
    motion = pose.Motion(m.skeleton)
    print(f"model: {m.triangles} triangles, {len(m.instances)} structures")
    render_pose(m, motion, "rest", "rest")
    render_pose(m, motion, "rest", "rest_abs", groups=("abs", "obliques"))
    render_pose(m, motion, "crunch_top", "crunch", groups=("abs",))
    render_pose(m, motion, "side_bend_left", "sidebend", groups=("obliques",))
    render_pose(m, motion, "rest", "rest_lats", groups=("lats",))
    render_pose(m, motion, "rest", "xray", groups=("deep_core",), alpha={"muscles": 0.22, "connective": 0.5})
