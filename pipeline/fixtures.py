"""Fixtures for the runtime checks: what each renderer must show, and what the skinning must produce.

Written to build/verify/ and read by the web viewer tools and the RealityKit checker, so three
independent implementations are held to the pipeline's own reference.
"""

import json

import numpy as np
import yaml

from . import anchors, catalog, pose
from .paths import BUILD, RIG

VERTICES_PER_LAYER = 400
TOLERANCE = 0.0005  # metres


def sample_times(clip):
    """Seconds at which the skinning checks compare a clip: those it lists as `check_at`, else its middle frame."""
    return clip.get("check_at") or [float(clip["times"][(len(clip["times"]) - 1) // 2])]


def _clip_pose(m, clip, time):
    frame = int(round(time * pose.FPS))
    q = clip["rotations"][frame]
    root = clip["root_translation"][frame]
    return q, root, pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))


def shot_pose(m, clips, motion, shot):
    """Joint rotations and root translation a shot shows: a named pose, a clip at a time, or the rest pose."""
    if shot.get("pose"):
        return motion.local(shot["pose"])[0], anchors.place_pose(m, motion, shot["pose"])
    if shot.get("clip"):
        clip = next(c for c in clips if c["name"] == shot["clip"])
        frame = int(round(shot.get("time", 0.0) * pose.FPS))
        return clip["rotations"][frame], clip["root_translation"][frame]
    return np.tile(pose.IDENTITY, (len(m.skeleton.names), 1)), np.zeros(3)


def shot_setup(clips, motion, shot):
    """Name of the equipment a shot shows: that of its pose or its clip, or None."""
    if shot.get("pose"):
        return anchors.pose_hold(motion, shot["pose"])[0]
    if shot.get("clip"):
        return next(c for c in clips if c["name"] == shot["clip"]).get("setup")
    return None


def extent(P, setup):
    """Corners (low, high) of the box round posed points (n, 3) and the props of a setup, {id: Prop}."""
    lo, hi = P.min(0), P.max(0)
    for prop in setup.values():
        lo, hi = np.minimum(lo, prop.at - prop.half), np.maximum(hi, prop.at + prop.half)
    return lo, hi


def highlight_cells(instances, highlight, mode):
    """Palette cells a shot paints: the chosen structures and, in the normal view, the fasciae that hide them."""
    groups, ids = highlight.get("groups", ()), highlight.get("structures", ())
    also = {base for g in catalog.groups() if g["id"] in groups for base in g.get("also", ())}
    chosen = [i for i in instances if i.structure.group in groups or i.structure.id in also or i.id in ids]
    cells = {i.cell for i in chosen}
    if mode == "normal":
        surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
        cells |= {cell for i in chosen for _, cell in surfaces[i.id]}
    return sorted(cells)


def shots(m, clips):
    spec = yaml.safe_load(open(RIG / "shots.yaml", encoding="utf-8"))
    motion = pose.Motion.of(m)
    width, height = spec["size"]
    out = []
    for shot in spec["shots"]:
        if shot.get("pose") and shot.get("clip"):
            raise ValueError(f"shot {shot['name']}: give a pose or a clip, not both")
        if shot.get("pose") and shot["pose"] not in motion.public:  # the other renderers take it from the metadata
            raise ValueError(f"shot {shot['name']}: pose {shot['pose']} is not public")
        cells = highlight_cells(m.instances, shot.get("highlight", {}), shot.get("mode", "normal"))
        # every renderer frames the same box: centre and height of the posed figure and its equipment, orthographic
        q, root = shot_pose(m, clips, motion, shot)
        matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))
        P = np.concatenate(
            [pose.skin(la.V.astype(np.float64), la.joints, la.weights, matrices) for la in m.layers.values()]
        )
        setup = shot_setup(clips, motion, shot)
        lo, hi = extent(P, motion.setups.get(setup, {}))
        span = max(hi[1] - lo[1], (hi[0] - lo[0]) * height / width, (hi[2] - lo[2]) * height / width)
        out.append(
            {
                "name": shot["name"],
                "pose": shot.get("pose"),
                "clip": shot.get("clip"),
                "time": shot.get("time", 0.0),
                "view": {"azimuth": shot["view"][0], "elevation": shot["view"][1]},
                "mode": shot.get("mode", "normal"),
                "highlightCells": cells,
                "frame": {"center": np.round((lo + hi) / 2, 5).tolist(), "height": round(float(span) * 1.08, 5)},
                **({"setup": setup} if setup else {}),  # its props are in `setups` of the metadata
            }
        )
    return {
        "size": spec["size"],
        "highlightColor": spec["highlight_color"],
        "xrayOpacity": spec["xray_opacity"],
        "propColor": spec["prop_color"],
        "shots": out,
    }


def reference(m, clips):
    """Skinned vertex positions and joint rotations at sampled clip times."""
    rng = np.random.default_rng(0)
    picks = {
        name: np.sort(rng.choice(len(layer.V), min(VERTICES_PER_LAYER, len(layer.V)), replace=False))
        for name, layer in m.layers.items()
    }
    vertex_samples, joint_samples = [], []
    for clip in clips:
        for time in sample_times(clip):
            q, root, matrices = _clip_pose(m, clip, time)
            joint_samples.append(
                {
                    "clip": clip["name"],
                    "time": time,
                    "rotations": np.round(q, 7).tolist(),
                    "rootTranslation": np.round(root, 7).tolist(),
                }
            )
            for name, layer in m.layers.items():
                idx = picks[name]
                P = pose.skin(layer.V[idx].astype(np.float64), layer.joints[idx], layer.weights[idx], matrices)
                vertex_samples.append(
                    {
                        "clip": clip["name"],
                        "time": time,
                        "layer": name,
                        "indices": idx.tolist(),
                        "positions": np.round(P, 6).tolist(),
                    }
                )
    return {
        "tolerance": TOLERANCE,
        "jointNames": m.skeleton.names,
        "jointSamples": joint_samples,
        "vertexSamples": vertex_samples,
    }


def write(m, clips):
    out = BUILD / "verify"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(shots(m, clips), open(out / "shots.json", "w"), indent=1)
    json.dump(reference(m, clips), open(out / "reference.json", "w"))
    return out
