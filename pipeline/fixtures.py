"""Fixtures for the runtime checks: what each renderer must show, and what the skinning must produce.

Written to build/verify/ and read by the web viewer tools and the RealityKit checker, so three
independent implementations are held to the pipeline's own reference.
"""

import json

import numpy as np
import yaml

from . import catalog, pose
from .paths import BUILD, RIG

SAMPLE_TIMES = {"crunch": [0.5, 1.0, 1.7], "side_bend": [0.6, 1.2, 3.6]}
VERTICES_PER_LAYER = 400
TOLERANCE = 0.0005  # metres


def _clip_pose(m, clip, time):
    frame = int(round(time * pose.FPS))
    q = clip["rotations"][frame]
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, clip["root_translation"]))
    return q, matrices


def highlight_cells(instances, highlight, mode):
    """Palette cells a shot paints: the chosen structures and, in the normal view, the fasciae that hide them."""
    groups, ids = highlight.get("groups", ()), highlight.get("structures", ())
    chosen = [i for i in instances if i.structure.group in groups or i.id in ids]
    cells = {i.cell for i in chosen}
    if mode == "normal":
        surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
        cells |= {cell for i in chosen for _, cell in surfaces[i.id]}
    return sorted(cells)


def shots(m, clips):
    spec = yaml.safe_load(open(RIG / "shots.yaml", encoding="utf-8"))
    by_name = {clip["name"]: clip for clip in clips}
    width, height = spec["size"]
    out = []
    for shot in spec["shots"]:
        cells = highlight_cells(m.instances, shot.get("highlight", {}), shot.get("mode", "normal"))
        # every renderer frames the same box: centre and height of the posed figure, orthographic
        if shot.get("clip"):
            _, matrices = _clip_pose(m, by_name[shot["clip"]], shot.get("time", 0.0))
            P = np.concatenate(
                [pose.skin(la.V.astype(np.float64), la.joints, la.weights, matrices) for la in m.layers.values()]
            )
        else:
            P = np.concatenate([la.V for la in m.layers.values()])
        lo, hi = P.min(0), P.max(0)
        span = max(hi[1] - lo[1], (hi[0] - lo[0]) * height / width, (hi[2] - lo[2]) * height / width)
        out.append(
            {
                "name": shot["name"],
                "clip": shot.get("clip"),
                "time": shot.get("time", 0.0),
                "view": {"azimuth": shot["view"][0], "elevation": shot["view"][1]},
                "mode": shot.get("mode", "normal"),
                "highlightCells": cells,
                "frame": {"center": np.round((lo + hi) / 2, 5).tolist(), "height": round(float(span) * 1.08, 5)},
            }
        )
    return {
        "size": spec["size"],
        "highlightColor": spec["highlight_color"],
        "xrayOpacity": spec["xray_opacity"],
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
        for time in SAMPLE_TIMES.get(clip["name"], [0.0]):
            q, matrices = _clip_pose(m, clip, time)
            joint_samples.append(
                {
                    "clip": clip["name"],
                    "time": time,
                    "rotations": np.round(q, 7).tolist(),
                    "rootTranslation": np.round(clip["root_translation"], 7).tolist(),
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
