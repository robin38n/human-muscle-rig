import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import anchors, catalog, metadata, placing, pose, stretch, tables, trace
from .paths import BUILD, RIG

VERTICES_PER_LAYER = 400
TOLERANCE = 0.0005
ROLES = (*metadata.ROLES, "stretched")


def sample_times(clip):
    return clip.get("check_at") or [float(clip["times"][(len(clip["times"]) - 1) // 2])]


def _clip_pose(m, clip, time):
    frame = int(round(time * pose.FPS))
    q = clip["rotations"][frame]
    root = clip["root_translation"][frame]
    return q, root, pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))


def shot_pose(m, clips, motion, shot):
    if shot.get("pose"):
        return placing.place_pose(m, motion, shot["pose"])
    if shot.get("clip"):
        clip = next(c for c in clips if c["name"] == shot["clip"])
        frame = int(round(shot.get("time", 0.0) * pose.FPS))
        return clip["rotations"][frame], clip["root_translation"][frame]
    return np.tile(pose.IDENTITY, (len(m.skeleton.names), 1)), np.zeros(3)


def shot_setup(clips, motion, shot):
    if shot.get("pose"):
        return anchors.pose_hold(motion, shot["pose"])[0]
    if shot.get("clip"):
        return next(c for c in clips if c["name"] == shot["clip"]).get("setup")
    return None


def extent(P, setup):
    lo, hi = P.min(0), P.max(0)
    for prop in setup.values():
        low, high = prop.bounds()
        lo, hi = np.minimum(lo, low), np.maximum(hi, high)
    return lo, hi


def highlight_cells(instances, highlight, mode, surfaces=None):
    groups, ids = highlight.get("groups", ()), highlight.get("structures", ())
    also = {base for g in catalog.groups() if g["id"] in groups for base in g.get("also", ())}
    chosen = [i for i in instances if i.structure.group in groups or i.structure.id in also or i.id in ids]
    cells = {i.cell for i in chosen}
    if mode == "normal":
        if surfaces is None:
            surfaces = catalog.surfaces([i.structure for i in instances])
        cells |= {cell for i in chosen for _, cell in surfaces[i.id]}
    return sorted(cells)


def painted(cells, patches, cell_of, mode):
    cells = set(cells)
    out = set(cells)
    for p in patches:
        own = [p["covering"]] + (list(p["deep"]) if mode == "normal" else [])
        if any(cell_of.get(sid) in cells for sid in own):
            out.add(p["cell"])
    return sorted(out)


def role_color(ramps, role, intensity=1.0):
    light, full = ramps[role]["light"], ramps[role]["full"]
    return tuple(math.floor(a + (b - a) * intensity + 0.5) for a, b in zip(light, full))


def role_paint(roles, ramps, patches, cell_of, surfaces):
    by_role = []
    for role in ROLES:
        cells = {}
        for sid, intensity in (roles.get(role) or {}).items():
            for cell in (cell_of[sid], *(c for _, c in surfaces.get(sid, ()))):
                cells[cell] = max(intensity, cells.get(cell, 0.0))
        by_role.append((role, cells))
    colors = {}
    for role, cells in by_role:
        for cell, intensity in cells.items():
            colors.setdefault(cell, role_color(ramps, role, intensity))
    for p in patches:
        cover = cell_of.get(p["covering"])
        if cover in colors:
            colors[p["cell"]] = colors[cover]
    return colors


def shots(release, motion=None, attachments=None):
    m, clips = release.rigged, release.clips
    spec = tables.read(RIG / "shots.yaml")
    motion = pose.Motion.of(m) if motion is None else motion
    width, height = spec["size"]
    names = {i.id for i in m.instances}
    instances = m.instances + [i for i in release.lite.instances if i.id not in names]
    surfaces = catalog.surfaces([i.structure for i in instances])
    use = metadata.usage(instances, motion)
    paths = dict(attachments) if attachments is not None else {}
    out = {"shots": [], "lite": []}
    for variant, shown in (("shots", m), ("lite", release.lite)):
        for shot in spec.get(variant, ()):
            if shot.get("pose") and shot.get("clip"):
                raise ValueError(f"shot {shot['name']}: give a pose or a clip, not both")
            if shot.get("pose") and shot["pose"] not in motion.public:
                raise ValueError(f"shot {shot['name']}: pose {shot['pose']} is not public")
            if variant == "lite" and shot.get("mode", "normal") != "normal":
                raise ValueError(f"shot {shot['name']}: the lighter model has the normal view only")
            if (shot.get("use") or shot.get("stretched")) and shot.get("mode", "normal") != "normal":
                raise ValueError(f"shot {shot['name']}: roles are shown in the normal view only")
            if shot.get("stretched") and not paths:
                paths.update(stretch.cached_attachments(m))
            roles = _roles(shot, use, paths, m, clips, motion)
            out[variant].append({**_shot(shot, shown, instances, m, clips, motion, width, height, surfaces), **roles})
    return {
        "size": spec["size"],
        "highlightColor": spec["highlight_color"],
        "roleColors": spec["role_colors"],
        "xrayOpacity": spec["xray_opacity"],
        **out,
    }


def _roles(shot, use, paths, m, clips, motion):
    roles = {}
    if shot.get("use"):
        name = shot.get("pose") or shot.get("clip")
        roles = dict(use[0 if shot.get("pose") else 1].get(name, {}))
        if not roles:
            raise ValueError(f"shot {shot['name']}: {name} has no `use` in rig/usage.yaml")
    if shot.get("stretched"):
        q, _ = shot_pose(m, clips, motion, shot)
        found = stretch.stretched(m.skeleton, paths, q, motion)
        roles["stretched"] = {i.id: found[i.id] for i in m.instances if i.id in found}
    return {"roles": roles} if roles else {}


def _shot(shot, shown, instances, m, clips, motion, width, height, surfaces=None):
    cells = highlight_cells(instances, shot.get("highlight", {}), shot.get("mode", "normal"), surfaces)
    q, root = shot_pose(m, clips, motion, shot)
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))
    P = np.concatenate(
        [pose.skin(la.V.astype(np.float64), la.joints, la.weights, matrices) for la in shown.layers.values()]
    )
    setup = shot_setup(clips, motion, shot)
    lo, hi = extent(P, motion.setups.get(setup, {}))
    span = max(hi[1] - lo[1], (hi[0] - lo[0]) * height / width, (hi[2] - lo[2]) * height / width)
    return {
        "name": shot["name"],
        "pose": shot.get("pose"),
        "clip": shot.get("clip"),
        "time": shot.get("time", 0.0),
        "view": {"azimuth": shot["view"][0], "elevation": shot["view"][1]},
        "mode": shot.get("mode", "normal"),
        "highlightCells": cells,
        "frame": {"center": np.round((lo + hi) / 2, 5).tolist(), "height": round(float(span) * 1.08, 5)},
        **({"setup": setup} if setup else {}),
    }


def reference(m, clips):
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
                vertex_samples.append(
                    {
                        "clip": clip["name"],
                        "time": time,
                        "layer": name,
                        "indices": picks[name].tolist(),
                        "positions": np.round(pose.skinned(layer, matrices, picks[name]), 6).tolist(),
                    }
                )
    return {
        "tolerance": TOLERANCE,
        "jointNames": m.skeleton.names,
        "jointSamples": joint_samples,
        "vertexSamples": vertex_samples,
    }


def _turns(placed, given):
    return pose.qmul(placed[:, 0], pose.qconj(given[:, 0]))


FLOOR = "floor"


def _surface(skeleton, layers, anchor=None):
    own = []
    for layer in layers.values():
        if anchor is None:
            pick = np.arange(0, len(layer.V), placing.FLOOR_STEP)
        else:
            pick = anchor.skin(skeleton, layer)
        own.append((layer, pick))
    return {
        "positions": np.round(np.concatenate([la.V[o] for la, o in own]), 6).ravel().tolist(),
        "joints": np.concatenate([la.joints[o] for la, o in own]).ravel().tolist(),
        "weights": np.round(np.concatenate([la.weights[o] for la, o in own]), 6).ravel().tolist(),
    }


def write_holds(path, m, motion, clips):
    entries, regions = {"poses": {}, "clips": {}}, set()

    def needs(holds):
        for k, hold in enumerate(holds):
            regions.update(anchors.resting(hold, motion.anchors))
            if k == 0 and all(entry["kind"] == anchors.PIN for entry in hold.values()):
                regions.add(FLOOR)

    for name in motion.poses:
        hold = anchors.pose_hold(motion, name)[1]
        if hold is None:
            continue
        needs([hold])
        q, lift = motion.local(name)
        placed, root = placing.place_pose(m, motion, name)
        reach = [m.skeleton.names[j] for j in anchors.pose_reach(motion, name)]
        entries["poses"][name] = {
            "rotations": np.round(q, 7).tolist(),
            "lift": lift,
            "hold": hold,
            "turn": np.round(_turns(placed[None], q[None])[0], 9).tolist(),
            "rootTranslation": np.round(root, 7).tolist(),
            **({"reach": reach, "placed": np.round(placed, 7).tolist()} if reach else {}),
        }
    for clip in clips:
        if not clip.get("holds"):
            continue
        needs([entry["hold"] for entry in clip["holds"]])
        _, q, lift = motion.sample(clip["name"])
        reach = [
            {"time": r["time"], "reach": [m.skeleton.names[j] for j in r["reach"]]}
            for r in anchors.clip_reach(motion, clip["name"])
        ]
        entries["clips"][clip["name"]] = {
            "fps": pose.FPS,
            "holds": clip["holds"],
            "lift": np.round(lift, 7).tolist(),
            "rotations": np.round(q, 7).tolist(),
            "turns": np.round(_turns(clip["rotations"], q), 9).tolist(),
            "rootTranslation": np.round(clip["root_translation"], 7).tolist(),
            **({"reach": reach, "placed": np.round(clip["rotations"], 7).tolist()} if reach else {}),
        }
    surfaces = {name: _surface(m.skeleton, m.layers, motion.anchors.get(name)) for name in sorted(regions)}
    path.write_text(json.dumps({"jointNames": m.skeleton.names, **entries, "surfaces": surfaces}) + "\n")


def reference_path(variant):
    return BUILD / "verify" / ("reference.json" if variant == "full" else f"reference-{variant}.json")


def write(release, motion=None, attachments=None):
    out = BUILD / "verify"
    out.mkdir(parents=True, exist_ok=True)

    def write_ref(variant):
        data = reference(release.written(variant), release.clips)
        with open(reference_path(variant), "w", encoding="utf-8") as f:
            json.dump(data, f)

    with ThreadPoolExecutor(max_workers=2, initializer=trace.heirs()) as pool:
        held = ("full", "lite", "face", "complete")
        refs = [pool.submit(write_ref, variant) for variant in held]
        shot_data = shots(release, motion=motion, attachments=attachments)
        with open(out / "shots.json", "w", encoding="utf-8") as f:
            json.dump(shot_data, f, indent=1)
        for fut in refs:
            fut.result()
    return out
