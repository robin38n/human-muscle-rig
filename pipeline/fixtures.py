"""Fixtures for the runtime checks: what each renderer must show, and what the skinning must produce.

Written to build/verify/ and read by the web viewer tools and the RealityKit checker, so three
independent implementations are held to the pipeline's own reference.
"""

import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

from . import anchors, catalog, metadata, pose, stretch
from .paths import BUILD, RIG

VERTICES_PER_LAYER = 400
TOLERANCE = 0.0005  # metres
ROLES = (*metadata.ROLES, "stretched")  # in order of precedence: a structure with several shows the first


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
        return anchors.place_pose(m, motion, shot["pose"])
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
        low, high = prop.bounds()
        lo, hi = np.minimum(lo, low), np.maximum(hi, high)
    return lo, hi


def highlight_cells(instances, highlight, mode, surfaces=None):
    """Palette cells a shot paints: the chosen structures and, in the normal view, the fasciae that hide them."""
    groups, ids = highlight.get("groups", ()), highlight.get("structures", ())
    also = {base for g in catalog.groups() if g["id"] in groups for base in g.get("also", ())}
    chosen = [i for i in instances if i.structure.group in groups or i.structure.id in also or i.id in ids]
    cells = {i.cell for i in chosen}
    if mode == "normal":
        if surfaces is None:
            surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
        cells |= {cell for i in chosen for _, cell in surfaces[i.id]}
    return sorted(cells)


def painted(cells, patches, cell_of, mode):
    """`cells` and the patch cells that show them (docs/INTEGRATION.md "Patches"): in the normal view a patch shows
    the highlight of its covering or a deep structure, in isolate and x-ray it copies its covering cell.

    patches: [{cell, covering, deep}] of the metadata; cell_of: {structure id: cell}.
    """
    cells = set(cells)
    out = set(cells)
    for p in patches:
        own = [p["covering"]] + (list(p["deep"]) if mode == "normal" else [])
        if any(cell_of.get(sid) in cells for sid in own):
            out.add(p["cell"])
    return sorted(out)


def role_color(ramps, role, intensity=1.0):
    """sRGB of a role at an intensity, from its `light` colour at 0 to its `full` one at 1 (docs/INTEGRATION.md
    "Roles"), rounded half up as the viewer does."""
    light, full = ramps[role]["light"], ramps[role]["full"]
    return tuple(math.floor(a + (b - a) * intensity + 0.5) for a, b in zip(light, full))


def role_paint(roles, ramps, patches, cell_of, surfaces):
    """{cell: sRGB} of a shot's roles in the normal view (docs/INTEGRATION.md "Roles" and "Patches").

    A structure shows its first role at its intensity, and the fasciae over it (`surfaces`, {id: [(cover, cell)]})
    with it; a patch cell the strongest role among its covering and deep structures, at the highest intensity
    there. roles: {role: {structure id: intensity}}; patches: [{cell, covering, deep}]; cell_of: {id: cell}.
    """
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
        own = [cell_of.get(sid) for sid in (p["covering"], *p["deep"])]
        for role, cells in by_role:
            found = [cells[c] for c in own if c in cells]
            if found:
                colors[p["cell"]] = role_color(ramps, role, max(found))
                break
    return colors


def shots(release, motion=None, attachments=None):
    """Every shot of rig/shots.yaml: `shots` on the full model, `lite` on the lighter one (normal view only)."""
    m, clips = release.rigged, release.clips
    spec = yaml.safe_load(open(RIG / "shots.yaml", encoding="utf-8"))
    motion = pose.Motion.of(m) if motion is None else motion
    width, height = spec["size"]
    names = {i.id for i in m.instances}
    instances = m.instances + [i for i in release.lite.instances if i.id not in names]  # hands and feet
    surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
    use = metadata.usage(instances, motion)
    paths = dict(attachments) if attachments is not None else {}  # stretch paths, worked out on demand if not given
    out = {"shots": [], "lite": []}
    for variant, shown in (("shots", m), ("lite", release.lite)):
        for shot in spec.get(variant, ()):
            if shot.get("pose") and shot.get("clip"):
                raise ValueError(f"shot {shot['name']}: give a pose or a clip, not both")
            if shot.get("pose") and shot["pose"] not in motion.public:  # the other renderers take it from the metadata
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
        "propColor": spec["prop_color"],
        **out,
    }


def _roles(shot, use, paths, m, clips, motion):
    """{"roles": {role: {structure id: intensity}}} of a shot, or {}: what its pose or clip uses (`use`, as the
    metadata exports it), and with `stretched` what the pose stretches, at how far beyond the threshold."""
    roles = {}
    if shot.get("use"):
        name = shot.get("pose") or shot.get("clip")
        roles = dict(use[0 if shot.get("pose") else 1].get(name, {}))
        if not roles:
            raise ValueError(f"shot {shot['name']}: {name} has no `use` in rig/usage.yaml")
    if shot.get("stretched"):
        q, _ = shot_pose(m, clips, motion, shot)
        ratios = stretch.ratios(m.skeleton, paths, q)
        order = {i.id: n for n, i in enumerate(m.instances)}
        found = sorted((sid for sid, r in ratios.items() if r >= stretch.STRETCHED), key=order.get)
        roles["stretched"] = {sid: round(stretch.intensity(ratios[sid]), 4) for sid in found}
    return {"roles": roles} if roles else {}


def _shot(shot, shown, instances, m, clips, motion, width, height, surfaces=None):
    """One shot of the model `shown`, placed as the rigged model `m` is."""
    cells = highlight_cells(instances, shot.get("highlight", {}), shot.get("mode", "normal"), surfaces)
    # every renderer frames the same box: centre and height of the posed figure and its equipment, orthographic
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
        **({"setup": setup} if setup else {}),  # its props are in `setups` of the metadata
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


def _turns(placed, given):
    """Turn of the root (F, 4) that placement put on top of the given rotations (F, J, 4)."""
    return pose.qmul(placed[:, 0], pose.qconj(given[:, 0]))


FLOOR = "floor"  # in place of an anchor: the vertices the floor rule sets down (`pose.floor_offset`)


def _surface(skeleton, layers, anchor=None):
    """Rest positions, joints and weights of the points an anchor rests with on a plane (`Anchor.surface`), or
    without one of those the floor rule sets down."""
    own = []
    for layer in layers.values():
        if anchor is None:
            pick = np.arange(0, len(layer.V), 3)
        else:
            pick = anchors.bound_to(layer, anchor.region)
            if anchor.within:
                point = skeleton.positions[anchor.joint] + np.asarray(anchor.offset, float)
                pick &= np.linalg.norm(layer.V - point, axis=1) < anchor.within
        own.append((layer, pick))
    return {
        "positions": np.round(np.concatenate([la.V[o] for la, o in own]), 6).ravel().tolist(),
        "joints": np.concatenate([la.joints[o] for la, o in own]).ravel().tolist(),
        "weights": np.round(np.concatenate([la.weights[o] for la, o in own]), 6).ravel().tolist(),
    }


def write_holds(path, m, motion, clips):
    """Where the holds put every held pose and clip frame, for the viewer's port of the placement.

    Each entry has the rotations before placement (the root not yet turned), what holds it, and the result:
    the turn on top of the root's rotation and the root translation; where legs reach (`reach`, joint names), the
    rotations that the placement and the bent legs give as well (`placed`). Anchors that rest on a plane with their
    surface, and `floor` where a placement falls back on the floor rule, come with the points they rest with.
    """
    entries, regions = {"poses": {}, "clips": {}}, set()

    def needs(holds):
        """Note the surfaces these holds (the metadata's form, in order of time) rest with."""
        for k, hold in enumerate(holds):
            for name, entry in hold.items():
                anchor = motion.anchors[name]
                if anchor.joint is None or (anchor.within and entry["kind"] == "plane"):
                    regions.add(name)
            if k == 0 and all(entry["kind"] == anchors.PIN for entry in hold.values()):
                regions.add(FLOOR)  # no target to begin with: the floor rule places it

    for name in motion.poses:
        hold = anchors.pose_hold(motion, name)[1]
        if hold is None:
            continue
        needs([hold])
        q, lift = motion.local(name)
        placed, root = anchors.place_pose(m, motion, name)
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
    """The skinning reference of a variant's files."""
    return BUILD / "verify" / ("reference.json" if variant == "full" else f"reference-{variant}.json")


def write(release, motion=None, attachments=None):
    """The shots and both models' skinning references (build.Release) into build/verify/."""
    out = BUILD / "verify"
    out.mkdir(parents=True, exist_ok=True)

    def write_ref(variant):  # the full model's as its files hold it, with the cover over it
        data = reference(release.shipped() if variant == "full" else release.model(variant), release.clips)
        with open(reference_path(variant), "w", encoding="utf-8") as f:
            json.dump(data, f)

    with ThreadPoolExecutor(max_workers=2) as pool:
        refs = [pool.submit(write_ref, variant) for variant in ("full", "lite")]
        shot_data = shots(release, motion=motion, attachments=attachments)
        with open(out / "shots.json", "w", encoding="utf-8") as f:
            json.dump(shot_data, f, indent=1)
        for fut in refs:
            fut.result()
    return out
