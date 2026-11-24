"""`pipeline motion`: poses and clips from files outside the repo, baked on the built model, checked on both models and
rendered.

The files (schema/motion.schema.json, YAML or JSON) are read on top of the examples as rig/motion/ writes them, so a
pose may start from an example by `base` and a clip may name one in its keys; a name in the files replaces the
example's. Only what the files define is baked, checked and rendered, into a folder of its own, never into dist/.
"""

import json
from pathlib import Path

import numpy as np
import yaml

from . import (
    anchors,
    build,
    cache,
    examples,
    fixtures,
    limits,
    lite,
    metadata,
    model,
    parallel,
    pose,
    rays,
    render,
    verify,
)
from .paths import BUILD, DIST, RIG, ROOT

VIEW = (35, 8)  # renders: azimuth and elevation in degrees, as rig/shots.yaml writes a view


def baked_clip(skeleton, clip):
    """A sampled clip (build.sample_clips) in the form of the metadata's clips, with its frames: for every joint that
    leaves the rest pose in some frame its rotation in each frame, and the root translation of each frame."""
    q = clip["rotations"]
    moving = [j for j, name in enumerate(skeleton.names) if (np.abs(q[:, j, 3]) < 1 - 1e-9).any()]
    return {
        "name": clip["name"],
        "duration": round(float(clip["times"][-1]), 6),
        "fps": pose.FPS,
        "frames": len(clip["times"]),
        "loop": bool(clip["loop"]),
        "usdFile": build.clip_file(clip["name"]),
        **({"setup": clip["setup"]} if clip["setup"] else {}),
        **({"holds": clip["holds"]} if clip["holds"] else {}),
        "rotations": {skeleton.names[j]: np.round(q[:, j], 6).tolist() for j in moving},
        "rootTranslation": np.round(clip["root_translation"], 6).tolist(),
    }


def baked(m, motion, poses, clips, setups):
    """What baked.json holds: these poses in the form of the metadata's poses, the sampled clips with their frames
    (`baked_clip`) and the setups (as a motion file writes them)."""
    return {
        "poses": {name: metadata.baked_pose(m, motion, name) for name in poses},
        "clips": [baked_clip(m.skeleton, clip) for clip in clips],
        "setups": setups,
    }


def check_range(motion):
    """Every angle the poses give, and the poses the clips' keys name, lies within the range of motion."""
    outside = verify.outside_limits(motion, limits.load(motion.skeleton))
    more = f"; and {len(outside) - 5} more" if len(outside) > 5 else ""
    return not outside, "; ".join(outside[:5]) + more if outside else f"{len(motion.poses)} poses within their limits"


def check_anchors(m, motion, poses, clips, shown=None):
    """verify.check_anchors on these poses ({name: (rotations, root translation)}) and sampled clips, instead of on
    what dist/ holds: held anchors on their targets, the body (that of `shown`, default `m`) out of props and floor."""
    sk = m.skeleton
    body = verify.Surface(shown or m)
    worst = dict.fromkeys(verify.HOLD_LIMITS, (0.0, ""))
    beyond, frames, with_holds = [], 0, 0

    def judge(where, q, root, setup, held):
        nonlocal frames, with_holds
        found, off = verify.against_props(m, body, q, root, motion.setups.get(setup, {}), held)
        for measure, (metres, what) in found.items():
            if metres > worst[measure][0]:
                worst[measure] = (metres, f"{where}: {what}")
        beyond.extend(f"{where}: {what}" for what in off)
        frames += 1
        with_holds += bool(held)

    for name, (q, root) in poses.items():
        setup, hold = anchors.pose_hold(motion, name)
        hold = {a: h for a, h in (hold or {}).items() if h["kind"] != anchors.PIN}
        targets = anchors.held(hold, motion.anchors)
        held = [(anchor, target, hold[anchor.name]["prop"]) for anchor, target in targets.items()]
        judge(f"pose {name}", q, root, setup, held)
    for clip in clips:
        rotations, root = clip["rotations"], clip["root_translation"]
        held = anchors.held_frames(sk, m.layers, rotations, root, clip["holds"], motion.anchors)
        for f in range(len(rotations)):
            judge(f"{clip['name']} frame {f}", rotations[f], root[f], clip["setup"], held[f])
        if clip["loop"]:
            ends = [body.posed(pose.skin_matrices(sk, pose.world_matrices(sk, rotations[f], root[f]))) for f in (0, -1)]
            apart = float(np.linalg.norm(ends[1] - ends[0], axis=1).max())
            if apart > worst["loop"][0]:
                worst["loop"] = (apart, f"{clip['name']} ends away from where it began")
    problems = beyond[:5] + [
        f"{worst[measure][1]} by {worst[measure][0] * 1000:.1f} mm (limit {limit * 1000:g})"
        for measure, limit in verify.HOLD_LIMITS.items()
        if worst[measure][0] > limit
    ]

    def mm(measure):
        return f"{worst[measure][0] * 1000:.1f} mm" + (f" ({worst[measure][1]})" if worst[measure][0] >= 5e-5 else "")

    detail = f"{with_holds} of {frames} poses and frames held"
    if with_holds:
        detail += f"; anchors at most {mm('miss')} off, held tissue {mm('gap')} away and {mm('pressed')} pressed in"
    detail += f"; body at most {mm('sunk')} into a prop or the floor; loops close to {mm('loop')}"
    return not problems, "; ".join(problems + [detail])


def check_stance(m, motion, poses, clips, shown=None):
    """verify.stance on these poses ({name: (rotations, root translation)}) and sampled clips: feet held flat on the
    floor stay flat and in place with the knees over them, feet standing unheld do not slide."""
    placed = [(f"pose {name}", q, root, anchors.pose_hold(motion, name)[1]) for name, (q, root) in poses.items()]
    baked = [(c["name"], c["rotations"], c["root_translation"], c["holds"]) for c in clips]
    return verify.stance_detail(*verify.stance(m, motion.anchors, placed, baked, shown))


def rays_from_outside(models, frames):
    """{variant: {frame: (rays met from behind, rays)}}: rays.measured, without its store in build/verify/."""
    sk = next(iter(models.values())).skeleton
    arrays = {f"{v}_{k}": a for v, m in models.items() for k, a in zip("VJWF", rays.joined(m))}
    items = [(v, pose.skin_matrices(sk, pose.world_matrices(sk, q))) for v in models for q in frames.values()]
    counts = {v: {} for v in models}
    with parallel.shared(**arrays) as folder:
        results = parallel.imap(rays._measure, items, rays._attach, (folder,))
        for (variant, _), name, (back, hit, _) in zip(items, [*frames] * len(models), results):
            counts[variant][name] = (back, hit)
    return counts


def renders(release, motion, poses, out, log):
    """Blender renders of every pose and of each clip at its `check_at` times (else at its keys), on both models, in
    out/renders/. A render whose scene is unchanged is kept; those of earlier runs that no longer apply are removed."""
    from . import blender_ops

    spec = yaml.safe_load(open(RIG / "shots.yaml", encoding="utf-8"))
    look = {"highlightColor": spec["highlight_color"], "roleColors": spec["role_colors"],
            "xrayOpacity": spec["xray_opacity"], "propColor": spec["prop_color"]}  # fmt: skip
    width, height = spec["size"]
    shots = [{"name": f"pose_{name}", "pose": name, "view": VIEW} for name in poses]
    for clip in release.clips:
        times = motion.clips[clip["name"]].get("check_at") or [key[0] for key in motion.clips[clip["name"]]["keys"]]
        for frame in dict.fromkeys(min(round(t * pose.FPS), len(clip["times"]) - 1) for t in times):
            shots.append({"name": f"{clip['name']}_frame_{frame}", "clip": clip["name"], "time": frame / pose.FPS,
                          "view": VIEW})  # fmt: skip
    folder = out / "renders"
    folder.mkdir(parents=True, exist_ok=True)
    code, drawn, kept = [*cache.sources("blender_ops"), ROOT / "uv.lock"], [], 0
    for variant, shown in (("full", release.rigged), ("lite", release.lite)):
        for shot in shots:
            framed = fixtures._shot(
                shot, shown, release.rigged.instances, release.rigged, release.clips, motion, width, height
            )
            layers = render.shot_layers(release, motion, framed, look, variant)
            view = (*VIEW, framed["frame"]["center"], framed["frame"]["height"], (width, height))
            path = folder / f"{shot['name']}{'' if variant == 'full' else '_lite'}.png"
            key, stamp = cache.key(layers, view, *code), path.with_suffix(".key")
            if not cache.valid(stamp, key, path):
                blender_ops.render(layers, path, *view)
                stamp.write_text(key)
            else:
                kept += 1
            drawn.append(path)
    for old in folder.glob("*.png"):
        if old not in drawn:
            old.unlink()
            old.with_suffix(".key").unlink(missing_ok=True)
    log(f"{len(drawn)} renders in {folder}: {len(drawn) - kept} drawn, {kept} unchanged")


def run(path, out=None, blender=False, log=print):
    """Bake, check and (with `blender`) render the poses and clips of a motion file or folder; exits non-zero on a
    failed check."""
    path = Path(path).expanduser().resolve()
    out = Path(out).expanduser().resolve() if out else BUILD / "motion" / path.stem
    if out == DIST.resolve() or DIST.resolve() in out.parents:
        raise SystemExit("the output folder must lie outside dist/")
    try:
        own = pose.load(path, strict=True)
        if not own["poses"] and not own["clips"]:
            raise ValueError(f"{path.name}: no poses or clips")
        rigged, light = model.build(log), lite.build(log)
        sk = rigged.skeleton
        every = pose.Motion(sk, [RIG / "motion", path], body=pose.Body(rigged), anchors=anchors.load(sk))
        motion = every.only(own["poses"], own["clips"])
        # the rigged model stands in for the full one: the patches change cells, not the surface
        release = build.Release(rigged, rigged, light, build.sample_clips(rigged, motion), {})
        placed = {name: anchors.place_pose(rigged, motion, name) for name in own["poses"]}
        resolved = examples.examples(motion, list(own["poses"]), list(own["clips"]))
        result = baked(rigged, motion, own["poses"], release.clips, resolved["setups"])
    except (ValueError, KeyError, OSError) as problem:  # a file that cannot be meant: say why, without a traceback
        raise SystemExit(problem.args[0] if isinstance(problem, KeyError) else str(problem)) from None
    out.mkdir(parents=True, exist_ok=True)
    (out / "baked.json").write_text(examples.dumps(result), encoding="utf-8")
    (out / "motion.json").write_text(examples.dumps(resolved), encoding="utf-8")
    for old in (out / "clips").glob("*.usdz"):
        old.unlink()
    if release.clips:
        build.write_clip_files(rigged, release.clips, build.info(), out)
    log(f"{len(result['poses'])} poses and {len(result['clips'])} clips baked into {out}")

    clips = release.clips
    frames = {f"pose {name}": motion.local(name)[0] for name in motion.poses}
    kinds = {"pose": list(frames)}
    for clip in clips:
        kinds.setdefault("clip frame", []).extend(f"{clip['name']} frame {f}" for f in range(len(clip["times"])))
        frames.update({f"{clip['name']} frame {f}": q for f, q in enumerate(clip["rotations"])})
    counts = {}

    def see_through(variant):
        if not counts:
            counts.update(rays_from_outside({"full": rigged, "lite": light}, frames))
        return verify.check_see_through(counts[variant], kinds, variant)

    checks = [
        ("range of motion", lambda: check_range(motion)),
        ("deformation", lambda: verify.check_deformation(rigged, clips, motion)),
        ("structures stay apart", lambda: verify.check_contacts(rigged, clips, motion)),
        ("limbs out of the trunk", lambda: verify.check_limbs(rigged, clips, motion)),
        ("anchors and props", lambda: check_anchors(rigged, motion, placed, clips)),
        ("stance", lambda: check_stance(rigged, motion, placed, clips)),
        ("see-through", lambda: see_through("full")),
        ("deformation, lite", lambda: verify.check_deformation(light, clips, motion, verify.LITE_LIMITS)),
        ("anchors and props, lite", lambda: check_anchors(rigged, motion, placed, clips, light)),
        ("stance, lite", lambda: check_stance(rigged, motion, placed, clips, light)),
        ("see-through, lite", lambda: see_through("lite")),
        ("lite follows the full", lambda: verify.check_follows(rigged, light, clips, motion)),
    ]
    results, failed = [], 0
    for name, check in checks:
        ok, detail = check()
        results.append({"name": name, "ok": ok, "detail": detail})
        failed += not ok
        log(f"{'PASS' if ok else 'FAIL'}  {name:31s} {detail}")
    (out / "report.json").write_text(json.dumps(results, indent=1) + "\n")
    if blender:
        renders(release, motion, placed, out, log)
    else:
        log("renders skipped: --blender draws them")
    if failed:
        raise SystemExit(f"{failed} check(s) failed")
    return results
