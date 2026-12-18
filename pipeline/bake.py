"""`pipeline motion`: poses and clips from files outside the repo, baked on the built model, checked on both models and
rendered.

The files (schema/motion.schema.json, YAML or JSON) are read on top of the examples as rig/motion/ writes them, so a
pose may start from an example by `base` and a clip may name one in its keys; a name in the files replaces the
example's. Only what the files define is baked, checked and rendered, into a folder of its own, never into dist/.
"""

import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import (
    anchors,
    build,
    examples,
    lite,
    metadata,
    model,
    pose,
    timing,
)
from .paths import BODIES, BODY, BUILD, CARRIED, RIG, ROOT, dist_of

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
        "usdFile": metadata.clip_files(build.NAME, clip["name"])["usdz"],
        "dataFile": metadata.clip_files(build.NAME, clip["name"])["data"],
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
    from . import limits, verify

    outside = verify.outside_limits(motion, limits.load(motion.skeleton))
    more = f"; and {len(outside) - 5} more" if len(outside) > 5 else ""
    return not outside, "; ".join(outside[:5]) + more if outside else f"{len(motion.poses)} poses within their limits"


def stretch_paths(m):
    """{structure id: [Point]} as the build writes them to the metadata (build.py), so the command needs no dist/."""
    from . import stretch

    described = stretch.describe(m.skeleton, stretch.cached_attachments(m))
    return stretch.listed(m.skeleton, [{"id": sid, "attachments": path} for sid, path in described.items()])


def check_stance(m, motion, poses, clips, shown=None):
    """verify.stance on these poses ({name: (rotations, root translation)}) and sampled clips: feet held flat on the
    floor stay flat and in place with the knees over them, feet standing unheld do not slide."""
    from . import verify

    placed = [(f"pose {name}", q, root, anchors.pose_hold(motion, name)[1]) for name, (q, root) in poses.items()]
    baked = [(c["name"], c["rotations"], c["root_translation"], c["holds"]) for c in clips]
    not_bearing = []
    return verify.stance_detail(*verify.stance(m, motion.anchors, placed, baked, shown, not_bearing), not_bearing)


def rays_from_outside(models, frames):
    """{variant: {frame: (rays met from behind, rays)}}: rays.measured, without its store in build/verify/ and the
    faces seen."""
    from . import rays

    sk = next(iter(models.values())).skeleton
    arrays = {f"{v}_{k}": a for v, m in models.items() for k, a in zip("VJWF", rays.joined(m))}
    items = [(v, pose.skin_matrices(sk, pose.world_matrices(sk, q))) for v in models for q in frames.values()]
    counts, found = {v: {} for v in models}, rays.measure_postings(arrays, items, fronts=False)
    for (variant, _), name, (back, hit, _) in zip(items, [*frames] * len(models), found):
        counts[variant][name] = (back, hit)
    return counts


def renders(release, motion, poses, out, log):
    """Blender renders of every pose and of each clip at its `check_at` times (else at its keys), on both models, in
    out/renders/. A render whose scene is unchanged is kept; those of earlier runs that no longer apply are removed."""
    import yaml

    from . import blender_ops, cache, fixtures, render, trace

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
    code, drawn, kept = cache.code_key("blender_ops", include_lock=True), [], 0
    for variant, shown in (("full", release.rigged), ("lite", release.lite)):
        for shot in shots:
            framed = fixtures._shot(
                shot, shown, release.rigged.instances, release.rigged, release.clips, motion, width, height
            )
            layers = render.shot_layers(release, motion, framed, look, variant)
            view = (*VIEW, framed["frame"]["center"], framed["frame"]["height"], (width, height))
            path = folder / f"{shot['name']}{'' if variant == 'full' else '_lite'}.png"
            key, stamp = cache.key(layers, view, code), path.with_suffix(".key")
            with trace.aside():
                hit = cache.valid(stamp, key, path)
            if not hit:
                blender_ops.render(layers, path, *view)
                with trace.aside():
                    stamp.write_text(key)
            else:
                with trace.aside():
                    mods = cache.sources("blender_ops")
                trace.used_code(*mods)
                kept += 1
            drawn.append(path)
    for old in folder.glob("*.png"):
        if old not in drawn:
            old.unlink()
            old.with_suffix(".key").unlink(missing_ok=True)
    log(f"{len(drawn)} renders in {folder}: {len(drawn) - kept} drawn, {kept} unchanged")


@dataclass
class Solved:
    """What placing and baking a motion file hands on to its checks and renders: the names it defines, the motion
    read on top of the examples (with the poses it solved), its sampled clips and where each of its poses is placed."""

    own: dict
    motion: pose.Motion
    clips: list
    placed: dict


def run(path, out=None, blender=False, log=print):
    """Bake, check and (with `blender`) render the poses and clips of a motion file or folder; exits non-zero on a
    failed check."""
    solved, rigged, light = solve(path, out, log)
    return judge(solved, rigged, light, _out(path, out), blender, log)


def _out(path, out):
    return Path(out).expanduser().resolve() if out else BUILD / "motion" / Path(path).expanduser().resolve().stem


def models(log=print):
    """The full and the lighter model that a motion file is baked and checked on."""
    return timing.timed("model", model.build, log), timing.timed("lighter model", lite.build, log)


def solve(path, out=None, log=print):
    """The first half of `run`: the poses and clips of a motion file or folder placed and baked, baked.json,
    motion.json and the clips' files written. Returns what the second half takes (Solved) and the two models."""
    path, out = Path(path).expanduser().resolve(), _out(path, out)
    # the release files: those built for the next release, and the last release, which apps pin by their sums
    released = [ROOT / "unreleased", *(ROOT / dist_of(body).name for body in BODIES)]
    if inside := next((r for r in released if out == r.resolve() or r.resolve() in out.parents), None):
        raise SystemExit(f"the output folder must lie outside {inside.relative_to(ROOT)}/")
    try:
        own = pose.load(path, strict=True)
        if not own["poses"] and not own["clips"]:
            raise ValueError(f"{path.name}: no poses or clips")
        rigged, light = models(log)
        if CARRIED or own.get("body", BODIES[0]) != BODY:
            from . import carry

            carry.run(log)
            own = carry.motion(path, log)  # on another body than the file's, carried to it
        sk = rigged.skeleton
        every = pose.Motion(sk, [pose.examples(), own], body=pose.Body(rigged), anchors=anchors.load(sk))
        motion = every.only(own["poses"], own["clips"])
        # the rigged model stands in for the full one: the patches change cells, not the surface
        release = build.Release(rigged, rigged, light, build.sample_clips(rigged, motion), {})
        placed = {name: anchors.place_pose(rigged, motion, name) for name in own["poses"]}
        resolved = examples.examples(motion, list(own["poses"]), list(own["clips"]))
        result = baked(rigged, motion, own["poses"], release.clips, resolved["setups"])
        if motion.own_anchors:  # the file's own places, as written and in the metadata's form (DESIGN §28)
            resolved["anchors"] = motion.own_anchors
            result["anchors"] = anchors.describe(sk, anchors.parse(sk, motion.own_anchors))
    except (ValueError, KeyError, OSError) as problem:  # a file that cannot be meant: say why, without a traceback
        raise SystemExit(problem.args[0] if isinstance(problem, KeyError) else str(problem)) from None
    out.mkdir(parents=True, exist_ok=True)
    (out / "baked.json").write_text(examples.dumps(result), encoding="utf-8")
    (out / "motion.json").write_text(examples.dumps(resolved), encoding="utf-8")
    for old in out.glob(f"{build.NAME}.clip.*"):
        old.unlink()
    if release.clips:
        timing.timed("clip files", build.write_clip_files, rigged, release.clips, build.info(), out)
    log(f"{len(result['poses'])} poses and {len(result['clips'])} clips baked into {out}")
    return Solved(own, motion, release.clips, placed), rigged, light


def _models(rigged, light):
    return {"rigged": rigged, "light": light, "skeleton": rigged.skeleton, "light skeleton": light.skeleton}


def hand_on(solved, rigged, light, file):
    """What `solve` returned, written for a `judge` in another process (`taken`): the models and their skeletons
    by name, all else by value, in the same bytes whenever it holds the same values."""
    names = {id(found): name for name, found in _models(rigged, light).items()}

    class Writer(pickle.Pickler):
        def persistent_id(self, found):
            return names.get(id(found))

    with open(file, "wb") as written:
        Writer(written, protocol=5).dump(solved)


def taken(file, rigged, light):
    """What `hand_on` wrote, on these models."""
    named = _models(rigged, light)

    class Reader(pickle.Unpickler):
        def persistent_load(self, name):
            return named[name]

    with open(file, "rb") as read:
        return Reader(read).load()


def judge(solved, rigged, light, out, blender=False, log=print):
    """The second half of `run`: what `solve` placed and baked checked on both models, report.json written and, with
    `blender`, the renders; exits non-zero on a failed check."""
    from . import balance, verify

    own, motion, clips, placed = solved.own, solved.motion, solved.clips, solved.placed
    release = build.Release(rigged, rigged, light, clips, {})
    frames = {f"pose {name}": motion.local(name)[0] for name in motion.poses}
    kinds = {"pose": list(frames)}
    for clip in clips:
        kinds.setdefault("clip frame", []).extend(f"{clip['name']} frame {f}" for f in range(len(clip["times"])))
        frames.update({f"{clip['name']} frame {f}": q for f, q in enumerate(clip["rotations"])})
    held = (  # what verify.check_anchors judges: the poses and the sampled clips with their holds and setups
        [(f"pose {name}", q, root, *anchors.pose_hold(motion, name)) for name, (q, root) in placed.items()],
        [(c["name"], c["rotations"], c["root_translation"], c["holds"], c["setup"], c["loop"]) for c in clips],
    )
    # the rays and then the stretch run in their worker processes, one after the other, while this process judges the
    # checks before them
    background = ThreadPoolExecutor(1)
    counts = background.submit(rays_from_outside, {"full": rigged, "lite": light}, frames)
    stretched = background.submit(
        lambda: verify.check_stretch(rigged, clips, motion, paths=stretch_paths(rigged), poses=placed)
    )
    background.shutdown(wait=False)

    def see_through(variant):
        shown = {"full": rigged, "lite": light}[variant]
        place = lambda f: verify.see_through_place(shown, frames[f])  # noqa: E731
        return verify.check_see_through(counts.result()[variant], kinds, variant, place)

    checks = [
        ("range of motion", lambda: check_range(motion)),
        ("deformation", lambda: verify.check_deformation(rigged, clips, motion)),
        ("structures stay apart", lambda: verify.check_contacts(rigged, clips, motion)),
        ("limbs out of the trunk", lambda: verify.check_limbs(rigged, clips, motion)),
        ("anchors and props", lambda: verify.check_anchors(rigged, motion.anchors, motion.setups, *held, closed=light)),
        ("grip on a bar", lambda: verify.check_grip(rigged, motion.anchors, motion.setups, *held)),
        ("bands", lambda: verify.check_bands(rigged, motion.anchors, motion.setups, *held, light)),
        ("stance", lambda: check_stance(rigged, motion, placed, clips)),
        (
            "balance",
            lambda: balance.check(
                rigged, motion.anchors, motion.setups, *held, light, balance.keyed(motion, own["clips"])
            ),
        ),
        ("see-through", lambda: see_through("full")),
        ("deformation, lite", lambda: verify.check_deformation(light, clips, motion, verify.LITE_LIMITS)),
        (
            "anchors and props, lite",
            lambda: verify.check_anchors(rigged, motion.anchors, motion.setups, *held, light, closed=light),
        ),
        ("stance, lite", lambda: check_stance(rigged, motion, placed, clips, light)),
        ("see-through, lite", lambda: see_through("lite")),
        ("lite follows the full", lambda: verify.check_follows(rigged, light, clips, motion)),
        ("stretch", stretched.result),
    ]
    results, failed = [], 0
    for name, check in checks:
        ok, detail = timing.timed(f"check: {name}", check)
        results.append({"name": name, "ok": ok, "detail": detail})
        failed += not ok
        log(f"{'PASS' if ok else 'FAIL'}  {name:31s} {detail}")
    (out / "report.json").write_text(json.dumps(results, indent=1) + "\n")
    if blender:
        timing.timed("renders", renders, release, motion, placed, out, log)
    else:
        log("renders skipped: --blender draws them")
    if failed:
        raise SystemExit(f"{failed} check(s) failed")
    return results
