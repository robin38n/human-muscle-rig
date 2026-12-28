"""`pipeline motion`: poses and clips from files outside the repo, baked on the built model, checked on both models and
rendered.

The files (schema/motion.schema.json, YAML or JSON) are read on top of the examples as rig/motion/ writes them, so a
pose may start from an example by `base` and a clip may name one in its keys; a name in the files replaces the
example's. Only what the files define is baked, checked and rendered, into a folder of its own, never into dist/.
"""

import itertools
import json
import pickle
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from . import (
    anchors,
    build,
    check_run,
    effort,
    examples,
    lite,
    metadata,
    model,
    motionfile,
    parallel,
    placing,
    pose,
    record,
    tables,
    timing,
    trace,
)
from .paths import BODIES, BODY, BUILD, CARRIED, RIG, ROOT, dist_of

VIEW = (35, 8)  # renders: azimuth and elevation in degrees, as rig/shots.yaml writes a view
CHECKED = (  # the check run over placed motion: the release's checks except those that judge the model (ADR 15)
    "range of motion",
    "deformation",
    "structures stay apart",
    "broad muscles lie close",
    "limbs out of the trunk",
    "anchors and props",
    "grip on a bar",
    "bands",
    "stance",
    "balance",
    "see-through",
    "deformation, lite",
    "anchors and props, lite",
    "stance, lite",
    "see-through, lite",
    "lite follows the full",
    "stretch",
)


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


def renders(release, motion, poses, out, log):
    """Blender renders of every pose and of each clip at its `check_at` times (else at its keys), on both models, in
    out/renders/. A render whose scene is unchanged is kept; those of earlier runs that no longer apply are removed."""

    from . import fixtures, render

    spec = tables.read(RIG / "shots.yaml")
    look = {"highlightColor": spec["highlight_color"], "roleColors": spec["role_colors"],
            "xrayOpacity": spec["xray_opacity"]}  # fmt: skip
    width, height = spec["size"]
    shots = [{"name": f"pose_{name}", "pose": name, "view": VIEW} for name in poses]
    for clip in release.clips:
        times = motion.clips[clip["name"]].get("check_at") or [key[0] for key in motion.clips[clip["name"]]["keys"]]
        for frame in dict.fromkeys(min(round(t * pose.FPS), len(clip["times"]) - 1) for t in times):
            shots.append({"name": f"{clip['name']}_frame_{frame}", "clip": clip["name"], "time": frame / pose.FPS,
                          "view": VIEW})  # fmt: skip
    folder = out / "renders"
    folder.mkdir(parents=True, exist_ok=True)
    made = []

    def picture(one, draw):
        variant, shot = one
        m = release.model(variant)
        framed = fixtures._shot(shot, m, release.rigged.instances, release.rigged, release.clips, motion, width, height)
        layers = render.shot_layers(release, motion, framed, look, variant)
        view = (*VIEW, framed["frame"]["center"], framed["frame"]["height"], (width, height))
        path = folder / f"{shot['name']}{'' if variant == 'full' else '_lite'}.png"
        return render.drawn(f"motion/{out.name}/{path.stem}", path, layers, view, draw, made)

    with render.drawing() as draw:
        drawn = parallel.tmap(partial(picture, draw=draw), itertools.product(("full", "lite"), shots))
    for old in folder.glob("*.png"):
        if old not in drawn:
            old.unlink()
    log(f"{len(drawn)} renders in {folder}: {len(made)} drawn, {len(drawn) - len(made)} unchanged")


@dataclass
class Solved:
    """What placing and baking a motion file hands on to its checks and renders: the motion read on top of the examples,
    cut to what the file defines (pose.Motion.only) and with the poses it solved, its sampled clips and where each of
    its poses is placed."""

    motion: pose.Motion
    clips: list
    placed: dict


def run(path, out=None, blender=False, log=print):
    """Bake, check and (with `blender`) render the poses and clips of a motion file or folder; exits non-zero on a
    failed check."""
    solved, rigged, light = solve(path, out, log)
    return check(solved, rigged, light, _out(path, out), blender, log)


def _out(path, out):
    return Path(out).expanduser().resolve() if out else BUILD / "motion" / Path(path).expanduser().resolve().stem


@trace.once
def models():
    """The full and the lighter model that motion files are baked and checked on, the same for all of a process."""
    return timing.timed("model", model.build), timing.timed("lighter model", lite.build)


def solve(path, out=None, log=print):
    """The first half of `run`: the poses and clips of a motion file or folder placed and baked, baked.json,
    motion.json and the clips' files written. Returns what the second half takes (Solved) and the two models."""
    path, out = Path(path).expanduser().resolve(), _out(path, out)
    # the release files: those built for the next release, and the last release, which apps pin by their sums
    released = [ROOT / "unreleased", *(ROOT / dist_of(body).name for body in BODIES)]
    if inside := next((r for r in released if out == r.resolve() or r.resolve() in out.parents), None):
        raise SystemExit(f"the output folder must lie outside {inside.relative_to(ROOT)}/")
    try:
        own = motionfile.load(path, strict=True)
        if not own["poses"] and not own["clips"]:
            raise ValueError(f"{path.name}: no poses or clips")
        rigged, light = models()
        effort.check(own, [*rigged.instances, *light.instances])
        if CARRIED or own.get("body", BODIES[0]) != BODY:
            from . import carry

            carry.run(log)
            own = carry.motion(path, log)  # on another body than the file's, carried to it
        sk = rigged.skeleton
        every = pose.Motion(sk, [motionfile.examples(), own], body=pose.Body(rigged), anchors=anchors.load(sk))
        motion = every.only(own["poses"], own["clips"])
        # the rigged model stands in for the full one: the patches change cells, not the surface
        release = build.Release(rigged, rigged, light, build.sample_clips(rigged, motion), {})
        placed = {name: placing.place_pose(rigged, motion, name) for name in own["poses"]}
        resolved = examples.examples(motion, list(own["poses"]), list(own["clips"]))
        result = baked(rigged, motion, own["poses"], release.clips, resolved["setups"])
        if motion.own_anchors:  # the file's own places, as written and in the metadata's form (ADR 28)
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
    return Solved(motion, release.clips, placed), rigged, light


def _models(rigged, light):
    return {"rigged": rigged, "light": light, "skeleton": rigged.skeleton, "light skeleton": light.skeleton}


def hand_on(solved, rigged, light, file):
    """What `solve` returned, written for a `check` in another process (`taken`): the models and their skeletons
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


def check(solved, rigged, light, out, blender=False, log=print):
    """The second half of `run`: the check run over what `solve` placed and baked (check_run.Placed), report.json and
    values.json (record.write) written and, with `blender`, the renders; exits non-zero on a failed check."""
    source = check_run.Placed(rigged, light, solved.motion, solved.placed, solved.clips)
    results, values = check_run.run(source, CHECKED, log)
    (out / "report.json").write_text(json.dumps(results, indent=1) + "\n")
    record.write(values, out / "values.json")
    if blender:
        release = build.Release(rigged, rigged, light, solved.clips, {})
        timing.timed("renders", renders, release, solved.motion, solved.placed, out, log)
    else:
        log("renders skipped: --blender draws them")
    if failed := sum(r["ok"] is False for r in results):
        raise SystemExit(f"{failed} check(s) failed")
    return results
