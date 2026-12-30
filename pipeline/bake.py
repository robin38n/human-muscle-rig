import json
import os
import pickle
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from . import (
    anchors,
    blender,
    build,
    check_run,
    effort,
    examples,
    kept,
    lite,
    metadata,
    model,
    motionfile,
    parallel,
    placing,
    pose,
    tables,
    timing,
    trace,
)
from .paths import BODIES, BODY, BUILD, CARRIED, RIG, ROOT, dist_of

VIEW = (35, 8)
CHECKED = (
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
    "stretch",
)


def baked_clip(skeleton, clip):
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
    return {
        "poses": {name: metadata.baked_pose(m, motion, name) for name in poses},
        "clips": [baked_clip(m.skeleton, clip) for clip in clips],
        "setups": setups,
    }


def renders(release, motion, poses, out, log):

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
    m, skin, made = release.rigged, pose.Surface(release.rigged), []

    def picture(shot, draw):
        framed = fixtures._shot(shot, m.instances, m, skin, release.clips, motion, width, height)
        layers = render.shot_layers(release, motion, framed, look)
        view = (*VIEW, framed["frame"]["center"], framed["frame"]["height"], (width, height))
        path = folder / f"{shot['name']}.png"
        return render.drawn(f"motion/{out.name}/{path.stem}", path, layers, view, draw, made)

    with blender.drawing() as draw:
        drawn = parallel.tmap(partial(picture, draw=draw), shots)
    for old in folder.glob("*.png"):
        if old not in drawn:
            old.unlink()
    log(f"{len(drawn)} renders in {folder}: {len(made)} drawn, {len(drawn) - len(made)} unchanged")


@dataclass
class Solved:
    motion: pose.Motion
    clips: list
    placed: dict


def run(path, out=None, blender=False, log=print, used=None):
    folder, lines = _out(path, out), []
    asked = [f"motion/{folder.name}", str(folder), *_files_of(Path(path).expanduser().resolve())]
    if used and not blender and kept.stands(*asked, made=_files_of(folder)):
        lines, results = kept.value(asked[0])
        for line in (*lines, f"motion unchanged: its results above are those of {folder}/report.json"):
            log(line)
        return results

    def told(line):
        lines.append(line)
        log(line)

    solved, rigged, light = solve(path, out, told)
    results = check(solved, rigged, light, folder, blender, told)
    if used and not blender:
        made = _files_of(folder)
        kept.recorded(asked[0], used, made, *asked[1:], value=(lines, results), leave=made)
    return results


def _files_of(path):
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix != ".png" and not p.name.startswith("."))


def _out(path, out):
    return Path(out).expanduser().resolve() if out else BUILD / "motion" / Path(path).expanduser().resolve().stem


@trace.once
def models():
    return timing.timed("model", model.build), timing.timed("lighter model", lite.build)


def worked_out(path, log=print):
    try:
        own = motionfile.load(path, strict=True)
        if not own["poses"] and not own["clips"]:
            raise ValueError(f"{path.name}: no poses or clips")
        rigged, light = models()
        effort.check(own, [*rigged.instances, *light.instances])
        if CARRIED or own.get("body", BODIES[0]) != BODY:
            from . import carry

            carry.run(log)
            own = carry.motion(path, log)
        sk = rigged.skeleton
        every = pose.Motion(sk, [motionfile.examples(), own], body=pose.Body(rigged), anchors=anchors.load(sk))
        motion = every.only(own["poses"], own["clips"])
        release = build.Release(rigged, rigged, light, build.sample_clips(rigged, motion), {})
        placed = {name: placing.place_pose(rigged, motion, name) for name in own["poses"]}
        resolved = examples.examples(motion, list(own["poses"]), list(own["clips"]))
        result = baked(rigged, motion, own["poses"], release.clips, resolved["setups"])
        if motion.own_anchors:
            resolved["anchors"] = motion.own_anchors
            result["anchors"] = anchors.describe(sk, anchors.parse(sk, motion.own_anchors))
    except (ValueError, KeyError, OSError) as problem:
        raise SystemExit(problem.args[0] if isinstance(problem, KeyError) else str(problem)) from None
    return Solved(motion, release.clips, placed), result, resolved


def solve(path, out=None, log=print):
    path, out = Path(path).expanduser().resolve(), _out(path, out)
    released = [ROOT / "unreleased", *(ROOT / dist_of(body).name for body in BODIES)]
    if inside := next((r for r in released if out == r.resolve() or r.resolve() in out.parents), None):
        raise SystemExit(f"the output folder must lie outside {inside.relative_to(ROOT)}/")
    solved, result, resolved = worked_out(path, log)
    rigged, light = models()
    out.mkdir(parents=True, exist_ok=True)
    (out / "baked.json").write_text(examples.dumps(result), encoding="utf-8")
    (out / "motion.json").write_text(examples.dumps(resolved), encoding="utf-8")
    for old in out.glob(f"{build.NAME}.clip.*"):
        old.unlink()
    if solved.clips:
        timing.timed("clip files", build.write_clip_files, rigged, solved.clips, build.info(), out)
    log(f"{len(result['poses'])} poses and {len(result['clips'])} clips baked into {out}")
    return solved, rigged, light


def _models(rigged, light):
    return {"rigged": rigged, "light": light, "skeleton": rigged.skeleton, "light skeleton": light.skeleton}


def hand_on(solved, rigged, light, file):
    names = {id(found): name for name, found in _models(rigged, light).items()}

    class Writer(pickle.Pickler):
        def persistent_id(self, found):
            return names.get(id(found))

    with open(file, "wb") as written:
        Writer(written, protocol=5).dump(solved)


def taken(file, rigged, light):
    named = _models(rigged, light)

    class Reader(pickle.Unpickler):
        def persistent_load(self, name):
            return named[name]

    with open(file, "rb") as read:
        return Reader(read).load()


def _again(source, threads):
    os.environ["PIPELINE_JOBS"] = str(threads)
    return source, CHECKED


def check(solved, rigged, light, out, blender=False, log=print):
    source = check_run.Placed(rigged, light, solved.motion, solved.placed, solved.clips)
    frames = len(solved.placed) + sum(len(clip["rotations"]) for clip in solved.clips)
    threads = max((os.cpu_count() or 1) // parallel.jobs(), 1)
    again = partial(_again, source, threads) if frames > check_run.WORTH_PROCESSES else None
    results, _ = check_run.run(source, CHECKED, log, again=again)
    (out / "report.json").write_text(json.dumps(results, indent=1) + "\n")
    if blender:
        release = build.Release(rigged, rigged, light, solved.clips, {})
        timing.timed("renders", renders, release, solved.motion, solved.placed, out, log)
    else:
        log("renders skipped: --blender draws them")
    if failed := sum(r["ok"] is False for r in results):
        raise SystemExit(f"{failed} check(s) failed")
    return results
