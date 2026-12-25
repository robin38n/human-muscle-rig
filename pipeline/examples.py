"""The example poses and clips as motion data (dist/human-muscle-rig.motion.json), and the fixture that holds the
viewer's rig to them.

The examples are written in the public form (schema/motion.schema.json), each pose resolved so that it needs
nothing else (`pose.Motion.resolved`): a template to copy, and the angles from which `Rig.solve` and `Holds` in
viewer/src/engine/ give the baked poses of the metadata.
"""

import json

import numpy as np

from . import anchors, fixtures, pose


def examples(motion, poses=None, clips=None):
    """A motion file in the public form with these poses and clips (default: every public pose and every clip), the
    poses the clips' keys name, each marked as a `step`, and the setups they use, every pose resolved."""
    poses = motion.public if poses is None else poses
    clips = list(motion.clips) if clips is None else clips
    wanted = {*poses, *(key[1] for name in clips for key in motion.clips[name]["keys"])}
    out = {
        **motion.mark,
        "poses": {
            name: {**({} if name in poses else {"step": True}), **motion.resolved(name)}
            for name in motion.poses
            if name in wanted
        },
        "clips": {name: motion.clips[name] for name in motion.clips if name in clips},
    }
    used = {entry["setup"] for k in ("poses", "clips") for entry in out[k].values() if "setup" in entry}
    out["setups"] = {
        name: {"props": [prop.describe() for prop in setup.values()]}
        for name, setup in motion.setups.items()
        if name in used
    }
    out = pose.public_form(out)
    pose.check(out, "examples")
    return out


def _left(value, room):
    """How many of `room` characters a value leaves on one line, at most: below 0 it does not fit."""
    if not isinstance(value, (dict, list)):
        return room - 1
    room -= 2 + 2 * max(len(value) - 1, 0)  # its brackets and what stands between its entries
    for name in value:
        if room < 0:
            break
        room = _left(value[name], room - len(name) - 4) if isinstance(value, dict) else _left(name, room)
    return room


def dumps(data, width=100):
    """JSON indented by one per level, with every object or list that fits in `width` characters on one line, and every
    list of whole numbers: the steps of an `effort`."""

    def one(value):
        return json.dumps(value, ensure_ascii=False)

    def out(value, depth, prefix=0):
        room = width - depth - prefix
        if isinstance(value, list) and all(type(v) is int for v in value):
            return one(value)
        if not isinstance(value, (dict, list)) or _left(value, room) >= 0:  # else its line need not be written to see
            flat = one(value)
            if not isinstance(value, (dict, list)) or len(flat) <= room:
                return flat
        pad = " " * (depth + 1)
        if isinstance(value, dict):
            names = map(one, value)
            items = [f"{pad}{k}: {out(v, depth + 1, len(k) + 2)}" for k, v in zip(names, value.values())]
        else:
            items = [f"{pad}{out(v, depth + 1)}" for v in value]
        brackets = "{}" if isinstance(value, dict) else "[]"
        return f"{brackets[0]}\n" + ",\n".join(items) + f"\n{' ' * depth}{brackets[1]}"

    return out(data, 0) + "\n"


def write(path, motion):
    path.write_text(dumps(examples(motion)), encoding="utf-8")


def written(motion, shown):
    """What the viewer needs to build a pose of a file on an example by `base` as `pipeline motion` does, on the
    examples as written: every pose as written (public form, with its `base`); for those that ship (`shown`), the pose
    as shipped, to know it again, and the angles its hanging limbs add to the written ones, by hang target."""
    out = {}
    for name, spec in motion.written.items():
        entry = {"pose": pose.public_form({"poses": {name: spec}})["poses"][name]}
        if name in shown["poses"]:
            entry["shipped"] = shown["poses"][name]
            joints = shown["poses"][name].get("angles", {})
            given = motion.angles(motion.poses[name], f"pose {name}")
            hung = {}
            for target in motion.poses[name].get("hang", ()):
                for joint in motion.skeleton.joints(target):
                    delta = {
                        rotation: round(value - given.get(joint, {}).get(rotation, 0.0), 4)
                        for rotation, value in joints.get(joint, {}).items()
                    }
                    if delta := {rotation: value for rotation, value in delta.items() if value}:
                        hung.setdefault(target, {})[joint] = delta
            if hung:
                entry["hung"] = hung
        out[name] = entry
    return out


def write_fixture(path, m, motion, clips, data):
    """What the viewer's test of the examples compares with: the pipeline's local rotations of every pose of the
    examples `data` before placement, the frames of the baked clips (build.sample_clips) at their keys that stop on a
    frame, and the surface points the poses rest with: those of the floor rule (`floor`) and those of every anchor
    held on a plane with its surface (as in fixtures.write_holds)."""
    solved = {name: np.round(motion.local(name)[0], 7).tolist() for name in data["poses"]}
    resting = set()
    for name in data["poses"]:
        for anchor, entry in (anchors.pose_hold(motion, name)[1] or {}).items():
            held = motion.anchors[anchor]
            if held.joint is None or (held.within and entry["kind"] == "plane"):
                resting.add(anchor)
    surfaces = {name: fixtures._surface(m.skeleton, m.layers, motion.anchors[name]) for name in sorted(resting)}
    surfaces[fixtures.FLOOR] = fixtures._surface(m.skeleton, m.layers)
    frames = {}
    for clip in clips:
        keys = []
        for time, name, *more in motion.clips[clip["name"]]["keys"]:
            frame = time * pose.FPS
            if (more and more[0].get("pass")) or abs(frame - round(frame)) > 1e-9:
                continue
            keys.append(
                {
                    "time": time,
                    "pose": name,
                    "rotations": np.round(clip["rotations"][round(frame)], 7).tolist(),
                    "rootTranslation": np.round(clip["root_translation"][round(frame)], 7).tolist(),
                }
            )
        frames[clip["name"]] = {"held": bool(clip["holds"]), "keys": keys}
    fixture = {"jointNames": m.skeleton.names, "solved": solved, "frames": frames, "surfaces": surfaces}
    path.write_text(json.dumps(fixture) + "\n")
    path.with_name("written.json").write_text(json.dumps(written(motion, data)) + "\n")  # the viewer's `base`
