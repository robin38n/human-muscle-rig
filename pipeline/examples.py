import json

from . import anchors, fixtures, motionfile


def examples(motion, poses=None, clips=None):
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
    out = motionfile.public_form(out)
    motionfile.check(out, "examples")
    return out


def _left(value, room):
    if not isinstance(value, (dict, list)):
        return room - 1
    room -= 2 + 2 * max(len(value) - 1, 0)
    for name in value:
        if room < 0:
            break
        room = _left(value[name], room - len(name) - 4) if isinstance(value, dict) else _left(name, room)
    return room


def dumps(data, width=100):

    def one(value):
        return json.dumps(value, ensure_ascii=False)

    def out(value, depth, prefix=0):
        room = width - depth - prefix
        if isinstance(value, list) and all(type(v) is int for v in value):
            return one(value)
        if not isinstance(value, (dict, list)) or _left(value, room) >= 0:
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
    out = {}
    for name, spec in motion.written.items():
        entry = {"pose": motionfile.public_form({"poses": {name: spec}})["poses"][name]}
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


def write_fixture(path, m, motion, data):
    holds = [anchors.pose_hold(motion, name)[1] or {} for name in data["poses"]]
    resting = set().union(*(anchors.resting(hold, motion.anchors) for hold in holds))
    surfaces = {name: fixtures._surface(m.skeleton, m.layers, motion.anchors[name]) for name in sorted(resting)}
    surfaces[fixtures.FLOOR] = fixtures._surface(m.skeleton, m.layers)
    path.write_text(json.dumps({"surfaces": surfaces}) + "\n")
    path.with_name("written.json").write_text(json.dumps(written(motion, data)) + "\n")
