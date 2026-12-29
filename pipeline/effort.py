from . import tables
from .paths import RIG

LAYERS = ("muscles", "shell")
SIDES = ("_r", "_l")


def sides(name, ids):
    return [name] if name in ids else [name + side for side in SIDES if name + side in ids]


def twins(values):
    out = {}
    for sid, value in values.items():
        name = sid[:-2] if sid.endswith(SIDES) else sid
        out[name if all(values.get(name + side) == value for side in SIDES) else sid] = value
    return out


def check(data, instances):
    ids = {i.id for i in instances if i.structure.layer in LAYERS}
    for section in ("poses", "clips"):
        for name, spec in data[section].items():
            where, used = f"{section[:-1]} {name}", set()
            for muscle in (m for muscles in spec.get("use", {}).values() for m in muscles):
                found = set(sides(muscle, ids))
                if not found:
                    raise ValueError(f"{where}: use: {muscle!r} is no muscle")
                if found & used:
                    raise ValueError(f"{where}: use: {muscle!r} is there twice")
                used |= found
            for muscle in spec.get("effort", {}):
                if not set(sides(muscle, ids)) & used:
                    raise ValueError(f"{where}: effort: {muscle!r} is not in `use`")


def example(clip, path=RIG / "effort.yaml"):
    spec = tables.read(path)
    if (work := spec["clips"].get(clip["name"])) is None:
        return {}
    where, steps = f"rig/effort.yaml: {clip['name']}", round(clip["duration"] * spec["rate"]) + 1
    out = {}
    for sid, hardest in ((sid, t) for muscles in clip["use"].values() for sid, t in muscles.items()):
        if (course := work.get(sid, work.get(sid[:-2]))) is None:
            raise ValueError(f"{where}: {sid} is in use and not there")
        if len(course) != steps:
            raise ValueError(f"{where}: {sid} has {len(course)} steps, the clip as it is now {steps}: work it out anew")
        out[sid] = [round(hardest * share) for share in course]
    return {"use": {role: twins(muscles) for role, muscles in clip["use"].items()}, "effort": twins(out)}
