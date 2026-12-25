"""The muscles that the poses and clips of motion files use (ADR 11): `use`, each by its role with its intensity, and
for a clip `effort`, how hard each works as it goes on, in percent at even steps from its first frame to its last."""

from . import tables
from .paths import RIG

LAYERS = ("muscles", "shell")  # where muscles are; shell: the lighter model's hands
SIDES = ("_r", "_l")


def sides(name, ids):
    """The structure ids that a name in a motion file stands for: itself, or without its side both; none where `ids` has
    neither."""
    return [name] if name in ids else [name + side for side in SIDES if name + side in ids]


def twins(values):
    """{structure id: value} as a motion file writes it: under one name where both sides have the same value."""
    out = {}
    for sid, value in values.items():
        name = sid[:-2] if sid.endswith(SIDES) else sid
        out[name if all(values.get(name + side) == value for side in SIDES) else sid] = value
    return out


def check(data, instances):
    """Raise a ValueError where a pose or clip of a motion file names in `use` what is no muscle of these instances or
    one muscle twice, or in `effort` one that it does not use."""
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
    """`use` and `effort` of an example clip as its motion file has them, from its entry of the metadata; {} where
    rig/effort.yaml has none of it. The file gives each muscle's work in percent of its own hardest moment, which is
    its intensity in `use`."""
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
