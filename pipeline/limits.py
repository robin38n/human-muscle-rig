"""What a body can take, from rig/limits.yaml (ADR 22): the range of each rotation (`load`), what the rotations leave
each other (`rules`) and the shapes that keep its parts out of each other (`contact`), the last two as the metadata has
them (`described`: `jointRules`, `contact`).

`Together` asks poses for all three: what a pose lies outside of (`outside`), how far one rotation may go with the
others as they are (`room`) and which allowed pose lies near one that is not (`settled`).
viewer/src/engine/limits.ts does the same from the metadata, and both answer the same cases,
tests/data/joint_rules.json.
"""

import functools
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from . import pose
from .paths import RIG

PATH = RIG / "limits.yaml"
LEVELS = ("easy", "limit")
SIDES = ("_r", "_l")
ENDS = ("min", "max")
ARM = ("lift", "plane", "turn", "rhythm")  # what the rules take of an arm beside its rotations (`Together.arm`)
ARM_JOINTS = ("upper_arm", "forearm", "hand")  # the joints an arm's own angles are measured by
FAR = 360.0  # degrees up to which a term of `per` is written out as a table: no sum of rotations lies beyond
RANGE, CONTACT = "range", "contact"  # what a pose can lie outside of beside the rules, which have names of their own
SLACK = 1e-6  # degrees or metres past an end that count as on it
STEP = 1.5  # degrees between the values `room` looks at before it closes in on an end
CLOSE = 1e-3  # degrees within which it finds the end
SECTIONS = ("limits", "together", "contact")

_yaml_cache = {}  # sha256 bytes: parsed dict
_loaded_cache = {}  # (what, skeleton sig, sha256 bytes): what `load`, `rules` or `contact` made of it


def _raw(path):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).digest()
    hit = _yaml_cache.get(digest)
    if hit is not None:
        return hit, digest
    data = yaml.safe_load(raw.decode("utf-8"))
    if unknown := set(data) - set(SECTIONS):
        raise ValueError(f"limits: unknown section {sorted(unknown)[0]!r}")
    if len(_yaml_cache) > 16:
        _yaml_cache.clear()
    _yaml_cache[digest] = data
    return data, digest


def _kept(what, skeleton, path, make):
    data, digest = _raw(path)
    # what the file is read against: the joints' rotations and, for the shapes, where the joints lie
    axes_sig = tuple((n, tuple(skeleton.axes.get(n, ()))) for n in skeleton.names)
    key = (what, axes_sig, skeleton.body, skeleton.positions.tobytes(), digest)
    if key not in _loaded_cache:
        made = make(data)
        if len(_loaded_cache) > 16:
            _loaded_cache.clear()
        _loaded_cache[key] = made
    return _loaded_cache[key]


def load(skeleton, path=PATH):
    """{joint name: {rotation name: {"limit": [low, high], "easy": [low, high]}}}, twins and chains spelled out. What a
    joint has of its own goes before what its chain gives it."""

    def make(data):
        out, given = {}, {}  # given: how many joints the entry stands for that gave a joint its range
        for target, rotations in data["limits"].items():
            joints = skeleton.joints(target)
            for joint in joints:
                for name, ranges in rotations.items():
                    if name not in skeleton.axes[joint]:
                        raise ValueError(f"limits: {joint} has no rotation {name!r}")
                    low, high = ranges["limit"]
                    easy_low, easy_high = ranges["easy"]
                    if not low <= easy_low <= 0 <= easy_high <= high:
                        raise ValueError(f"limits: {joint}.{name} needs limit <= easy <= 0 <= easy <= limit")
                    before = given.get((joint, name))
                    if before == len(joints):
                        raise ValueError(f"limits: {joint}.{name} is given twice")
                    if before is None or len(joints) < before:
                        out.setdefault(joint, {})[name] = {"limit": [low, high], "easy": [easy_low, easy_high]}
                        given[(joint, name)] = len(joints)
        return out

    return _kept("ranges", skeleton, path, make)


def spans(skeleton, path=PATH):
    """{target: {rotation: {"limit": [low, high], "easy": [low, high]}}} by the names a pose uses: each chain, whose
    ends are those of its joints summed, twins by their common name, and every other joint."""
    ranges, out = load(skeleton, path), {}
    chained = {joint for joints in skeleton.chains.values() for joint in joints}
    for target in [*skeleton.chains, *(joint for joint in skeleton.names if joint not in chained)]:
        joints = skeleton.joints(target)
        if target[-2:] in SIDES:
            target = target[:-2]
            if target in out:
                continue
        elif any(joint[-2:] in SIDES for joint in joints):  # a chain of both hands: the ends of one of its joints
            joints = joints[:1]
        for rotation in ranges.get(joints[0], {}):
            own = [ranges[joint][rotation] for joint in joints]
            out.setdefault(target, {})[rotation] = {v: [sum(r[v][k] for r in own) for k in (0, 1)] for v in LEVELS}
    return out


def shared(skeleton, target, rotation, degrees, path=PATH):
    """What a pose writes for a rotation of a target of `spans`: the angle itself, or for a chain, whose joints differ,
    a list that gives each its share of the way to its own end."""
    joints = skeleton.chains.get(target, ())
    if not joints or joints[0][-2:] in SIDES:
        return degrees
    ranges = load(skeleton, path)
    ends = [ranges[joint][rotation]["limit"][degrees > 0] for joint in joints]
    return [degrees * end / sum(ends) for end in ends]


def arms(skeleton):
    """The upper arms whose own angles (ARM) the rules can take."""
    return [ARM_JOINTS[0] + side for side in SIDES if all(joint + side in skeleton.names for joint in ARM_JOINTS)]


def arm_bones(skeleton, arm):
    """Of an upper arm in the rest pose: the way it points and, square to it, the way the forearm bent to 90 points."""
    shoulder, elbow, wrist = (skeleton.index(joint + arm[-2:]) for joint in ARM_JOINTS)
    bone = skeleton.positions[elbow] - skeleton.positions[shoulder]
    bone = bone / np.linalg.norm(bone)
    bend = pose.quat(skeleton.axes[skeleton.names[elbow]]["flexion"], 90)
    fore = pose.qrotate(bend, skeleton.positions[wrist] - skeleton.positions[elbow])
    fore = fore - (fore @ bone) * bone
    return bone, fore / np.linalg.norm(fore)


class _Names:
    """The rotations the rules name, on one skeleton."""

    def __init__(self, skeleton):
        self.skeleton = skeleton
        self.arms = arms(skeleton)

    def joints(self, target, rotation, side):
        """The joints of `target` on a side (all of them that have none), each with the rotation."""
        try:
            named = self.skeleton.joints(target)
        except KeyError as problem:
            raise ValueError(problem.args[0]) from None
        named = [j for j in named if not side or j[-2:] not in SIDES or j.endswith(side)]
        for joint in named:
            known = (*self.skeleton.axes.get(joint, ()), *(ARM if joint in self.arms else ()))
            if rotation not in known:
                raise ValueError(f"{joint} has no rotation {rotation!r}")
        return named

    def sum(self, text, side):
        """{"joint.rotation": weight} of `a.x + b.y`; a chain stands for the sum of its joints, `-a.x` for the turn the
        other way."""
        out = {}
        for term in str(text).split(" + "):
            name = term.strip()
            target, _, rotation = name.removeprefix("-").rpartition(".")
            for joint in self.joints(target, rotation, side):
                key = f"{joint}.{rotation}"
                out[key] = out.get(key, 0) + (-1 if name.startswith("-") else 1)
        return out

    def each(self, text, side):
        """One {"joint.rotation": 1} for each joint of a chain, else the one of `sum`."""
        target, _, rotation = str(text).rpartition(".")
        if " + " not in str(text) and target in self.skeleton.chains:
            return [{f"{joint}.{rotation}": 1} for joint in self.joints(target, rotation, side)]
        return [self.sum(text, side)]

    def paired(self, texts):
        """Whether any of these names a joint with a twin, so that the rule holds for each side."""
        targets = [t.strip().removeprefix("-").rpartition(".")[0] for text in texts for t in str(text).split(" + ")]
        return any(j[-2:] in SIDES for t in targets for j in self.joints_of(t))

    def joints_of(self, target):
        try:
            return self.skeleton.joints(target)
        except KeyError as problem:
            raise ValueError(problem.args[0]) from None


def _levels(value, where):
    """{level: value} of a number for both levels, or of {easy, limit}; `easy` may be missing."""
    if not isinstance(value, dict):
        return dict.fromkeys(LEVELS, value)
    if "limit" not in value or set(value) - set(LEVELS):
        raise ValueError(f"{where} needs `limit` and may have `easy`")
    return {level: value[level] for level in LEVELS if level in value}


def _table(by, at, values, where):
    """An end, or a part of one, as the metadata has it: read off `at` by the sums `by` (none: a number by itself),
    straight lines between the entries."""
    for grid in at:
        if len(grid) < 2 or any(b <= a for a, b in zip(grid, grid[1:])):
            raise ValueError(f"{where}: `at` has to grow from entry to entry")
    shape = tuple(len(grid) for grid in at)
    for level, value in values.items():
        if np.shape(value) != shape:
            raise ValueError(f"{where}: `{level}` needs {' x '.join(map(str, shape)) or 'one'} value(s)")
    return {"by": by, "at": at, **values}


def _inside(tables, end, where):
    """Refuses an end whose easy value lies beyond its limit somewhere."""
    for table in tables:
        if "easy" in table:
            past = np.asarray(table["easy"], float) - np.asarray(table["limit"], float)
            if ((past if end == "max" else -past) > SLACK).any():
                raise ValueError(f"{where}: the easy end lies outside the limit")


def _part(names, spec, of, side, where):
    """A rotation or a sum of them and its ends."""
    by = spec.get("by")
    axes = [] if by is None else [names.sum(b, side) for b in (by if isinstance(by, list) else [by])]
    at = [] if by is None else (spec["at"] if isinstance(by, list) else [spec["at"]])
    part = {"of": of}
    for end in ENDS:
        if end not in spec:
            continue
        block = dict(spec[end])
        per = block.pop("per", {})
        tables = [_table(axes, at, _levels(block, f"{where}.{end}"), f"{where}.{end}")]
        for term, slope in per.items():
            slopes = {k: v for k, v in _levels(slope, f"{where}.{end}.per").items() if k in block}
            rising = {level: [0, round(FAR * s, 6)] for level, s in slopes.items()}
            tables.append(_table([names.sum(term, side)], [[0, FAR]], rising, f"{where}.{end}.per"))
        _inside(tables, end, f"{where}.{end}")
        part[end] = tables
    if len(part) == 1:
        raise ValueError(f"{where} needs `min` or `max`")
    return part


def _half_axes(names, ranges, spec, key, side, where):
    """A part of an oval: a rotation and the ends of its own range, less what another rotation takes away."""
    joint, _, rotation = key.rpartition(".")
    own = ranges.get(joint, {}).get(rotation)
    if own is None:
        raise ValueError(f"{where}: {key} has no range, so an oval has no half-axis there")
    part = {"of": {key: 1}}
    lost = [cut for name, cut in spec.get("less", {}).items() if {key: 1} in names.each(name, side)]
    if len(lost) > 1:
        raise ValueError(f"{where}: {key} is cut twice")
    for k, end in enumerate(ENDS):
        values = {level: own[level][k] for level in LEVELS}
        if not lost:
            part[end] = [_table([], [], values, where)]
            continue
        cut, by = lost[0], names.sum(lost[0]["by"], side)
        shares, taken = np.array(cut["at"], float), np.array(cut["lost"], float)
        if len(shares) != len(taken) or (taken < 0).any() or (taken >= 1).any():
            raise ValueError(f"{where}: `lost` needs a share of 0 up to 1 for each entry of `at`")
        grids = {}
        for level in LEVELS:  # a share of the way to the end of the other rotations, in degrees at this level
            low, high = (sum(ranges[j.rpartition(".")[0]][j.rpartition(".")[2]][level][e] for j in by) for e in (0, 1))
            grids[level] = np.where(shares < 0, -shares * low, shares * high)
        at = np.unique(np.concatenate(list(grids.values())))
        cuts = {level: v * (1 - np.interp(at, grids[level], taken)) for level, v in values.items()}
        cuts = {level: [round(float(x), 6) for x in v] for level, v in cuts.items()}
        part[end] = [_table([by], [[round(float(x), 6) for x in at]], cuts, where)]
    return part


RULE = {"of", "by", "at", "min", "max", "until", "oval", "less"}  # what an entry of `together` may say


def rules(skeleton, path=PATH):
    """The rules of `together` as the metadata has them (`jointRules.rules`): one entry for each side and each joint of
    a chain, every name spelled out.

    {"name", "parts": [{"of": {"joint.rotation": weight}, "min": [table], "max": [table]}], "until": {level: degrees},
    "period": 360}. A table gives {"by": [{"joint.rotation": weight}], "at": [[degrees]], "easy", "limit"}, and an end
    is the sum of its tables. One part: the sum `of` lies between its ends (with `period`, taken round the circle; from
    `until` on it is not asked). Several: each over its end on the side it lies on, squared, they add up to 1 at most.
    """

    def make(data):
        names, ranges, out = _Names(skeleton), load(skeleton, path), []
        for name, spec in (data.get("together") or {}).items():
            where = f"together: {name}"
            if unknown := set(spec) - RULE:
                raise ValueError(f"{where}: unknown entry {sorted(unknown)[0]!r}")
            if ("oval" in spec) == ("of" in spec):
                raise ValueError(f"{where} needs `of` or `oval`")
            try:
                by = spec.get("by", [])
                texts = [*(spec["oval"] if "oval" in spec else [spec["of"]]), *(by if isinstance(by, list) else [by])]
                for side in SIDES if names.paired(texts) else ("",):
                    if "oval" in spec:
                        joints = [names.each(text, side) for text in spec["oval"]]
                        if len({len(keys) for keys in joints}) != 1:
                            raise ValueError("an oval's rotations are of the same joints")
                        for keys in zip(*joints):
                            parts = [_half_axes(names, ranges, spec, next(iter(k)), side, where) for k in keys]
                            out.append({"name": name, "parts": parts})
                        continue
                    for of in names.each(spec["of"], side):
                        rule = {"name": name, "parts": [_part(names, spec, of, side, where)]}
                        if "until" in spec:
                            rule["until"] = _levels(spec["until"], f"{where}.until")
                        if any(key.endswith(".turn") for key in of):
                            rule["period"] = 360
                        out.append(rule)
            except ValueError as problem:
                said = problem.args[0]
                raise ValueError(said if said.startswith(where) else f"{where}: {said}") from None
        return out

    return _kept("rules", skeleton, path, make)


SHAPE = {"joint", "ends", "both", "along", "from", "to", "radius"}  # what an entry of `contact.shapes` may say


def contact(skeleton, path=PATH):
    """The shapes of the skeleton's body and how far they may overlap, as the metadata has them (`contact`):
    {"shapes": [{"name", "joint", "ends", "radius"}], "pairs": [{"overlap": metres, "of": [[name, name]]}]}, those of a
    limb with their side."""

    def make(data):
        spec = data.get("contact")
        if not spec:
            return {"shapes": [], "pairs": []}
        given = {**spec["shapes"], **(spec.get("bodies") or {}).get(skeleton.body, {})}
        shapes, limb = [], {}
        for name, shape in given.items():
            if unknown := set(shape) - SHAPE:
                raise ValueError(f"contact: {name}: unknown entry {sorted(unknown)[0]!r}")
            for side in SIDES if "along" in shape or shape.get("both") else ("",):
                if "along" in shape:
                    a, b = (skeleton.positions[skeleton.index(j + side)] for j in shape["along"])
                    joint = shape["along"][0] + side
                    ends = [a + share * (b - a) for share in (shape["from"], shape["to"])]
                else:
                    joint = shape["joint"] + ("" if shape["joint"] in skeleton.names else side)
                    ends = np.array(shape["ends"], float) * [-1.0 if side == SIDES[1] else 1.0, 1.0, 1.0]
                if top := _limb(skeleton, joint):
                    limb[name + side] = top
                if not shape["radius"] > 0:
                    raise ValueError(f"contact: {name} needs a radius")
                shapes.append({"name": name + side, "joint": joint, "radius": shape["radius"],
                               "ends": [[round(float(x), 6) for x in end] for end in ends]})  # fmt: skip
        known = {s["name"] for s in shapes}

        def named(name):
            found = [n for n in (name, name + "_r", name + "_l") if n in known]
            if not found:
                raise ValueError(f"contact: no shape called {name!r}")
            return found

        pairs = {}
        for some, others, metres in spec["allow"]:
            for name in some:
                for other in others:
                    own = other.startswith("own ")
                    for a in named(name):
                        for b in named(other.removeprefix("own ")):
                            same = a in limb and b in limb and limb[a] == limb[b]
                            if a != b and same == own:
                                pairs.setdefault(frozenset((a, b)), metres)
        order = {s["name"]: i for i, s in enumerate(shapes)}
        groups = {}
        for pair, metres in pairs.items():
            groups.setdefault(metres, []).append(sorted(pair, key=order.get))
        return {
            "shapes": shapes,
            "pairs": [{"overlap": m, "of": sorted(p, key=lambda p: [order[n] for n in p])} for m, p in groups.items()],
        }

    return _kept("contact", skeleton, path, make)


def _limb(skeleton, joint):
    """The first joint of the limb (`limbs` in joints.yaml) that a joint hangs on."""
    tops = {j for name in (skeleton.config or {}).get("limbs") or {} for j in skeleton.joints(name)}
    j = skeleton.index(joint)
    while j >= 0 and skeleton.names[j] not in tops:
        j = skeleton.parents[j]
    return skeleton.names[j] if j >= 0 else None


def described(skeleton, path=PATH):
    """The metadata's `jointRules` ({"arms": {upper arm: {"bone", "fore"}}, "rules"}: the arms' directions that
    `Together.arm` measures by) and `contact`; nothing for a skeleton without rules or shapes."""
    ruled, touching = rules(skeleton, path), contact(skeleton, path)
    measured = {
        arm: {name: pose.rounded(v) for name, v in zip(("bone", "fore"), arm_bones(skeleton, arm))}
        for arm in arms(skeleton)
    }
    return {
        **({"jointRules": {"arms": measured, "rules": ruled}} if ruled else {}),
        **({"contact": touching} if touching["shapes"] else {}),
    }


class Breach(NamedTuple):
    """What a pose lies outside of: a rotation's own range ("range"), a rule by its name, or two shapes that overlap too
    far ("contact"); the rotations or the shapes it is about; and by how much, in degrees or, for shapes, in metres."""

    rule: str
    of: tuple
    by: float

    def __str__(self):
        if self.rule == CONTACT:
            return f"{self.of[1]} {self.by * 1000:.0f} mm too deep in {self.of[0]}"
        of = " with ".join(self.of)
        return f"{of} {self.by:.1f} past its {'range' if self.rule == RANGE else f'end by {self.rule}'}"


class _Table:
    """An end of a rule, or a part of one, ready to be read for many poses at once."""

    def __init__(self, table, column):
        self.by = [([column[key] for key in by], np.array(list(by.values()), float)) for by in table["by"]]
        self.at = [np.array(grid, float) for grid in table["at"]]
        self.values = {level: np.array(table[level], float) for level in LEVELS if level in table}

    def read(self, X, level):
        values = self.values[level]
        if not self.by:
            return values
        found = [X[:, columns] @ weights for columns, weights in self.by]
        if len(found) == 1:
            return np.interp(found[0], self.at[0], values)
        (i, s), (j, t) = (_between(x, grid) for x, grid in zip(found, self.at))
        before = (1 - t) * values[i, j] + t * values[i, j + 1]
        return (1 - s) * before + s * ((1 - t) * values[i + 1, j] + t * values[i + 1, j + 1])


def _between(x, grid):
    """The entry of a grid that each value comes after, and its share of the way to the next; held at both ends."""
    k = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    return k, np.clip((x - grid[k]) / (grid[k + 1] - grid[k]), 0, 1)


def _about(axis, degrees):
    """Quaternions (N, 4) of turns about one axis."""
    half = np.radians(np.asarray(degrees, float))[..., None] / 2
    return np.concatenate([np.sin(half) * axis, np.cos(half)], axis=-1)


def _cross(a, b):
    return np.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _apart(a, a_end, b, b_end):
    """The distance between two segments, for arrays of them (..., 3)."""
    along, across, off = a_end - a, b_end - b, a - b
    aa, bb, ab = _dot(along, along), _dot(across, across), _dot(along, across)
    ao, bo = _dot(along, off), _dot(across, off)
    det = aa * bb - ab * ab
    level = det < 1e-12  # parallel: any point of the first will do
    s = np.where(level, 0.0, np.clip((ab * bo - ao * bb) / np.where(level, 1.0, det), 0, 1))
    t = (ab * s + bo) / bb
    s = np.where(t < 0, np.clip(-ao / aa, 0, 1), np.where(t > 1, np.clip((ab - ao) / aa, 0, 1), s))
    t = np.clip(t, 0, 1)
    return np.linalg.norm(off + s[..., None] * along - t[..., None] * across, axis=-1)


def _three(axes, R):
    """The two ways (N, 2, 3) to write each rotation matrix as turns in degrees about three axes, the first outermost.
    A rotation out of their reach (axes that are not square to each other) gets the nearest middle turn."""
    a, b, c = (np.asarray(axis, float) for axis in axes)
    fixed = (a @ b) * (b @ c)
    x, y = a @ c - fixed, a @ np.cross(b, c)
    turned = R @ c
    lean = np.arccos(np.clip((turned @ a - fixed) / np.hypot(x, y), -1, 1))
    middle = np.arctan2(y, x) + np.stack([lean, -lean], axis=-1)
    inner = pose.qmat(_about(b, np.degrees(middle)))
    v, w = inner @ c, turned[:, None]
    outer = np.arctan2(_cross(v, w) @ a, _dot(v, w) - (v @ a) * (w @ a))
    left = np.swapaxes(pose.qmat(_about(a, np.degrees(outer))) @ inner, -1, -2) @ R[:, None]
    side = np.cross(c, np.eye(3)[np.argmin(np.abs(c))])
    side /= np.linalg.norm(side)
    last = np.arctan2(_cross(np.broadcast_to(side, v.shape), left @ side) @ c, (left @ side) @ side)
    return (np.degrees(np.stack([outer, middle, last], axis=-1)) + 180) % 360 - 180


class Together:
    """The ranges, the rules and the shapes of a skeleton's body, asked of poses: named angles,
    {joint: {rotation: degrees}} with chains and twins spelled out (pose.Motion.angles), or the rotations of frames.

    `terms` lists all that is asked, each as (rule, what it is about), in the order of the columns of `excess` and
    `excess_of`: how far each pose lies past it, in degrees or for shapes in metres, below 0 inside.
    """

    def __init__(self, skeleton, path=PATH):
        self.skeleton = sk = skeleton
        self.ranges, self.rules, self.contact = load(sk, path), rules(sk, path), contact(sk, path)
        self.rhythm = (sk.config or {}).get("drivers", {}).get("shoulder_rhythm")
        self.arms = {arm: arm_bones(sk, arm) for arm in arms(sk)}
        named = [f"{joint}.{rotation}" for joint in sk.names for rotation in sk.axes.get(joint, ())]
        self.column = {key: k for k, key in enumerate(named + [f"{arm}.{what}" for arm in self.arms for what in ARM])}
        ranged = [(joint, rotation) for joint in sk.names for rotation in self.ranges.get(joint, ())]
        self._ranged = [self.column[f"{joint}.{rotation}"] for joint, rotation in ranged]
        self._ends = {
            level: np.array([self.ranges[joint][rotation][level] for joint, rotation in ranged], float).reshape(-1, 2)
            for level in LEVELS
        }
        self._parts = [[self._ready(part) for part in rule["parts"]] for rule in self.rules]
        shapes = self.contact["shapes"]
        place = {shape["name"]: k for k, shape in enumerate(shapes)}
        self._joint = [sk.index(shape["joint"]) for shape in shapes]
        self._axis = np.array([np.array(s["ends"]) - sk.positions[j] for s, j in zip(shapes, self._joint)])
        self._radius = np.array([shape["radius"] for shape in shapes], float)
        pairs = [(place[a], place[b], entry["overlap"]) for entry in self.contact["pairs"] for a, b in entry["of"]]
        self._a, self._b = (np.array([pair[k] for pair in pairs], int) for k in (0, 1))
        self._overlap = np.array([pair[2] for pair in pairs], float)
        self._needed = sorted({j for joint in self._joint for j in self._up(joint)})
        self.terms = (
            [(RANGE, (f"{joint}.{rotation}",)) for joint, rotation in ranged]
            + [(rule["name"], tuple(key for part in rule["parts"] for key in part["of"])) for rule in self.rules]
            + [(CONTACT, (shapes[a]["name"], shapes[b]["name"])) for a, b, _ in pairs]
        )

    def _up(self, joint):
        """A joint and those it hangs from."""
        while joint >= 0:
            yield joint
            joint = self.skeleton.parents[joint]

    def _ready(self, part):
        """Of a rule's part: the columns and weights of its sum, and the tables of its ends."""
        ends = ([_Table(table, self.column) for table in part.get(end, ())] for end in ENDS)
        return [self.column[key] for key in part["of"]], np.array(list(part["of"].values()), float), *ends

    # ---- poses as rows: the named rotations and the arms' own angles

    def rows(self, poses):
        """(N, K): the values of poses given by named angles."""
        X = np.zeros((len(poses), len(self.column)))
        for n, angles in enumerate(poses):
            for joint, rotations in angles.items():
                for rotation, degrees in rotations.items():
                    X[n, self.column[f"{joint}.{rotation}"]] = degrees
        return self._measured(X)

    def _compose(self, joint, X):
        """The rotations (N, 4) that the named rotations of a joint give."""
        q = np.tile(pose.IDENTITY, (len(X), 1))
        for rotation, axis in self.skeleton.axes[joint].items():
            degrees = X[:, self.column[f"{joint}.{rotation}"]]
            if degrees.any():
                q = pose.qmul(q, _about(axis, degrees))
        return q

    def _measured(self, X, turned=None):
        """`X` with the arms' own angles worked out, from the named rotations or from the arms' rotations against the
        chest."""
        for arm in self.arms:
            q = self._compose(arm, X) if turned is None else turned[arm]
            first = self.column[f"{arm}.{ARM[0]}"]
            X[:, first : first + len(ARM)] = self.arm(arm, q)
        return X

    def arm(self, arm, q):
        """(N, 4): lift, plane, turn and rhythm (ARM) of an upper arm turned by `q` (N, 4) against the chest.

        In the mirror a left arm is a right one. Hanging straight down or straight up, where the plane is open, it is
        read as out to the side, and the turn from there.
        """
        bone, fore = self.arms[arm]
        mirror = np.array([-1.0 if arm.endswith(SIDES[1]) else 1.0, 1.0, 1.0])
        R = pose.qmat(q)
        u, f = (R @ bone) * mirror, (R @ fore) * mirror
        level = np.stack([u[:, 2], np.zeros(len(u)), -u[:, 0]], axis=-1)  # square to the arm: the vertical x u
        length = np.linalg.norm(level, axis=1, keepdims=True)
        upright = length < 1e-6
        level = np.where(upright, [0.0, 0.0, 1.0], level / np.where(upright, 1.0, length))
        lift = np.arccos(np.clip(-u[:, 1], -1, 1))
        plane = np.where(upright[:, 0], 0.0, np.arctan2(u[:, 2], -u[:, 0]))
        turn = np.arctan2(_dot(f, _cross(u, level)), _dot(f, level))
        rhythm = pose.rhythm(self.rhythm, bone * mirror, u) if self.rhythm else np.zeros(len(u))
        return np.stack([np.degrees(lift), np.degrees(plane), np.degrees(turn), rhythm], axis=-1)

    # ---- how far past each term

    def excess(self, poses, level="limit"):
        """(N, terms) of poses given by named angles."""
        X = self.rows(poses)
        return self._past(X, self._turns(X), level)

    def excess_of(self, q, level="limit"):
        """(N, terms) of frames given by their joint rotations (N, joints, 4), everything the sampler adds included."""
        return self._past(self.named(q), {j: q[:, j] for j in self._needed}, level)

    def _past(self, X, turns, level):
        low, high = self._ends[level].T
        own = X[:, self._ranged]
        columns = [np.maximum(low - own, own - high)]
        for rule, parts in zip(self.rules, self._parts):
            columns.append(self._past_rule(rule, parts, X, level)[:, None])
        return np.concatenate([*columns, *([self._overlaps(turns)] if len(self._overlap) else [])], axis=1)

    @staticmethod
    def _past_rule(rule, parts, X, level):
        outside, share, far = np.full(len(X), -np.inf), 0.0, 0.0
        for columns, weights, low, high in parts:
            value = X[:, columns] @ weights
            low, high = (
                sum(table.read(X, level) for table in end) if end and level in end[0].values else None
                for end in (low, high)
            )
            if len(parts) > 1:
                share = share + (value / np.where(value > 0, high, low)) ** 2
                far = far + value**2
                continue
            if rule.get("period") and low is not None and high is not None:
                middle = (low + high) / 2
                value = middle + (value - middle + rule["period"] / 2) % rule["period"] - rule["period"] / 2
            if low is not None:
                outside = np.maximum(outside, low - value)
            if high is not None:
                outside = np.maximum(outside, value - high)
            if level in rule.get("until", {}):
                outside = np.where(value >= rule["until"][level], -np.inf, outside)
        if len(parts) > 1:  # along the line from the middle through the pose, how far past the oval's edge
            far, share = np.sqrt(far), np.sqrt(share)
            outside = np.where(share > 0, far - far / np.where(share > 0, share, 1.0), -np.inf)
        return outside

    # ---- the shapes

    def _turns(self, X):
        """{joint: rotations (N, 4)} of the joints that carry shapes, with what the shoulder rhythm adds."""
        sk = self.skeleton
        turns = {j: self._compose(sk.names[j], X) for j in self._needed}
        for arm in self.arms if self.rhythm else ():
            turned, side, carried = X.copy(), arm[-2:], np.tile(pose.IDENTITY, (len(X), 1))
            girdle = []
            for target, part in self.rhythm["split"].items():
                joint, _, rotation = target.partition(".")
                turned[:, self.column[f"{joint}{side}.{rotation}"]] += part * X[:, self.column[f"{arm}.rhythm"]]
                girdle.append(sk.index(joint + side))
            for j in sorted(set(girdle)):
                turns[j] = self._compose(sk.names[j], turned)
                carried = pose.qmul(carried, turns[j])
            turns[sk.index(arm)] = pose.qmul(pose.qconj(carried), turns[sk.index(arm)])
        return turns

    def _overlaps(self, turns):
        """(N, pairs) of the shapes: how much farther than they may two of them overlap."""
        sk, R, P = self.skeleton, {}, {}
        for j in self._needed:  # parents come before their children
            local, parent = pose.qmat(turns[j]), sk.parents[j]
            if parent < 0:
                R[j], P[j] = local, np.zeros((len(local), 3))
            else:
                R[j], P[j] = R[parent] @ local, P[parent] + R[parent] @ (sk.positions[j] - sk.positions[parent])
        ends = np.stack([(axis @ np.swapaxes(R[j], 1, 2)) + P[j][:, None] for j, axis in zip(self._joint, self._axis)])
        a, a_end, b, b_end = (ends[of][:, :, k] for of in (self._a, self._b) for k in (0, 1))
        near = (self._radius[self._a] + self._radius[self._b] - self._overlap)[:, None]
        return (near - _apart(a, a_end, b, b_end)).T

    # ---- frames: the named rotations read back from the joints' rotations

    def named(self, q):
        """(N, K): the rows of frames given by their joint rotations (N, joints, 4)."""
        sk = self.skeleton
        X, against_chest = np.zeros((len(q), len(self.column))), {}
        driven = {} if not self.rhythm else {
            (target.partition(".")[0] + arm[-2:], target.partition(".")[2]): (arm, part)
            for arm in self.arms
            for target, part in self.rhythm["split"].items()
        }  # fmt: skip
        for arm in self.arms:
            carried = np.tile(pose.IDENTITY, (len(q), 1))
            for j in sorted({sk.index(joint) for joint, _ in driven if joint.endswith(arm[-2:])}):
                carried = pose.qmul(carried, q[:, j])
            against_chest[arm] = pose.qmul(carried, q[:, sk.index(arm)])
        self._measured(X, against_chest)
        for j, joint in enumerate(sk.names):
            if sk.axes.get(joint):
                columns = [self.column[f"{joint}.{rotation}"] for rotation in sk.axes[joint]]
                X[:, columns] = self._read(joint, against_chest.get(joint, q[:, j]))
        for (joint, rotation), (arm, part) in driven.items():  # what the rhythm adds is not the blade's own
            X[:, self.column[f"{joint}.{rotation}"]] -= part * X[:, self.column[f"{arm}.rhythm"]]
        return X

    def _read(self, joint, q):
        """(N, rotations): the angles that give a joint its rotations (N, 4). Of the ways to write one, that which
        leaves the ranges least, then the one with the smallest angles."""
        axes = list(self.skeleton.axes[joint].values())
        if len(axes) == 1:
            return ((np.degrees(2 * np.arctan2(q[:, :3] @ axes[0], q[:, 3])) + 180) % 360 - 180)[:, None]
        ranges = self.ranges.get(joint, {})
        low, high = np.array([ranges.get(r, {}).get("limit", (-180, 180)) for r in self.skeleton.axes[joint]], float).T
        R = pose.qmat(q)
        if len(axes) == 2:  # between two poses a little is left over about the axis square to both
            ways = _three([*axes, np.cross(*axes) / np.linalg.norm(np.cross(*axes))], R)[..., :2]
        elif len(axes) == 3:
            ways = _three(axes, R)
        else:  # four rotations for three degrees of freedom: the first one tried through its range
            ways = []
            for degrees in np.unique(np.append(np.arange(low[0], high[0] + 1, 5.0), 0.0)):
                others = _three(axes[1:], np.swapaxes(pose.qmat(pose.quat(axes[0], degrees)), 0, 1) @ R)
                ways.append(np.concatenate([np.full((*others.shape[:2], 1), degrees), others], axis=-1))
            ways = np.concatenate(ways, axis=1)
        past = np.maximum(np.maximum(low - ways, ways - high), 0).sum(axis=-1)
        best = np.argmin(np.round(past, 2) * 1e4 + np.abs(ways).sum(axis=-1), axis=1)
        return ways[np.arange(len(q)), best]

    # ---- what the checks and the viewer ask

    def breaches(self, past, slack=SLACK, touch=SLACK):
        """What a row of `excess` lies outside of by more than `slack` degrees or, for shapes, `touch` metres, in the
        order of `terms`."""
        beyond = past > np.where([rule == CONTACT for rule, _ in self.terms], touch, slack)
        return [Breach(*self.terms[k], float(past[k])) for k in np.flatnonzero(beyond)]

    def outside(self, angles, level="limit"):
        """All that a pose lies outside of ([] for one that a body can take)."""
        return self.breaches(self.excess([angles], level)[0])

    def room(self, joint, rotation, angles, level="limit"):
        """[low, high] round where a rotation is: how far it may go to either side with the others as `angles` have
        them, until something the pose lies outside of gets worse or something new is added. So a pose that lies outside
        stays where it is or moves towards the inside."""
        row, column = self.rows([angles]), self.column[f"{joint}.{rotation}"]
        now = float(row[0, column])
        most = np.maximum(self._past(row, self._turns(row), level)[0], 0) + SLACK

        def free(values):
            X = np.repeat(row, len(values), axis=0)
            X[:, column] = values
            self._measured(X)
            return (self._past(X, self._turns(X), level) <= most).all(axis=1)

        low, high = self.ranges.get(joint, {}).get(rotation, {}).get(level, (-180.0, 180.0))
        out = []
        for end in (min(low, now), max(high, now)):
            values = np.linspace(now, end, int(np.ceil(abs(end - now) / STEP)) + 1)
            while len(stops := np.flatnonzero(~free(values))):
                k = max(int(stops[0]), 1)  # where it is counts as free
                if abs(values[k] - values[k - 1]) < CLOSE:
                    values = values[:k]
                    break
                values = np.linspace(values[k - 1], values[k], 17)
            out.append(float(values[-1]))
        return out

    def settled(self, angles, keep=(), level="limit"):
        """The angles of a pose near `angles` that lies inside everything: what the rules and the shapes ask gives way,
        as little as it can and as a share of its range, but none of `keep`, [(joint, rotation)]. None where a few
        dozen steps towards the inside do not get there."""
        ranged = np.array(self._ranged)
        kept = {self.column[f"{joint}.{rotation}"] for joint, rotation in keep}
        moving = np.array([k for k, column in enumerate(self._ranged) if column not in kept])
        columns, (low, high) = ranged[moving], self._ends[level][moving].T
        row = self.rows([angles])
        row[0, columns] = np.clip(row[0, columns], low, high)
        least = (high - low) ** 2
        for _ in range(60):
            X = np.repeat(self._measured(row), len(columns) + 1, axis=0)
            X[np.arange(1, len(X)), columns] += 0.25
            self._measured(X)
            past = self._past(X, self._turns(X), level)
            bad = past[0] > SLACK
            if not bad.any():
                named = {}
                for key, column in self.column.items():
                    joint, _, rotation = key.rpartition(".")
                    if rotation not in ARM and (row[0, column] or f"{joint}.{rotation}" in kept):
                        named.setdefault(joint, {})[rotation] = float(row[0, column])
                return named
            size = np.where([self.terms[k][0] == CONTACT for k in np.flatnonzero(bad)], 1000.0, 1.0)  # millimetres
            slope = (past[1:, bad] - past[0, bad]) / 0.25 * size
            weighed = least[:, None] * slope
            grip = slope.T @ weighed
            if not grip.any():  # nothing that may move helps
                return None
            grip += 1e-6 * np.trace(grip) * np.eye(len(grip))
            step = weighed @ np.linalg.solve(grip, past[0, bad] * size + 0.05)
            row[0, columns] = np.clip(row[0, columns] - np.clip(step, -10, 10), low, high)
        return None
