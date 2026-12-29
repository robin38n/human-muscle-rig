import functools
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from . import native, pose, tables, trace
from .paths import RIG

PATH = RIG / "limits.yaml"
LEVELS = ("easy", "limit")
SIDES = ("_r", "_l")
ENDS = ("min", "max")
ARM = ("lift", "plane", "turn", "rhythm")
ARM_JOINTS = ("upper_arm", "forearm", "hand")
FAR = 360.0
NONE = -1
RANGE, CONTACT = "range", "contact"
SLACK = 1e-6
SECTIONS = ("limits", "together", "contact")


@trace.once
def _parsed(raw):
    data = yaml.load(raw, tables.LOADER)
    if unknown := set(data) - set(SECTIONS):
        raise ValueError(f"limits: unknown section {sorted(unknown)[0]!r}")
    return data


@functools.lru_cache(maxsize=16)
def _slot_cleared_by_recording(what, raw, own):
    return []


def _kept(what, skeleton, path, make):
    raw = Path(path).read_bytes()
    place = _slot_cleared_by_recording(what, raw, pose.Own(skeleton))
    if not place:
        place.append(make(_parsed(raw)))
    return place[0]


def load(skeleton, path=PATH):

    def make(data):
        out, given = {}, {}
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


def spans(skeleton):
    ranges, out = load(skeleton), {}
    chained = {joint for joints in skeleton.chains.values() for joint in joints}
    for target in [*skeleton.chains, *(joint for joint in skeleton.names if joint not in chained)]:
        joints = skeleton.joints(target)
        if target[-2:] in SIDES:
            target = target[:-2]
            if target in out:
                continue
        elif any(joint[-2:] in SIDES for joint in joints):
            joints = joints[:1]
        for rotation in ranges.get(joints[0], {}):
            own = [ranges[joint][rotation] for joint in joints]
            out.setdefault(target, {})[rotation] = {v: [sum(r[v][k] for r in own) for k in (0, 1)] for v in LEVELS}
    return out


def shared(skeleton, target, rotation, degrees):
    joints = skeleton.chains.get(target, ())
    if not joints or joints[0][-2:] in SIDES:
        return degrees
    ranges = load(skeleton)
    ends = [ranges[joint][rotation]["limit"][degrees > 0] for joint in joints]
    return [degrees * end / sum(ends) for end in ends]


def arms(skeleton):
    return [ARM_JOINTS[0] + side for side in SIDES if all(joint + side in skeleton.names for joint in ARM_JOINTS)]


def arm_bones(skeleton, arm):
    shoulder, elbow, wrist = (skeleton.index(joint + arm[-2:]) for joint in ARM_JOINTS)
    bone = skeleton.positions[elbow] - skeleton.positions[shoulder]
    bone = bone / np.linalg.norm(bone)
    bend = pose.quat(skeleton.axes[skeleton.names[elbow]]["flexion"], 90)
    fore = pose.qrotate(bend, skeleton.positions[wrist] - skeleton.positions[elbow])
    fore = fore - (fore @ bone) * bone
    return bone, fore / np.linalg.norm(fore)


class _Names:
    def __init__(self, skeleton):
        self.skeleton = skeleton
        self.arms = arms(skeleton)

    def joints(self, target, rotation, side):
        named = [j for j in self.joints_of(target) if not side or j[-2:] not in SIDES or j.endswith(side)]
        for joint in named:
            known = (*self.skeleton.axes.get(joint, ()), *(ARM if joint in self.arms else ()))
            if rotation not in known:
                raise ValueError(f"{joint} has no rotation {rotation!r}")
        return named

    def sum(self, text, side):
        out = {}
        for term in str(text).split(" + "):
            name = term.strip()
            target, _, rotation = name.removeprefix("-").rpartition(".")
            for joint in self.joints(target, rotation, side):
                key = f"{joint}.{rotation}"
                out[key] = out.get(key, 0) + (-1 if name.startswith("-") else 1)
        return out

    def each(self, text, side):
        target, _, rotation = str(text).rpartition(".")
        if " + " not in str(text) and target in self.skeleton.chains:
            return [{f"{joint}.{rotation}": 1} for joint in self.joints(target, rotation, side)]
        return [self.sum(text, side)]

    def paired(self, texts):
        targets = [t.strip().removeprefix("-").rpartition(".")[0] for text in texts for t in str(text).split(" + ")]
        return any(j[-2:] in SIDES for t in targets for j in self.joints_of(t))

    def joints_of(self, target):
        try:
            return self.skeleton.joints(target)
        except KeyError as problem:
            raise ValueError(problem.args[0]) from None


def _levels(value, where):
    if not isinstance(value, dict):
        return dict.fromkeys(LEVELS, value)
    if "limit" not in value or set(value) - set(LEVELS):
        raise ValueError(f"{where} needs `limit` and may have `easy`")
    return {level: value[level] for level in LEVELS if level in value}


def _table(by, at, values, where):
    for grid in at:
        if len(grid) < 2 or any(b <= a for a, b in zip(grid, grid[1:])):
            raise ValueError(f"{where}: `at` has to grow from entry to entry")
    shape = tuple(len(grid) for grid in at)
    for level, value in values.items():
        if np.shape(value) != shape:
            raise ValueError(f"{where}: `{level}` needs {' x '.join(map(str, shape)) or 'one'} value(s)")
    return {"by": by, "at": at, **values}


def _inside(tables, end, where):
    for table in tables:
        if "easy" in table:
            past = np.asarray(table["easy"], float) - np.asarray(table["limit"], float)
            if ((past if end == "max" else -past) > SLACK).any():
                raise ValueError(f"{where}: the easy end lies outside the limit")


def _part(names, spec, of, side, where):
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
        for level in LEVELS:
            low, high = (sum(ranges[j.rpartition(".")[0]][j.rpartition(".")[2]][level][e] for j in by) for e in (0, 1))
            grids[level] = np.where(shares < 0, -shares * low, shares * high)
        at = np.unique(np.concatenate(list(grids.values())))
        cuts = {level: v * (1 - np.interp(at, grids[level], taken)) for level, v in values.items()}
        cuts = {level: [round(float(x), 6) for x in v] for level, v in cuts.items()}
        part[end] = [_table([by], [[round(float(x), 6) for x in at]], cuts, where)]
    return part


RULE = {"of", "by", "at", "min", "max", "until", "oval", "less"}


def rules(skeleton, path=PATH):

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


SHAPE = {"joint", "ends", "both", "along", "from", "to", "radius"}


def contact(skeleton, path=PATH):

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
    tops = {j for name in (skeleton.config or {}).get("limbs") or {} for j in skeleton.joints(name)}
    j = skeleton.index(joint)
    while j >= 0 and skeleton.names[j] not in tops:
        j = skeleton.parents[j]
    return skeleton.names[j] if j >= 0 else None


def described(skeleton):
    ruled, touching = rules(skeleton), contact(skeleton)
    measured = {
        arm: {name: pose.rounded(v) for name, v in zip(("bone", "fore"), arm_bones(skeleton, arm))}
        for arm in arms(skeleton)
    }
    return {
        **({"jointRules": {"arms": measured, "rules": ruled}} if ruled else {}),
        **({"contact": touching} if touching["shapes"] else {}),
    }


class Breach(NamedTuple):
    rule: str
    of: tuple
    by: float

    def __str__(self):
        if self.rule == CONTACT:
            return f"{self.of[1]} {self.by * 1000:.0f} mm too deep in {self.of[0]}"
        of = " with ".join(self.of)
        return f"{of} {self.by:.1f} past its {'range' if self.rule == RANGE else f'end by {self.rule}'}"


class _Laid:
    def __init__(self, column):
        self.column, self.sums, self.by, self.grids, self.values, self.numbers = column, [], [], [], [], []

    def sum(self, keys):
        self.sums.append(list(keys.items()))
        return len(self.sums) - 1

    def _written(self, numbers):
        self.numbers += np.ravel(numbers).tolist()
        return len(self.numbers)

    def _table(self, table):
        by, first = [self.sum(keys) for keys in table["by"]], len(self.numbers)
        ends = [self._written(grid) for grid in table["at"]]
        self.by.append((by + [NONE, NONE])[:2])
        self.grids.append([first, *(ends + [len(self.numbers)] * 2)[:2]])
        self.values.append(
            [self._written(table[level]) - np.size(table[level]) if level in table else NONE for level in LEVELS]
        )

    def part(self, part):
        ends = []
        for end in ENDS:
            ends.append(len(self.by))
            for table in part.get(end, ()):
                self._table(table)
            ends.append(len(self.by))
        return self.sum(part["of"]), ends


class Together:
    def __init__(self, skeleton, path=PATH):
        self.skeleton = sk = skeleton
        self.ranges, self.rules, self.contact = load(sk, path), rules(sk, path), contact(sk, path)
        columns, self.arms = pose.columns(sk), arms(sk)
        named = [f"{joint}.{rotation}" for joint, rotation in columns]
        self.column = {key: k for k, key in enumerate(named + [f"{arm}.{what}" for arm in self.arms for what in ARM])}
        ranged = [(joint, rotation) for joint in sk.names for rotation in self.ranges.get(joint, ())]
        shapes = self.contact["shapes"]
        place = {shape["name"]: k for k, shape in enumerate(shapes)}
        pairs = [(place[a], place[b], entry["overlap"]) for entry in self.contact["pairs"] for a, b in entry["of"]]
        self.terms = (
            [(RANGE, (f"{joint}.{rotation}",)) for joint, rotation in ranged]
            + [(rule["name"], tuple(key for part in rule["parts"] for key in part["of"])) for rule in self.rules]
            + [(CONTACT, (shapes[a]["name"], shapes[b]["name"])) for a, b, _ in pairs]
        )
        laid, joints = _Laid(self.column), [sk.index(shape["joint"]) for shape in shapes]
        parts = [[laid.part(part) for part in rule["parts"]] for rule in self.rules]
        radius, whole = [shape["radius"] for shape in shapes], {"limit": [-180.0, 180.0]}
        self.laid = native.struct(
            "figure",
            "Rules",
            arms=[sk.index(arm) for arm in self.arms],
            arm_frames=[arm_bones(sk, arm) for arm in self.arms],
            arm_sides=[-1.0 if arm.endswith(SIDES[1]) else 1.0 for arm in self.arms],
            ranged=[columns[key] for key in ranged],
            ends=[[self.ranges[joint][rotation][level] for level in LEVELS] for joint, rotation in ranged],
            read_within=[self.ranges.get(joint, {}).get(rotation, whole)["limit"] for joint, rotation in columns],
            first_term=np.cumsum([0, *map(len, laid.sums)]),
            term=[self.column[key] for own in laid.sums for key, _ in own],
            weight=[by for own in laid.sums for _, by in own],
            table_by=laid.by,
            table_grids=laid.grids,
            table_values=laid.values,
            numbers=laid.numbers,
            part_of=[of for own in parts for of, _ in own],
            part_tables=[tables for own in parts for _, tables in own],
            first_part=np.cumsum([0, *map(len, parts)]),
            period=[rule.get("period", 0.0) for rule in self.rules],
            until=[[rule.get("until", {}).get(level, np.inf) for level in LEVELS] for rule in self.rules],
            needed=sorted({above for joint in joints for above in self._up(joint)}),
            capsule_joints=joints,
            capsule_ends=[np.array(shape["ends"]) - sk.positions[j] for shape, j in zip(shapes, joints)],
            pairs=[(a, b) for a, b, _ in pairs],
            near=[radius[a] + radius[b] - overlap for a, b, overlap in pairs],
        )

    def _up(self, joint):
        while joint >= 0:
            yield joint
            joint = self.skeleton.parents[joint]

    def _in_rust(self, function, *given):
        return native.compiled("jointed", function)(pose.figure(self.skeleton), self.laid, *given)

    def _rows(self, poses):
        return pose.rows(self.skeleton, poses, len(self.arms) * len(ARM))

    def rows(self, poses):
        X = self._rows(poses)
        self._in_rust("measured", X)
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

    def arm_reach(self, arm, against_chest, elbow):
        """The first rule broken by this shoulder and elbow together, or None. Other joints stay out of the solve."""
        if arm not in self.arms:
            return None
        X = np.zeros((1, len(self.column)))
        first = self.column[f"{arm}.{ARM[0]}"]
        X[:, first : first + len(ARM)] = self.arm(arm, against_chest[None])
        fore = f"forearm{arm[-2:]}.flexion"
        X[0, self.column[fore]] = elbow
        for rule, parts in zip(self.rules, self._parts):
            if rule["name"] in ("arm_lift", "arm_turn", "triceps"):
                key = next(iter(rule["parts"][0]["of"]))
                if (key == fore or key.startswith(f"{arm}.")) and self._past_rule(rule, parts, X, "limit")[0] > SLACK:
                    return rule["name"]
        return None

    # ---- how far past each term

    def excess(self, poses, level="limit"):
        out = np.empty((len(poses), len(self.terms)))
        self._in_rust("excess", LEVELS.index(level), self._rows(poses), out)
        return out

    def excess_of(self, q):
        q, out = np.ascontiguousarray(q, np.float64), np.empty((len(q), len(self.terms)))
        self._in_rust("excess_of", self.named(q), q, out)
        return out

    def named(self, q):
        X = np.zeros((len(q), len(self.column)))
        self._in_rust("named", np.ascontiguousarray(q, np.float64), X)
        return X

    def breaches(self, past, slack=SLACK, touch=SLACK):
        beyond = past > np.where([rule == CONTACT for rule, _ in self.terms], touch, slack)
        return [Breach(*self.terms[k], float(past[k])) for k in np.flatnonzero(beyond)]

    def outside(self, angles, level="limit"):
        return self.breaches(self.excess([angles], level)[0])

    def room(self, joint, rotation, angles, level="limit"):
        ends = self.ranges.get(joint, {}).get(rotation, {}).get(level, (-180.0, 180.0))
        row, out = self._rows([angles]), np.empty(2)
        self._in_rust("room", self.column[f"{joint}.{rotation}"], LEVELS.index(level), ends, row, out)
        return out.tolist()

    def settled(self, angles, keep=()):
        row, kept = self._rows([angles]), np.zeros(len(self.column), bool)
        kept[[self.column[f"{joint}.{rotation}"] for joint, rotation in keep]] = True
        if not self._in_rust("settled", kept, row):
            return None
        named = {}
        for (joint, rotation), degrees, own in zip(pose.columns(self.skeleton), row[0].tolist(), kept):
            if degrees or own:
                named.setdefault(joint, {})[rotation] = degrees
        return named
