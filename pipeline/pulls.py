"""Where the muscles pull: the lines of rig/muscles.yaml (lines.py) on a posed skeleton, and each one's lever arm about
every turn that the body is balanced in: how far the line shortens as the joint turns.

A line runs straight from place to place and winds round what lies in its way at a joint it passes: a ball, or a drum
about an axis. What it pulls with acts at its places and, where it winds, on what it winds round, so that one pass over
the lines gives their lever arms about all the turns at once. The left side mirrors the right one.
`viewer/src/engine/pulls.ts` computes the same at runtime from the metadata (`describe`).
"""

import json
from dataclasses import dataclass

import numpy as np

from . import lines, pose, tables
from .lines import unit
from .rig import MIRROR_POINT

SIDES = "rl"
MIRROR = MIRROR_POINT
NEAR = 6  # how sharply what a line winds round gives way to a place that comes nearer to its middle than its radius


@dataclass(frozen=True)
class Turn:
    """One way the body is balanced in: a turn about an axis at a joint, or a slide along one, of the whole body and of
    a shoulder blade on the ribs."""

    part: str  # body, spine_01 to head, blade, shoulder, elbow, forearm, wrist, fingers, hip, knee, ankle
    side: str  # r, l, or "" for the middle
    what: str  # "x", "slide x", "flexion" ...
    joint: int
    kind: str  # slide or about (an axis of the parent's frame), hinge (the rig's own axis), fingers
    axis: str  # x, y or z; a hinge's rotation
    reserve: float  # N or Nm by which it may stay out of balance at little cost: what no muscle here can take


def turns(index):
    """Every Turn of the skeleton whose joint numbers `index` names; the first six are the body's own."""
    out = [Turn("body", "", f"slide {a}", 0, "slide", a, 8.0) for a in "xyz"]
    out += [Turn("body", "", a, 0, "about", a, 4.0) for a in "xyz"]
    for part in ("spine_01", "spine_02", "spine_03"):
        for a, what, reserve in (("x", "flexion", 4.0), ("y", "rotation", 6.0), ("z", "side", 4.0)):
            out.append(Turn(part, "", what, index[part], "about", a, reserve))
    for part in ("neck_01", "neck_02", "head"):
        for a, what in (("x", "flexion"), ("y", "rotation"), ("z", "side")):
            out.append(Turn(part, "", what, index[part], "about", a, 4.0))
    for s in SIDES:
        blade, humerus = index[f"scapula_{s}"], index[f"upper_arm_{s}"]
        # four rib points and a strut are a rough shoulder blade
        out += [Turn("blade", s, a, blade, "about", a, r) for a, r in zip("xyz", (8.0, 5.0, 5.0), strict=True)]
        out += [Turn("blade", s, f"slide {a}", blade, "slide", a, 40.0) for a in "xyz"]
        out += [Turn("shoulder", s, a, humerus, "about", a, 2.0) for a in "xyz"]
        out.append(Turn("elbow", s, "flexion", index[f"forearm_{s}"], "hinge", "flexion", 1.0))
        out.append(Turn("forearm", s, "supination", index[f"radius_{s}"], "hinge", "supination", 6.0))
        out.append(Turn("wrist", s, "flexion", index[f"hand_{s}"], "hinge", "flexion", 1.0))
        out.append(Turn("wrist", s, "deviation", index[f"hand_{s}"], "hinge", "deviation", 25.0))
        out.append(Turn("fingers", s, "flexion", index[f"hand_{s}"], "fingers", "flexion", 1.0))
        for a, what in (("x", "flexion"), ("y", "rotation"), ("z", "abduction")):
            out.append(Turn("hip", s, what, index[f"thigh_{s}"], "about", a, 2.0))
        out.append(Turn("knee", s, "flexion", index[f"shin_{s}"], "hinge", "flexion", 2.0))
        out.append(Turn("ankle", s, "dorsiflexion", index[f"foot_{s}"], "hinge", "dorsiflexion", 2.0))
        out.append(Turn("ankle", s, "inversion", index[f"foot_{s}"], "hinge", "inversion", 3.0))
    return out


def moved(world, joints, offsets):
    """Where points at `offsets` from `joints` are for joint world matrices (..., J, 4, 4)."""
    at = world[..., joints, :, :]
    return np.einsum("...kij,kj->...ki", at[..., :3, :3], offsets) + at[..., :3, 3]


def _norm(v):
    return np.sqrt(np.vecdot(v, v))


def _turned(R):
    """The axis and the angle, up to half a turn, of rotation matrices (..., 3, 3)."""
    twice = np.stack([R[..., k, j] - R[..., j, k] for j, k in ((1, 2), (2, 0), (0, 1))], axis=-1)
    size = _norm(twice)
    return twice / np.maximum(size, 1e-12)[..., None], np.arctan2(size, np.trace(R, axis1=-2, axis2=-1) - 1)


def _about(axis, angle, v):
    """`v` turned by `angle` about unit axes (..., 3)."""
    cosine, sine = np.cos(angle)[..., None], np.sin(angle)[..., None]
    return cosine * v + sine * np.cross(axis, v) + (1 - cosine) * np.vecdot(axis, v)[..., None] * axis


def _of_share(axis, angle, share, moment):
    """The part of a moment that a joint feels when what the moment acts on turns with a `share` of the joint's
    rotation, `angle` about `axis` as seen from the joint before."""
    along = np.vecdot(axis, moment)[..., None] * axis
    half = np.maximum(angle / 2, 1e-9)
    size = np.sin(share * half) / np.sin(half)
    return share[..., None] * along + size[..., None] * _about(axis, (1 - share) * half, moment - along)


def _angle(x, y):
    """The angle between unit directions, and how it grows as x and as y turns."""
    cosine = np.vecdot(x, y)
    sine = _norm(np.cross(x, y))
    over = np.maximum(sine, 1e-9)[..., None]
    return np.arctan2(sine, cosine), (cosine[..., None] * x - y) / over, (cosine[..., None] * y - x) / over


def works(skeleton):
    """[(Line, [Place])] of the right side, of the lines that have a force."""
    return [(line, path) for line, path in lines.right(skeleton) if line.newtons]


class Pulls:
    """The lines of pull on a built model's skeleton, both sides, as arrays: places on joints, the segments between them
    and what these wind round; and the turns the body is balanced in. A line is a strand of its muscle."""

    def __init__(self, model):
        sk = self.skeleton = model.skeleton
        self.index = {name: i for i, name in enumerate(sk.names)}
        self.parents = np.asarray(sk.parents)
        self.turns = turns(self.index)
        self.at = {(t.part, t.side, t.what): i for i, t in enumerate(self.turns)}
        self.below = [np.isin(np.arange(len(sk.names)), sk.below(j)) for j in range(len(sk.names))]
        self.knuckles = {s: [self.index[f"{f}_01_{s}"] for f in ("index", "middle", "ring", "little")] for s in SIDES}
        self.fingers = {s: np.any([self.below[j] for j in self.knuckles[s]], 0) for s in SIDES}
        # where the collarbone and the blade meet, in the rest pose
        self.acromion = {s: sk.follows[self.index[f"clavicle_{s}"]][1] for s in SIDES}
        table = tables.read(lines.TABLE)
        self.hidden, self.knuckle_arms = set(table["hidden"]), table["knuckles"]
        self._arrays(works(sk))

    def _arrays(self, found):
        sk = self.skeleton
        muscle, sides, newtons, places, segments, winds = [], [], [], [], [], []
        for line, path in found:
            for side in SIDES:
                strand = len(muscle)
                muscle.append(line.muscle)
                sides.append(side)
                newtons.append(line.newtons)
                for k, place in enumerate(path if side == "r" else [p.mirrored(sk) for p in path]):
                    if k:
                        winds += [(len(segments), wind) for wind in place.winds]
                        segments.append((strand, len(places) - 1, len(places)))
                    places.append(place)
        self.strand_muscle, self.strand_side = np.array(muscle), np.array(sides)
        self.strength = np.array(newtons)
        self.muscles = list(dict.fromkeys(muscle))
        total = {n: self.strength[(self.strand_muscle == n) & (self.strand_side == "r")].sum() for n in self.muscles}
        self.share = np.array([f / total[n] for f, n in zip(self.strength, muscle, strict=True)])  # of its muscle
        self.point_joint = np.array([p.joint for p in places])
        self.point_offset = np.array([p.offset for p in places])
        self.segments = np.array(segments)
        self.wind_segment = np.array([segment for segment, _ in winds])
        self.wind_joint = np.array([w.joint for _, w in winds])
        self.radius = np.array([w.radius for _, w in winds])
        self.drum = np.array([w.axis is not None for _, w in winds])
        self.wind_way = np.array([w.side if w.axis is None else w.axis for _, w in winds])
        self.wind_rest = np.array([w.rest for _, w in winds])
        self.segment_of = np.eye(len(muscle))[self.segments[:, 0]]
        _, a, b = self.segments.T
        # which way the angle round a drum goes as its joint turns, with which the place after it goes or the one before
        after = [self.below[w.joint][places[b[segment]].joint] for segment, w in winds]
        self.wind_sense = np.where(after, 1.0, -1.0)
        # where the pull acts, in the order of `_acting`: at each segment's ends, there again for each wind, on what it
        # winds round and by the side it is held to
        ends = np.concatenate([a, b, a[self.wind_segment], b[self.wind_segment]])
        strand, wound = self.segments[:, 0], self.segments[self.wind_segment, 0]
        chest = np.array([lines.bone(sk, j) in lines.ON_THE_CHEST for j in self.wind_joint])
        pressed = np.where(self.drum | chest, self.parents[self.wind_joint], self.wind_joint)
        on = np.concatenate([self.point_joint[ends], pressed, self.wind_joint])
        strands = np.concatenate([strand, strand, *[wound] * 4])
        # what turns with a share of a joint's rotation, a side or a place on an in-between joint (rig/joints.yaml),
        # hands its part to the joint, the rest to the one before
        shares = {helper: (j, k / (len(b) + 1)) for j, b in sk.eases.items() for k, helper in enumerate(b, start=1)}
        whole = np.arange(len(on)) < len(on) - len(winds)
        self.share_of = np.array([shares.get(j, (j, 1.0 if w else 0.5))[1] for j, w in zip(on, whole, strict=True)])
        on = np.array([shares.get(j, (j, 1.0))[0] for j in on])
        self.shared = np.flatnonzero(self.share_of < 1)
        self.acts_on = np.concatenate([on, self.parents[on[self.shared]]])
        self.acts_for = np.concatenate([strands, strands[self.shared]])

    def lengths(self, worlds):
        """The length of each line for joint world matrices (..., J, 4, 4)."""
        a, b, u, v = self._ends(worlds)
        straight = _norm(b - a)
        past, *_ = self._wound(u, v, *self._ways(worlds))
        longer = past - straight[..., self.wind_segment]
        return straight @ self.segment_of + longer @ self.segment_of[self.wind_segment]

    def _ends(self, worlds):
        """The ends of every segment, and for every wind those of its segment as seen from its middle."""
        P = moved(worlds, self.point_joint, self.point_offset)
        a, b = P[..., self.segments[:, 1], :], P[..., self.segments[:, 2], :]
        middle = worlds[..., :3, 3][..., self.wind_joint, :]
        return a, b, a[..., self.wind_segment, :] - middle, b[..., self.wind_segment, :] - middle

    def _ways(self, worlds):
        """(the side each line is held to at a ball, or the axis of its drum, in a posed figure; the angle by which it
        would run round a drum if the turn of the joint about its axis were all that has changed since the rest)"""
        above, own = (worlds[..., j, :3, :3] for j in (self.parents[self.wind_joint], self.wind_joint))
        axis, angle = _turned(np.swapaxes(above, -1, -2) @ own)
        side = _about(axis, angle / 2, self.wind_way)
        turn = 2 * np.arctan2(np.sin(angle / 2) * np.vecdot(axis, self.wind_way), np.cos(angle / 2))
        way = np.einsum("...ij,...j->...i", above, np.where(self.drum[:, None], self.wind_way, side))
        return way, self.wind_rest + self.wind_sense * turn

    def _wound(self, u, v, way, near):
        """(the length of a segment past what it winds round, and how that grows with u, with v and, at a ball, with the
        side), for its ends u and v as seen from the middle. `way`, `near`: `_ways`.

        Round a ball the line takes the short way, and once its side has come to lie behind that the way round the side:
        the short way and twice what the way over the side is longer than half a turn, in one plane the long way. Round
        a drum it keeps the way of the rest pose, flat round the drum and then along it. The radius stays below the
        distance of either end, and a line that clears it runs straight, so that nothing jumps."""
        drum = self.drum
        axis = np.where(drum[:, None], way, 0.0)
        along_u, along_v = np.vecdot(u, axis), np.vecdot(v, axis)
        fu, fv = u - along_u[..., None] * axis, v - along_v[..., None] * axis
        A, B = np.maximum(_norm(fu), 1e-9), np.maximum(_norm(fv), 1e-9)
        eu, ev = fu / A[..., None], fv / B[..., None]

        short, turn_u, turn_v = _angle(eu, ev)
        turned = np.arctan2(np.vecdot(np.cross(eu, ev), axis), np.vecdot(eu, ev))
        off = (turned - near + np.pi) % (2 * np.pi) - np.pi
        # an end that has come over to the other side of the axis brings the way back to that of the joint's turn
        back = np.where(np.abs(off) > np.pi / 2, -1.0, 1.0)
        turned = near + np.where(back < 0, np.sign(off) * np.pi - off, off)
        first, over_u, side_u = _angle(eu, way)
        second, over_v, side_v = _angle(ev, way)
        behind = np.where(first + second > np.pi, 2.0, 0.0)
        angle = np.where(drum, turned, short + behind * (first + second - np.pi))
        turn_u = np.where(drum[:, None], back[..., None] * np.cross(eu, axis), turn_u + behind[..., None] * over_u)
        turn_v = np.where(drum[:, None], back[..., None] * np.cross(axis, ev), turn_v + behind[..., None] * over_v)

        radius = self.radius * ((self.radius / A) ** NEAR + (self.radius / B) ** NEAR + 1) ** (-1 / NEAR)
        by_u, by_v = radius / A, radius / B
        round_it = angle - np.arccos(by_u) - np.arccos(by_v)
        touches = round_it > 0
        cosine = np.cos(angle)
        chord = np.maximum(np.sqrt(np.maximum(A * A + B * B - 2 * A * B * cosine, 0)), 1e-9)
        up, down = np.sqrt(1 - by_u * by_u), np.sqrt(1 - by_v * by_v)
        flat = np.where(touches, A * up + B * down + radius * round_it, chord)
        out_u = np.where(touches, up + round_it * by_u ** (NEAR + 1), (A - B * cosine) / chord)
        out_v = np.where(touches, down + round_it * by_v ** (NEAR + 1), (B - A * cosine) / chord)
        lever = np.where(touches, radius, A * B * np.sin(angle) / chord)

        length = np.maximum(np.hypot(flat, along_v - along_u), 1e-9)
        flat_share, along_share = flat / length, (along_v - along_u) / length
        grows_u = flat_share[..., None] * (out_u[..., None] * eu + (lever / A)[..., None] * turn_u)
        grows_v = flat_share[..., None] * (out_v[..., None] * ev + (lever / B)[..., None] * turn_v)
        lengthwise = along_share[..., None] * axis
        by_side = np.where(drum, 0.0, lever * behind)[..., None] * (side_u + side_v)
        return length, grows_u - lengthwise, grows_v + lengthwise, by_side

    def _acting(self, world):
        """(force, moment about the origin) (acts, 3) by which one newton in each line pulls where it acts (`acts_on`):
        how the lengths grow, turned round."""
        a, b, u, v = self._ends(world)
        along = (b - a) / np.maximum(_norm(b - a), 1e-9)[:, None]
        way, near = self._ways(world)
        at_a, at_b, by_side = (-g for g in self._wound(u, v, way, near)[1:])
        wa, wb = a[self.wind_segment], b[self.wind_segment]
        # what is wound round takes what keeps the line in balance
        push, press = -(at_a + at_b), -(np.cross(wa, at_a) + np.cross(wb, at_b))
        held = np.cross(way, by_side)
        straight = along[self.wind_segment]
        pulls = [(a, along), (b, -along), (wa, at_a - straight), (wb, at_b + straight)]
        force = np.concatenate([*(f for _, f in pulls), push, np.zeros_like(held)])
        moment = np.concatenate([*(np.cross(p, f) for p, f in pulls), press - held, held])
        some, joint = self.shared, self.acts_on[self.shared]
        above = world[self.parents[joint], :3, :3]
        axis, angle = _turned(np.swapaxes(above, -1, -2) @ world[joint, :3, :3])
        axis = np.einsum("nij,nj->ni", above, axis)
        own = _of_share(axis, angle, self.share_of[some], moment[some] - np.cross(world[joint, :3, 3], force[some]))
        rest = force[some], moment[some] - own
        force[some], moment[some] = 0.0, own
        return np.concatenate([force, rest[0]]), np.concatenate([moment, rest[1]])

    def axes(self, world):
        """(axis, point on it) (turns, 3) of every turn in a posed figure."""
        sk = self.skeleton
        U, C = np.zeros((len(self.turns), 3)), np.zeros((len(self.turns), 3))
        for i, t in enumerate(self.turns):
            j = t.joint
            if t.kind in ("slide", "about"):
                parent = world[self.parents[j], :3, :3] if self.parents[j] >= 0 else np.eye(3)
                u = parent[:, "xyz".index(t.axis)]
                # the signs of the rig: the spine's side bend to the left; the hip's flexion, and of the right one all
                if t.part.startswith("spine") and t.axis == "z" or t.part == "hip" and (t.axis == "x" or t.side == "r"):
                    u = -u
                U[i], C[i] = u, world[self.index["pelvis"] if j == 0 else j, :3, 3]
            elif t.kind == "hinge":
                axis = unit(np.asarray(sk.axes[sk.names[j]][t.axis], float))
                U[i], C[i] = world[self.parents[j], :3, :3] @ axis, world[j, :3, 3]
            else:
                axis = unit(np.asarray(sk.axes[f"middle_01_{t.side}"]["flexion"], float))
                U[i], C[i] = world[j, :3, :3] @ axis, world[self.knuckles[t.side], :3, 3].mean(0)
        return U, C

    def arms(self, world, U, C):
        """-dL/dq (turns, lines): the torque about, or the force along, each turn's axis of one newton in each line."""
        force, moment = self._acting(world)
        out = np.zeros((len(self.turns), len(self.strength)))
        for i, t in enumerate(self.turns):
            if t.part == "body":  # what pulls within the body moves no whole one
                continue
            if t.kind == "fingers":
                for muscle, arm in self.knuckle_arms.items():
                    out[i, (self.strand_muscle == muscle) & (self.strand_side == t.side)] = arm
                continue
            slides = t.kind == "slide"
            by = force @ U[i] if slides else moment @ U[i] - force @ np.cross(U[i], C[i])
            by = np.where(self.below[t.joint][self.acts_on], by, 0.0)
            if t.part == "blade":  # the collarbone keeps pointing at it
                root = world[self.index[f"clavicle_{t.side}"], :3, 3]
                offset = self.acromion[t.side] - self.skeleton.positions[t.joint]
                tip = world[t.joint, :3, :3] @ offset + world[t.joint, :3, 3]
                goes = U[i] if slides else np.cross(U[i], tip - C[i])
                turn = np.cross(tip - root, goes) / ((tip - root) @ (tip - root))
                on = self.acts_on == self.index[f"clavicle_{t.side}"]
                by = np.where(on, moment @ turn - force @ np.cross(turn, root), by)
            out[i] = np.bincount(self.acts_for, by, len(self.strength))
        return out


def write_fixture(path, model, placed):
    """The lever arms of every shipped pose for the viewer's tests: by turn {number of the line: metres}, without those
    of 0. `placed`: the rotations of each pose as its holds put it, by name."""
    pull, poses = Pulls(model), {}
    for name, q in placed.items():
        world = np.asarray(pose.world_matrices(model.skeleton, q))
        arms = pull.arms(world, *pull.axes(world)).round(6)
        poses[name] = [{int(k): float(row[k]) for k in np.flatnonzero(row)} for row in arms]
    turns = [f"{t.part} {t.side} {t.what}" for t in pull.turns]
    strands = [f"{muscle}_{side}" for muscle, side in zip(pull.strand_muscle, pull.strand_side)]
    path.write_text(json.dumps({"turns": turns, "lines": strands, "poses": poses}) + "\n")


def describe(skeleton):
    """The `muscles` of the metadata: the lines of the right side with all that a runtime needs for their lever arms."""

    def wind(w):
        entry = {"joint": skeleton.names[w.joint], "radius": round(w.radius, 6)}
        if w.axis is None:
            return entry | {"side": pose.rounded(w.side)}
        return entry | {"axis": pose.rounded(w.axis), "rest": round(w.rest, 6)}

    def place(p):
        entry = {"joint": skeleton.names[p.joint], "offset": pose.rounded(p.offset)}
        return entry | {"winds": [wind(w) for w in p.winds]} if p.winds else entry

    table = tables.read(lines.TABLE)
    return {
        "lines": [
            {"muscle": line.muscle, "newtons": line.newtons, "path": [place(p) for p in path]}
            for line, path in works(skeleton)
        ],
        "knuckles": table["knuckles"],
        "hidden": table["hidden"],
    }
