import json
import math
from dataclasses import dataclass

import numpy as np

from . import lines, native, pose, tables
from .lines import unit
from .rig import MIRROR_POINT

SIDES = "rl"
MIRROR = MIRROR_POINT
NEAR = 6


@dataclass(frozen=True)
class Turn:
    part: str
    side: str
    what: str
    joint: int
    kind: str
    axis: str
    reserve: float


def turns(index):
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
        out += [Turn("blade", s, a, blade, "about", a, r) for a, r in zip("xyz", (8.0, 5.0, 5.0), strict=True)]
        out += [Turn("blade", s, f"slide {a}", blade, "slide", a, 40.0) for a in "xyz"]
        out += [Turn("shoulder", s, a, humerus, "about", a, 2.0) for a in "xyz"]
        out += [Turn("shoulder", s, f"slide {a}", humerus, "slide", a, 40.0) for a in "xyz"]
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
    at = world[..., joints, :, :]
    return np.einsum("...kij,kj->...ki", at[..., :3, :3], offsets) + at[..., :3, 3]


def wound(u, v, way, rest, radius, drum):
    out = np.empty(10)
    native.compiled("strands", "wound_once")(u, v, way, rest, radius, drum, out)
    return out[0], *out[1:].reshape(3, 3)


def works(skeleton):
    return [(line, path) for line, path in lines.right(skeleton) if line.newtons]


class Pulls:
    def __init__(self, model):
        sk = self.skeleton = model.skeleton
        self.index = {name: i for i, name in enumerate(sk.names)}
        self.parents = np.asarray(sk.parents)
        self.turns = turns(self.index)
        self.at = {(t.part, t.side, t.what): i for i, t in enumerate(self.turns)}
        self.below = [np.isin(np.arange(len(sk.names)), sk.below(j)) for j in range(len(sk.names))]
        self.knuckles = {s: [self.index[f"{f}_01_{s}"] for f in ("index", "middle", "ring", "little")] for s in SIDES}
        self.fingers = {s: np.any([self.below[j] for j in self.knuckles[s]], 0) for s in SIDES}
        self.acromion = {s: sk.follows[self.index[f"clavicle_{s}"]][1] for s in SIDES}
        table = tables.read(lines.TABLE)
        self.hidden, self.knuckle_arms = set(table["hidden"]), table["knuckles"]
        self._arrays(works(sk))
        self._turns = self._turning()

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
        self.share = np.array([f / total[n] for f, n in zip(self.strength, muscle, strict=True)])
        self.point_joint = np.array([p.joint for p in places])
        self.point_offset = np.array([p.offset for p in places])
        self.segments = np.array(segments)
        self.wind_segment = np.array([segment for segment, _ in winds])
        self.wind_joint = np.array([w.joint for _, w in winds])
        self.radius = np.array([w.radius for _, w in winds])
        self.drum = np.array([w.axis is not None for _, w in winds])
        self.wind_way = np.array([w.side if w.axis is None else w.axis for _, w in winds])
        self.wind_rest = np.array([w.rest for _, w in winds])
        _, a, b = self.segments.T
        after = [self.below[w.joint][places[b[segment]].joint] for segment, w in winds]
        self.wind_sense = np.where(after, 1.0, -1.0)
        ends = np.concatenate([a, b, a[self.wind_segment], b[self.wind_segment]])
        strand, wound = self.segments[:, 0], self.segments[self.wind_segment, 0]
        chest = np.array([lines.bone(sk, j) in lines.ON_THE_CHEST for j in self.wind_joint])
        pressed = np.where(self.drum | chest, self.parents[self.wind_joint], self.wind_joint)
        on = np.concatenate([self.point_joint[ends], pressed, self.wind_joint])
        strands = np.concatenate([strand, strand, *[wound] * 4])
        shares = {helper: (j, k / (len(b) + 1)) for j, b in sk.eases.items() for k, helper in enumerate(b, start=1)}
        whole = np.arange(len(on)) < len(on) - len(winds)
        self.share_of = np.array([shares.get(j, (j, 1.0 if w else 0.5))[1] for j, w in zip(on, whole, strict=True)])
        on = np.array([shares.get(j, (j, 1.0))[0] for j in on])
        self.shared = np.flatnonzero(self.share_of < 1)
        self.acts_on = np.concatenate([on, self.parents[on[self.shared]]])
        self.acts_for = np.concatenate([strands, strands[self.shared]])
        given = ("point_joint", "point_offset", "segments", "wind_segment", "wind_joint", "parents", "radius", "drum")
        given += ("wind_way", "wind_rest", "wind_sense", "share_of", "shared", "acts_on", "acts_for")
        self._lines = native.struct("strands", "Lines", **{name: getattr(self, name) for name in given})

    def _turning(self):
        sk, turns = self.skeleton, self.turns
        blades = [t.part == "blade" for t in turns]
        return native.struct(
            "strands",
            "Turns",
            taken=[t.part != "body" and t.kind != "fingers" for t in turns],
            slides=[t.kind == "slide" for t in turns],
            joint=[t.joint for t in turns],
            collarbone=[self.index[f"clavicle_{t.side}"] if blade else -1 for t, blade in zip(turns, blades)],
            reaches=[
                self.acromion[t.side] - sk.positions[t.joint] if blade else np.zeros(3)
                for t, blade in zip(turns, blades)
            ],
            below=self.below,
        )

    def lengths(self, worlds):
        worlds = np.ascontiguousarray(worlds, float)
        lead, joints, strands = worlds.shape[:-3], worlds.shape[-3], len(self.strength)
        out = np.empty((math.prod(lead), strands))
        native.compiled("strands", "lengths")(self._lines, worlds, joints, strands, out)
        return out.reshape(*lead, strands)

    def _acting(self, world):
        force, moment = np.empty((2, len(self.acts_on), 3))
        native.compiled("strands", "pulls")(self._lines, np.ascontiguousarray(world, float), force, moment)
        return force, moment

    def axes(self, world):
        sk = self.skeleton
        U, C = np.zeros((len(self.turns), 3)), np.zeros((len(self.turns), 3))
        for i, t in enumerate(self.turns):
            j = t.joint
            if t.kind in ("slide", "about"):
                parent = world[self.parents[j], :3, :3] if self.parents[j] >= 0 else np.eye(3)
                u = parent[:, "xyz".index(t.axis)]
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
        out = np.zeros((len(self.turns), len(self.strength)))
        world, U, C = (np.ascontiguousarray(a, float) for a in (world, U, C))
        native.compiled("strands", "arms")(self._lines, self._turns, world, U, C, len(self.strength), out)
        for i, t in enumerate(self.turns):
            if t.part != "body" and t.kind == "fingers":
                for muscle, arm in self.knuckle_arms.items():
                    out[i, (self.strand_muscle == muscle) & (self.strand_side == t.side)] = arm
        return out


def write_fixture(path, model, placed):
    pull, poses = Pulls(model), {}
    for name, q in placed.items():
        world = np.asarray(pose.world_matrices(model.skeleton, q))
        arms = pull.arms(world, *pull.axes(world)).round(6)
        poses[name] = [{int(k): float(row[k]) for k in np.flatnonzero(row)} for row in arms]
    turns = [f"{t.part} {t.side} {t.what}" for t in pull.turns]
    strands = [f"{muscle}_{side}" for muscle, side in zip(pull.strand_muscle, pull.strand_side)]
    path.write_text(json.dumps({"turns": turns, "lines": strands, "poses": poses}) + "\n")


def describe(skeleton):

    def wind(w):
        entry = {"joint": skeleton.names[w.joint], "radius": round(w.radius, 6)}
        if w.axis is None:
            return entry | {"side": pose.rounded(w.side)}
        return entry | {"axis": pose.rounded(w.axis), "rest": round(w.rest, 6)}

    def place(p):
        entry = {"joint": skeleton.names[p.joint], "offset": pose.rounded(p.offset, digits=8)}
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
