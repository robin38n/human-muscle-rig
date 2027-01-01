import fnmatch
import pickle
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

from . import bodies, catalog, kept, lattice, meshops, solvers, tables
from .paths import BODIES, BODY, BUILD, RIG, build_of
from .tree import Surface, Tree

MIRROR_AXIS = np.array([1.0, -1.0, -1.0])
MIRROR_POINT = np.array([-1.0, 1.0, 1.0])


class Share(NamedTuple):
    of: int
    part: float


@dataclass
class Skeleton:
    names: list
    parents: list
    positions: np.ndarray
    axes: dict
    chains: dict
    mirror: np.ndarray
    config: dict
    eases: dict = field(default_factory=dict)
    follows: dict = field(default_factory=dict)
    twists: dict = field(default_factory=dict)
    keeps: dict = field(default_factory=dict)
    driven: tuple = ()
    body: str = BODIES[0]
    forearm_direction: np.ndarray | None = None
    glides: dict = field(default_factory=dict)
    ends: dict = field(default_factory=dict)

    def index(self, name):
        return self.names.index(name)

    def below(self, joint):
        out, inside = [joint], {joint}
        for j, parent in enumerate(self.parents):
            if parent in inside:
                out.append(j)
                inside.add(j)
        return out

    @property
    def shares(self):
        out = {}
        for joint, between in self.eases.items():
            out |= {helper: Share(joint, step / (len(between) + 1)) for step, helper in enumerate(between, start=1)}
        return out | self.glides

    def between(self, joint):
        return [helper for helper, share in self.shares.items() if share.of == joint]

    def limb(self, joint):
        return sorted({*self.between(joint), *self.below(joint)})

    def paths(self):
        out = []
        for name, parent in zip(self.names, self.parents):
            out.append(name if parent < 0 else f"{out[parent]}/{name}")
        return out

    def child(self, joint):
        between = {helper for helpers in self.eases.values() for helper in helpers}
        return next(j for j, parent in enumerate(self.parents) if parent == joint and j not in between)

    def end(self, joint):
        return self.ends[joint] if joint in self.ends else self.positions[self.child(joint)]

    def bone(self, joint):
        way = self.positions[self.child(joint)] - self.positions[joint]
        return way / np.linalg.norm(way)

    def helpers(self, joint):
        return [*self.between(joint), *(rider for rider in self.keeps if self.parents[rider] == joint)]

    @property
    def offsets(self):
        parent_pos = np.where(np.array(self.parents)[:, None] >= 0, self.positions[np.maximum(self.parents, 0)], 0.0)
        return self.positions - parent_pos

    @property
    def hinges(self):
        out = []
        for joint in self.eases:
            bone = self.bone(joint)
            bends = [axis for axis in self.axes[self.names[joint]].values() if abs(axis @ bone) < 1 - 1e-9]
            if joint not in self.twists and len(bends) == 1:
                out.append(joint)
        return out

    def joints(self, target):
        if target in self.chains:
            return list(self.chains[target])
        if target in self.names:
            return [target]
        twins = [f"{target}_r", f"{target}_l"]
        if all(t in self.names for t in twins):
            return twins
        raise KeyError(f"no joint or chain called {target!r}")


def _parts(structures, ref):
    sid, _, pattern = ref.partition("/")
    parts = [p for p in structures[sid].parts if not pattern or fnmatch.fnmatchcase(p.key or sid, pattern)]
    if not parts:
        raise KeyError(f"no part {ref!r} in the catalog")
    return parts


def _points(structures, refs, mesh=lattice.part_mesh):
    return np.concatenate([mesh(p)[0] for ref in refs for p in _parts(structures, ref)])


def _facing(A, B, reach, enough):
    tree = Tree(B)
    while reach < 0.08:
        near = A[tree.query(A, reach=reach)[0] < np.inf]
        if len(near) >= enough:
            return near
        reach *= 1.4
    raise ValueError("the two bones do not come near each other")


def _between(A, B):
    return (_facing(A, B, 0.004, 12).mean(0) + _facing(B, A, 0.004, 12).mean(0)) / 2


def _forearm_direction(structures, mesh):
    humerus, hand = (_points(structures, [name], mesh) for name in ("humerus", "hand_bones"))
    bones = [_points(structures, [name], mesh) for name in ("ulna", "radius")]
    elbow, wrist = (sum(_between(bone, end) for bone in bones) / 2 for end in (humerus, hand))
    return _unit(wrist - elbow)


def _ball(A, B):
    inward = A.mean(0)
    for reach in (0.012, 0.018, 0.026, 0.036):
        patch = _facing(A, B, reach, 40)
        solution = solvers.least_squares(np.c_[2 * patch, np.ones(len(patch))], (patch**2).sum(1))
        centre = solution[:3]
        radius = np.sqrt(max(solution[3] + centre @ centre, 0.0))
        middle = patch.mean(0)
        if 0.008 < radius < 0.045 and (centre - middle) @ (inward - middle) > 0:
            return centre
    raise ValueError("no rounded bone end found")


def _roll(A, faces, B, reach=0.008, step=0.004):
    start = _ball(A, B)
    end = A[np.linalg.norm(A - start, axis=1) < 0.045]
    axes = solvers.principal_ways(end)
    along, across = axes[0], axes[1:]
    gap, which = Tree(B).query(A)
    normals = meshops.vertex_normals(A, faces)
    faced = np.einsum("ij,ij->i", (B[which] - A) / np.maximum(gap, 1e-9)[:, None], normals) > 0.7
    on = A[(gap < reach) & faced & (np.abs(normals @ along) < 0.7)] - start
    _, own, many = np.unique(np.floor(on @ along / step), return_inverse=True, return_counts=True)
    keep = many[own] >= 6
    if not keep.any():
        raise ValueError("no slice of the joint has enough facing points to fit a circle")
    on = on[keep] @ across.T
    slices, own = np.unique(own[keep], return_inverse=True)

    return start + solvers.circle_axis(on, own, len(slices), 0.012, 0.0005) @ across


def _turn(axis, degrees):
    (x, y, z), a = axis, np.radians(degrees)
    across = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(a) * across + (1 - np.cos(a)) * across @ across


def _least_gap(bone, points, touching=2e-4):
    place, face, distance, height = bone.nearest(points)
    gap = np.where(height < 0, -distance, distance)
    least = gap.argmin()
    if distance[least] < touching:
        return gap[least], _unit(bone.normals(face[least : least + 1])[0])
    return gap[least], _unit(points[least] - place[least]) * np.sign(gap[least])


def _rolling(still, moving, axis, start, bends, apart, near=0.07, rounds=20, settled=1e-5):
    flat = np.stack([(one := _unit(np.cross(axis, [0.0, 1.0, 0.0]))), np.cross(axis, one)])
    (A, B), (bone, other) = (
        [V[np.linalg.norm(V - start, axis=1) < near] for V, _ in (still, moving)],
        [Surface(*mesh) for mesh in (still, moving)],
    )
    turns, centre = [_turn(axis, degrees) for degrees in bends], np.array(start)
    for _ in range(rounds):
        ways, short = np.empty((len(turns), 2)), np.empty(len(turns))
        for k, turn in enumerate(turns):
            gap, away = _least_gap(bone, (B - centre) @ turn.T + centre)
            back, towards = _least_gap(other, (A - centre) @ turn + centre)
            if back < gap:
                gap, away = back, -turn @ towards
            ways[k], short[k] = flat @ (away - turn.T @ away), apart - gap
        move = solvers.least_squares(ways, short) @ flat
        centre = centre + move
        if np.linalg.norm(move) < settled:
            return centre
    raise ValueError("the joint finds no place at which one bone rolls on the other")


def _flat(A):
    return solvers.principal_ways(A)[2]


def _glide(A, B, lying=0.02):
    on = A[Tree(B).query(A)[0] < lying]
    centre, normal = on.mean(0), _flat(A)
    middle = B.mean(0) * [0.0, 1.0, 1.0]
    across = np.array([normal[0], normal[2]])
    depth = (np.array([centre[0] - middle[0], centre[2] - middle[2]]) @ across) / (across @ across)
    return centre - depth * normal


def _position(spec, structures, mesh=lattice.part_mesh):
    if spec == "origin":
        return np.zeros(3)
    ((kind, refs),) = spec.items()
    if kind == "centre":
        pts = _points(structures, refs, mesh)
        return (pts.min(0) + pts.max(0)) / 2
    second = _points(structures, refs[1:], mesh)
    if kind == "roll":
        first, faces = meshops.merge([mesh(p) for p in _parts(structures, refs[0])])
        return _roll(first, faces, second)
    first = _points(structures, refs[:1], mesh)
    return {"between": _between, "ball": _ball, "glide": _glide}[kind](first, second)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _placed(joint, structures, mesh=lattice.part_mesh):
    if "rolling" not in joint["at"]:
        return _position(joint["at"], structures, mesh), {}
    spec = joint["at"]["rolling"]
    still, moving = (meshops.merge([mesh(p) for p in _parts(structures, ref)]) for ref in spec["bones"])
    start = _ball(still[0], moving[0])
    axis = _axis(joint["dof"]["flexion"], start, None, moving[0].mean(0), structures, mesh)
    bends = np.arange(spec["from"], spec["to"] + 1, 10)
    return _rolling(still, moving, axis, start, bends, spec["apart"]), {"flexion": axis}


def _axis(spec, position, child, bound, structures, mesh=lattice.part_mesh):
    axis = spec["axis"]
    if axis == "bone":
        axis = _unit(child - position)
    elif isinstance(axis, dict) and "towards" in axis:
        axis = _unit(_position(axis["towards"], structures, mesh) - position)
    elif isinstance(axis, dict) and "across" in axis:
        pts = _points(structures, axis["across"], mesh)
        near = pts[np.linalg.norm(pts - position, axis=1) < axis.get("reach", 0.045)]
        axis = solvers.principal_ways(near)[0]
    elif isinstance(axis, dict):
        ((kind, refs),) = axis.items()
        if kind not in ("normal", "level"):
            raise ValueError(f"unknown axis {kind!r}")
        pts = _points(structures, refs, mesh)
        normal = _flat(pts)
        if normal @ (pts.mean(0) - position) < 0:
            normal = -normal
        axis = normal if kind == "normal" else _unit(np.cross([0.0, 1.0, 0.0], normal))
    else:
        axis = _unit(axis)
    if "positive" in spec:
        if bound is None:
            raise ValueError("`positive` needs bones bound to the joint")
        if np.cross(axis, bound - position) @ np.asarray(spec["positive"], float) < 0:
            axis = -axis
    return axis


def _rigid_rule(rules, sid, key):
    best = None
    for ref, joint in rules.items():
        rule_sid, _, pattern = ref.partition("/")
        if rule_sid == sid and (not pattern or fnmatch.fnmatchcase(key, pattern)):
            if best is None or pattern:
                best = joint
    return best


def _turned(base, turns):
    held = {}
    for name, entry in base.items():
        parent = held.get(entry["spec"]["parent"])
        held[name] = turns.get(name, parent)
        for rotation, spec in entry["dof"].items():
            if parent is not None and isinstance(spec["axis"], list):
                entry["axes"][rotation] = parent @ entry["axes"][rotation]


def build(config_path=RIG / "joints.yaml", mesh=None):
    turns, body = {}, BODY if mesh is None else BODIES[0]
    if body != BODIES[0]:
        turns = bodies.turns(body)
    mesh = mesh or lattice.part_mesh
    config = tables.read(config_path)
    structures = {s.id: s for s in catalog.load()}
    rules = config["binding"]["rigid"]

    base = {}
    for joint in config["joints"]:
        position, axes = _placed(joint, structures, mesh)
        paired = joint.get("side") == "paired"
        if not paired:
            position[0] = 0.0
        base[joint["name"]] = {"spec": joint, "position": position, "paired": paired, "axes": axes}
    bound = {}
    for s in structures.values():
        for part in s.parts if s.layer == "bones" else ():
            joint = _rigid_rule(rules, s.id, part.key or s.id)
            if joint:
                bound.setdefault(joint, []).append(mesh(part)[0])
    children = {}
    for joint in config["joints"]:
        children.setdefault(joint["parent"], []).append(joint["name"])
    for name, entry in base.items():
        dof = entry["spec"].get("dof", {})
        dof = config["dof_sets"][dof] if isinstance(dof, str) else dof
        child = base[children[name][0]]["position"] if name in children else None
        centre = np.concatenate(bound[name]).mean(0) if name in bound else None
        entry["dof"] = dof
        entry["axes"] = {
            k: entry["axes"][k] if k in entry["axes"] else _axis(v, entry["position"], child, centre, structures, mesh)
            for k, v in dof.items()
        }
        entry["ends"] = [
            _position(v["axis"]["towards"], structures, mesh) for v in dof.values() if "towards" in v["axis"]
        ]
    if turns:
        _turned(base, turns)

    names, parents, positions, axes, eases, twists, ends = [], [], [], {}, {}, {}, {}
    for name, entry in base.items():
        parent = entry["spec"]["parent"]
        for side in ("_r", "_l") if entry["paired"] else ("",):
            left = side == "_l"
            parent_name = None if parent is None else parent + (side if base[parent]["paired"] else "")
            position = entry["position"] * (MIRROR_POINT if left else 1.0)
            parents.append(names.index(parent_name) if parent_name else -1)
            names.append(name + side)
            positions.append(position)
            axes[name + side] = {k: v * (MIRROR_AXIS if left else 1.0) for k, v in entry["axes"].items()}
            ends |= {len(names) - 1: end * (MIRROR_POINT if left else 1.0) for end in entry["ends"]}
            if "twist" in entry["spec"]:
                twists[len(names) - 1] = tuple(entry["spec"]["twist"])
            for step in range(entry["spec"].get("ease", 0)):
                eases.setdefault(names.index(name + side), []).append(len(names))
                parents.append(parents[names.index(name + side)])
                names.append(f"{name}_ease{step + 1}{side}")
                positions.append(position)
                axes[names[-1]] = {}
    twin = {"_r": "_l", "_l": "_r"}
    mirror = np.array([names.index(n[:-2] + twin[n[-2:]]) if n[-2:] in twin else i for i, n in enumerate(names)])
    follows = {}
    for rule in config.get("drivers", {}).get("follow", []):
        point = _position(rule["at"], structures, mesh)
        rule["point"] = [round(float(v), 6) for v in point]
        for side, flip in (("_r", 1.0), ("_l", MIRROR_POINT)):
            follows[names.index(rule["joint"] + side)] = (names.index(rule["of"] + side), point * flip)
    chains, positions = config["chains"], np.array(positions)
    driven = tuple(name for name in names if base.get(name[:-2], base.get(name, {})).get("spec", {}).get("driven"))
    made = Skeleton(names, parents, positions, axes, chains, mirror, config, eases, follows, twists, {}, driven, body)
    made.ends = ends
    if "forearm" in base:
        made.forearm_direction = _forearm_direction(structures, mesh)
    return _with_riders(made, config.get("riders", {}))


FRAME = ("rigid", "along_chain", "follow_structure", "follow", "reach")


def frame(log=print, body=BODY):
    stored = build_of(body) / "frame.pkl"
    kept.apart("frame", "rig._store_frame", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def _store_frame():
    whole = build()
    binding = {name: found for name, found in whole.config["binding"].items() if name in FRAME}
    made = replace(whole, config={"limbs": whole.config["limbs"], "binding": binding}, forearm_direction=None)
    (BUILD / "frame.pkl").write_bytes(pickle.dumps(made, protocol=pickle.HIGHEST_PROTOCOL))


def _with_riders(skeleton, specs):
    if not specs:
        return skeleton
    names, parents, positions = list(skeleton.names), list(skeleton.parents), list(skeleton.positions)
    axes, keeps, glides, mirror = dict(skeleton.axes), {}, {}, list(skeleton.mirror)
    for name, spec in specs.items():
        by = spec.get("glides", {}).get("of", spec["parent"]) + "_r"
        at = skeleton.positions[skeleton.index(by)] + bodies.place(skeleton, by, spec["at"])[0]
        for side, flip in (("_r", 1.0), ("_l", MIRROR_POINT)):
            if "keeps" in spec:
                kept = spec["keeps"] if spec["keeps"] in skeleton.names else spec["keeps"] + side
                keeps[len(names)] = skeleton.index(kept)
            else:
                glides[len(names)] = Share(skeleton.index(spec["glides"]["of"] + side), spec["glides"]["share"])
            mirror.append(len(names) + (1 if side == "_r" else -1))
            parents.append(skeleton.index(spec["parent"] + side))
            names.append(name + side)
            positions.append(at * flip)
            axes[names[-1]] = {}
    positions, mirror = np.array(positions), np.array(mirror)
    made = replace(skeleton, names=names, parents=parents, positions=positions, axes=axes, mirror=mirror)
    return replace(made, keeps=keeps, glides=glides)


def _chain_weights(skeleton, heights):
    chain = skeleton.config["binding"]["along_chain"]["joints"]
    idx = [skeleton.index(n) for n in chain]
    y = skeleton.positions[idx, 1]
    W = np.zeros((len(heights), len(skeleton.names)))
    for row, h in enumerate(heights):
        for k in range(1, len(chain)):
            below = y[k] - y[k - 1] if k > 1 else y[k + 1] - y[k]
            above = y[k + 1] - y[k] if k + 1 < len(chain) else below
            lo, hi = y[k] - below / 2, y[k] + above / 2
            t = np.clip((h - lo) / (hi - lo), 0, 1)
            t = t * t * (3 - 2 * t)
            if k == 1:
                W[row, idx[0]] = 1 - t
            else:
                W[row, idx[k - 1]] *= 1 - t
            W[row, idx[k]] = t
        W[row] /= W[row].sum()
    return W


def bone_weights(skeleton, meshes, gliding=True):
    binding = skeleton.config["binding"]
    out = {}
    along = binding["along_chain"]["structures"]
    keys, heights = [], []
    for sid in along:
        for key, V, _ in meshes.get(sid, []):
            keys.append((sid, key))
            heights.append((V[:, 1].min() + V[:, 1].max()) / 2)
    for key, w in zip(keys, _chain_weights(skeleton, heights)):
        out[key] = w
    source = binding["follow_structure"]
    for sid, mapping in binding["follow"].items():
        for key, _, _ in meshes.get(sid, []):
            out[(sid, key)] = np.mean([out[(source, k)] for k in mapping[key]], axis=0)
    for sid in {ref.partition("/")[0] for ref in binding["rigid"]}:
        for key, _, _ in meshes.get(sid, []):
            joint = _rigid_rule(binding["rigid"], sid, key)
            j, w = skeleton.index(joint if joint in skeleton.names else joint + "_r"), np.zeros(len(skeleton.names))
            w[j if gliding or j not in skeleton.glides else skeleton.glides[j].of] = 1.0
            out[(sid, key)] = w
    return out
