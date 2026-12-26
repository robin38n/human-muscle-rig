"""Skeleton and rigid bone binding, derived from the bone meshes and rig/joints.yaml."""

import fnmatch
import pickle
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import cKDTree

from . import catalog, geometry, kept, tables
from .paths import BODIES, BODY, BUILD, RIG, build_of

MIRROR_AXIS = np.array([1.0, -1.0, -1.0])  # a rotation axis seen in the mirror (x -> -x) is a pseudo-vector
MIRROR_POINT = np.array([-1.0, 1.0, 1.0])


@dataclass
class Skeleton:
    names: list
    parents: list  # index of the parent joint, -1 for the root
    positions: np.ndarray  # (J, 3) rest positions in model space
    axes: dict  # joint name -> {rotation name: unit axis}, in the order the rotations compose
    chains: dict  # name -> [joint names]
    mirror: np.ndarray  # (J,) index of each joint's twin on the other body side (itself on the midline)
    config: dict
    eases: dict = field(default_factory=dict)  # joint index -> [in-between joint indices], smallest share first
    # joint index -> (joint it follows, rest position of the point on that joint it keeps pointing at)
    follows: dict = field(default_factory=dict)
    twists: dict = field(default_factory=dict)  # joint index -> (from, to) along its bone, see joints.yaml
    keeps: dict = field(default_factory=dict)  # joint index -> the joint whose turn it keeps, see `riders`
    # names of the joints that only a rule under `drivers` turns, in their order: a set has another in every process,
    # and the stored models with it other bytes
    driven: tuple = ()
    body: str = BODIES[0]  # whose it is (paths.BODIES)

    def index(self, name):
        return self.names.index(name)

    def below(self, joint):
        """A joint and every joint that hangs on it, in their order; its own in-between joints hang beside it."""
        out, inside = [joint], {joint}
        for j, parent in enumerate(self.parents):  # parents come before their children
            if parent in inside:
                out.append(j)
                inside.add(j)
        return out

    def helpers(self, joint):
        """The joints that move tissue for a joint beside itself: its in-between joints and the riders on its bone."""
        return [*self.eases.get(joint, ()), *(rider for rider in self.keeps if self.parents[rider] == joint)]

    @property
    def offsets(self):
        """Rest translation of each joint relative to its parent."""
        parent_pos = np.where(np.array(self.parents)[:, None] >= 0, self.positions[np.maximum(self.parents, 0)], 0.0)
        return self.positions - parent_pos

    @property
    def hinges(self):
        """Joints with in-between joints that bend about one axis (elbow, knee); a turn about their own bone does not
        count. Not those that hand their tissue along the bone (`twists`)."""
        helpers = {h for between in self.eases.values() for h in between}
        out = []
        for joint in self.eases:
            child = next(j for j, p in enumerate(self.parents) if p == joint and j not in helpers)
            bone = self.positions[child] - self.positions[joint]
            bone /= np.linalg.norm(bone)
            bends = [axis for axis in self.axes[self.names[joint]].values() if abs(axis @ bone) < 1 - 1e-9]
            if joint not in self.twists and len(bends) == 1:
                out.append(joint)
        return out

    def joints(self, target):
        """Joint names a pose entry addresses: a chain, one joint, or both twins of a paired joint."""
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


def _points(structures, refs, mesh=geometry.part_mesh):
    return np.concatenate([mesh(p)[0] for ref in refs for p in _parts(structures, ref)])


def _facing(A, B, reach, enough):
    """Points of A within `reach` of B; the reach grows until there are `enough` of them."""
    tree = cKDTree(B)
    while reach < 0.08:
        near = A[tree.query(A, distance_upper_bound=reach)[0] < np.inf]
        if len(near) >= enough:
            return near
        reach *= 1.4
    raise ValueError("the two bones do not come near each other")


def _between(A, B):
    """Middle of the gap where two bones meet."""
    return (_facing(A, B, 0.004, 12).mean(0) + _facing(B, A, 0.004, 12).mean(0)) / 2


def _ball(A, B):
    """Centre of the sphere fitted to the surface of A that sits in B.

    A shallow patch fits a sphere on either side; the patch grows until the centre lies inside the bone.
    """
    inward = A.mean(0)
    for reach in (0.012, 0.018, 0.026, 0.036):
        patch = _facing(A, B, reach, 40)
        solution = np.linalg.lstsq(np.c_[2 * patch, np.ones(len(patch))], (patch**2).sum(1), rcond=None)[0]
        centre = solution[:3]
        radius = np.sqrt(max(solution[3] + centre @ centre, 0.0))
        middle = patch.mean(0)
        if 0.008 < radius < 0.045 and (centre - middle) @ (inward - middle) > 0:
            return centre
    raise ValueError("no rounded bone end found")


def _flat(A):
    """Unit normal of the plane of a flat bone."""
    return np.linalg.svd(A - A.mean(0), full_matrices=False)[2][2]


def _glide(A, B, lying=0.02):
    """Point inside the body about which the flat bone A turns while it stays lying on B.

    It sits on the normal of A through the middle of the part that lies on B, where that line passes
    closest to the vertical axis through the middle of B on the midline of the body.
    """
    on = A[cKDTree(B).query(A)[0] < lying]
    centre, normal = on.mean(0), _flat(A)
    middle = B.mean(0) * [0.0, 1.0, 1.0]
    across = np.array([normal[0], normal[2]])
    depth = (np.array([centre[0] - middle[0], centre[2] - middle[2]]) @ across) / (across @ across)
    return centre - depth * normal


def _position(spec, structures, mesh=geometry.part_mesh):
    if spec == "origin":
        return np.zeros(3)
    ((kind, refs),) = spec.items()
    if kind == "centre":
        pts = _points(structures, refs, mesh)
        return (pts.min(0) + pts.max(0)) / 2
    first, second = _points(structures, refs[:1], mesh), _points(structures, refs[1:], mesh)
    return {"between": _between, "ball": _ball, "glide": _glide}[kind](first, second)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _axis(spec, position, child, bound, structures, mesh=geometry.part_mesh):
    """Rotation axis of one named rotation, signed so that a positive angle moves `bound` towards the hint."""
    axis = spec["axis"]
    if axis == "bone":
        axis = _unit(child - position)
    elif isinstance(axis, dict) and "across" in axis:
        pts = _points(structures, axis["across"], mesh)
        near = pts[np.linalg.norm(pts - position, axis=1) < axis.get("reach", 0.045)]
        axis = np.linalg.svd(near - near.mean(0), full_matrices=False)[2][0]
    elif isinstance(axis, dict):
        ((kind, refs),) = axis.items()
        if kind not in ("normal", "level"):
            raise ValueError(f"unknown axis {kind!r}")
        pts = _points(structures, refs, mesh)
        normal = _flat(pts)
        if normal @ (pts.mean(0) - position) < 0:  # from the joint out to the bone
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
    """The joint a bone part is fixed to: the most specific matching line of `binding.rigid`."""
    best = None
    for ref, joint in rules.items():
        rule_sid, _, pattern = ref.partition("/")
        if rule_sid == sid and (not pattern or fnmatch.fnmatchcase(key, pattern)):
            if best is None or pattern:
                best = joint
    return best


def _turned(base, turns):
    """Axes written as vectors stand as the male body holds its limbs; where this one's parent segment stands another
    way at rest (shape.turns), they turn with it."""
    held = {}
    for name, entry in base.items():  # parents come before their children
        parent = held.get(entry["spec"]["parent"])
        held[name] = turns.get(name, parent)
        for rotation, spec in entry["dof"].items():
            if parent is not None and isinstance(spec["axis"], list):
                entry["axes"][rotation] = parent @ entry["axes"][rotation]


def build(config_path=RIG / "joints.yaml", mesh=None):
    """The skeleton on the bones of the body at work, or on those that `mesh(part)` gives (geometry.source_mesh)."""
    turns, body = {}, BODY if mesh is None else BODIES[0]
    if body != BODIES[0]:
        from . import shape  # it needs this module

        turns = shape.turns(body)
    mesh = mesh or geometry.part_mesh
    config = tables.read(config_path)
    structures = {s.id: s for s in catalog.load()}
    rules = config["binding"]["rigid"]

    # right side and midline first: positions, then axes (which need child and bound-bone positions)
    base = {}
    for joint in config["joints"]:
        position = _position(joint["at"], structures, mesh)
        paired = joint.get("side") == "paired"
        if not paired:
            position[0] = 0.0
        base[joint["name"]] = {"spec": joint, "position": position, "paired": paired}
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
        entry["axes"] = {k: _axis(v, entry["position"], child, centre, structures, mesh) for k, v in dof.items()}
    if turns:
        _turned(base, turns)

    names, parents, positions, axes, eases, twists = [], [], [], {}, {}, {}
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
            if "twist" in entry["spec"]:
                twists[len(names) - 1] = tuple(entry["spec"]["twist"])
            for step in range(entry["spec"].get("ease", 0)):  # in-between joints: same place, same parent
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
        rule["point"] = [round(float(v), 6) for v in point]  # exported with the drivers
        for side, flip in (("_r", 1.0), ("_l", MIRROR_POINT)):
            follows[names.index(rule["joint"] + side)] = (names.index(rule["of"] + side), point * flip)
    chains, positions = config["chains"], np.array(positions)
    driven = tuple(name for name in names if base.get(name[:-2], base.get(name, {})).get("spec", {}).get("driven"))
    made = Skeleton(names, parents, positions, axes, chains, mirror, config, eases, follows, twists, {}, driven, body)
    return _with_riders(made, config.get("riders", {}))


# what the geometry, the weight field and the lighter model's surface ask of `binding`
FRAME = ("rigid", "along_chain", "follow_structure", "follow", "reach")


def frame(log=print, body=BODY):
    """A body's skeleton with no more of joints.yaml than the geometry, the weight field and the lighter model's surface
    ask for, kept by itself (kept.apart): an edit of the rest of that table (how muscles are held, strung and laid, what
    drives the joints) leaves them standing. It is brought up to date before one of them is asked for."""
    stored = build_of(body) / "frame.pkl"
    kept.apart("frame", "rig._store_frame", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def _store_frame():
    whole = build()
    binding = {name: found for name, found in whole.config["binding"].items() if name in FRAME}
    made = replace(whole, config={"limbs": whole.config["limbs"], "binding": binding})
    (BUILD / "frame.pkl").write_bytes(pickle.dumps(made, protocol=pickle.HIGHEST_PROTOCOL))


def _with_riders(skeleton, specs):
    """The skeleton with its `riders` at the end: joints that ride on a bone and keep the turn of another joint."""
    if not specs:
        return skeleton
    from . import shape  # it needs this module

    names, parents, positions = list(skeleton.names), list(skeleton.parents), list(skeleton.positions)
    axes, keeps, mirror = dict(skeleton.axes), {}, list(skeleton.mirror)
    for name, spec in specs.items():
        parent = spec["parent"] + "_r"
        at = skeleton.positions[skeleton.index(parent)] + shape.place(skeleton, parent, spec["at"])[0]
        for side, flip in (("_r", 1.0), ("_l", MIRROR_POINT)):
            kept = spec["keeps"] if spec["keeps"] in skeleton.names else spec["keeps"] + side
            keeps[len(names)] = skeleton.index(kept)
            mirror.append(len(names) + (1 if side == "_r" else -1))
            parents.append(skeleton.index(spec["parent"] + side))
            names.append(name + side)
            positions.append(at * flip)
            axes[names[-1]] = {}
    positions, mirror = np.array(positions), np.array(mirror)
    return replace(skeleton, names=names, parents=parents, positions=positions, axes=axes, mirror=mirror, keeps=keeps)


def _chain_weights(skeleton, heights):
    """Weights along the spine chain for parts at the given heights.

    Each chain joint carries the segment above it; weights cross-fade around every joint so that
    a row of rigid parts bends as a smooth curve instead of kinking at the joints.
    """
    chain = skeleton.config["binding"]["along_chain"]["joints"]
    idx = [skeleton.index(n) for n in chain]
    y = skeleton.positions[idx, 1]  # joint heights, ascending; the first joint carries everything below
    W = np.zeros((len(heights), len(skeleton.names)))
    for row, h in enumerate(heights):
        for k in range(1, len(chain)):
            below = y[k] - y[k - 1] if k > 1 else y[k + 1] - y[k]
            above = y[k + 1] - y[k] if k + 1 < len(chain) else below
            lo, hi = y[k] - below / 2, y[k] + above / 2
            t = np.clip((h - lo) / (hi - lo), 0, 1)
            t = t * t * (3 - 2 * t)
            # weight moves from the joint below to this joint
            if k == 1:
                W[row, idx[0]] = 1 - t
            else:
                W[row, idx[k - 1]] *= 1 - t
            W[row, idx[k]] = t
        W[row] /= W[row].sum()
    return W


def bone_weights(skeleton, meshes):
    """One weight vector per rigid bone part of the right side and the midline: {(structure id, part key): (J,)}.

    The left twin of a part uses the same vector with the joints swapped: `w[skeleton.mirror]`.
    """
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
            w = np.zeros(len(skeleton.names))
            w[skeleton.index(joint if joint in skeleton.names else joint + "_r")] = 1.0
            out[(sid, key)] = w
    return out
