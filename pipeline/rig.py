"""Skeleton and rigid bone binding, derived from the bone meshes and rig/joints.yaml."""

import fnmatch
from dataclasses import dataclass, field

import numpy as np
import yaml
from scipy.spatial import cKDTree

from . import catalog, geometry
from .paths import RIG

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

    def index(self, name):
        return self.names.index(name)

    @property
    def offsets(self):
        """Rest translation of each joint relative to its parent."""
        parent_pos = np.where(np.array(self.parents)[:, None] >= 0, self.positions[np.maximum(self.parents, 0)], 0.0)
        return self.positions - parent_pos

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


def _points(structures, refs):
    return np.concatenate([geometry.part_mesh(p)[0] for ref in refs for p in _parts(structures, ref)])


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


def _position(spec, structures):
    if spec == "origin":
        return np.zeros(3)
    ((kind, refs),) = spec.items()
    if kind == "centre":
        pts = _points(structures, refs)
        return (pts.min(0) + pts.max(0)) / 2
    first, second = _points(structures, refs[:1]), _points(structures, refs[1:])
    return {"between": _between, "ball": _ball}[kind](first, second)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _axis(spec, position, child, bound, structures):
    """Rotation axis of one named rotation, signed so that a positive angle moves `bound` towards the hint."""
    axis = spec["axis"]
    if axis == "bone":
        axis = _unit(child - position)
    elif isinstance(axis, dict):
        pts = _points(structures, axis["across"])
        near = pts[np.linalg.norm(pts - position, axis=1) < axis.get("reach", 0.045)]
        axis = np.linalg.svd(near - near.mean(0), full_matrices=False)[2][0]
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


def build(config_path=RIG / "joints.yaml"):
    config = yaml.safe_load(open(config_path, encoding="utf-8"))
    structures = {s.id: s for s in catalog.load()}
    rules = config["binding"]["rigid"]

    # right side and midline first: positions, then axes (which need child and bound-bone positions)
    base = {}
    for joint in config["joints"]:
        position = _position(joint["at"], structures)
        paired = joint.get("side") == "paired"
        if not paired:
            position[0] = 0.0
        base[joint["name"]] = {"spec": joint, "position": position, "paired": paired}
    bound = {}
    for s in structures.values():
        for part in s.parts if s.layer == "bones" else ():
            joint = _rigid_rule(rules, s.id, part.key or s.id)
            if joint:
                bound.setdefault(joint, []).append(geometry.part_mesh(part)[0])
    children = {}
    for joint in config["joints"]:
        children.setdefault(joint["parent"], []).append(joint["name"])
    for name, entry in base.items():
        dof = entry["spec"].get("dof", {})
        dof = config["dof_sets"][dof] if isinstance(dof, str) else dof
        child = base[children[name][0]]["position"] if name in children else None
        centre = np.concatenate(bound[name]).mean(0) if name in bound else None
        entry["axes"] = {k: _axis(v, entry["position"], child, centre, structures) for k, v in dof.items()}

    names, parents, positions, axes, eases = [], [], [], {}, {}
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
            for step in range(entry["spec"].get("ease", 0)):  # in-between joints: same place, same parent
                eases.setdefault(names.index(name + side), []).append(len(names))
                parents.append(parents[names.index(name + side)])
                names.append(f"{name}_ease{step + 1}{side}")
                positions.append(position)
                axes[names[-1]] = {}
    twin = {"_r": "_l", "_l": "_r"}
    mirror = np.array([names.index(n[:-2] + twin[n[-2:]]) if n[-2:] in twin else i for i, n in enumerate(names)])
    return Skeleton(names, parents, np.array(positions), axes, config["chains"], mirror, config, eases)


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
