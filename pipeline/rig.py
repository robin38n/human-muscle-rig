"""Skeleton and rigid bone binding, derived from the bone meshes and rig/joints.yaml."""

from dataclasses import dataclass

import numpy as np
import yaml

from . import catalog, geometry
from .paths import RIG


@dataclass
class Skeleton:
    names: list
    parents: list  # index of the parent joint, -1 for the root
    positions: np.ndarray  # (J, 3) rest positions in model space
    dof: dict  # name -> unit axis
    chains: dict  # name -> [joint names]
    config: dict

    def index(self, name):
        return self.names.index(name)

    @property
    def offsets(self):
        """Rest translation of each joint relative to its parent."""
        parent_pos = np.where(np.array(self.parents)[:, None] >= 0, self.positions[np.maximum(self.parents, 0)], 0.0)
        return self.positions - parent_pos


def _part_points(structures, ref):
    sid, _, key = ref.partition("/")
    s = structures[sid]
    parts = [p for p in s.parts if not key or p.key == key]
    if not parts:
        raise KeyError(f"no part {ref!r} in the catalog")
    return np.concatenate([geometry.part_mesh(p)[0] for p in parts])


def build(config_path=RIG / "joints.yaml"):
    config = yaml.safe_load(open(config_path, encoding="utf-8"))
    structures = {s.id: s for s in catalog.load()}
    names, parents, positions = [], [], []
    for joint in config["joints"]:
        if joint["at"] == "origin":
            position = np.zeros(3)
        else:
            pts = np.concatenate([_part_points(structures, ref) for ref in joint["at"]])
            position = (pts.min(0) + pts.max(0)) / 2
            position[0] = 0.0  # all joints of this rig are midline joints
        parents.append(names.index(joint["parent"]) if joint["parent"] else -1)
        names.append(joint["name"])
        positions.append(position)
    dof = {k: np.asarray(v, float) / np.linalg.norm(v) for k, v in config["dof"].items()}
    return Skeleton(names, parents, np.array(positions), dof, config["chains"], config)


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
    """One weight vector per rigid bone part: {(structure id, part key): (J,) array}."""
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
    for sid, joint in binding["rigid"].items():
        w = np.zeros(len(skeleton.names))
        w[skeleton.index(joint)] = 1.0
        for key, _, _ in meshes.get(sid, []):
            out[(sid, key)] = w
    return out
