"""What the mechanics take from the figure: the right half of a body at rest, and where its muscles are fixed (ADR 64).

A muscle's ends are chosen in `rig/tissue.yaml` among the bones and tendons it lies on in the model, as stretch.py finds
them; how far such an end reaches is told from the model alone: the points of its surface that lie on that bone. An end
the table names and the model does not have is refused.
"""

import functools
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .. import catalog, lattice, meshops, rig, stretch, tables
from ..paths import RIG

TABLE = RIG / "tissue.yaml"
SAMPLING = 0.001  # metres between the points that stand for a surface
ENOUGH = 6  # points of an end from which on nothing further off is looked for
LOWER = 0.03  # metres of a long bone's lower end that its epicondyles are looked for in


@dataclass
class Half:
    skeleton: rig.Skeleton
    soft: dict  # structure id -> (V, F)
    bones: dict  # structure id, or structure/part -> (V, F)
    weights: dict  # the same names -> weights (J,) of the joints that carry the bone

    def parts(self, structure):
        """The names of a bone's parts."""
        return [name for name in self.bones if name.partition("/")[0] == structure]

    def bone_matrices(self, names, matrices):
        """What takes each of these bones from rest to a pose, for its skin matrices (J, 4, 4)."""
        return np.einsum("bj,jik->bik", np.array([self.weights[name] for name in names]), matrices)


def stilled(half, still):
    """The half with some soft structures as bones: what does not move in a region's poses, as the fascia of the back
    does not when the arm goes round the shoulder. `still`: {structure: joint that carries it}."""
    soft, bones, weights = dict(half.soft), dict(half.bones), dict(half.weights)
    for name, joint in still.items():
        bones[name] = soft.pop(name)
        weights[name] = np.eye(len(half.skeleton.names))[half.skeleton.index(joint)]
    return Half(half.skeleton, soft, bones, weights)


def ways(matrices):
    """(b,) one number for all bones that move alike, by their `matrices` (b, 4, 4) in each of some poses."""
    goes = np.stack(matrices, axis=1).reshape(len(matrices[0]), -1)
    return np.unique(np.round(goes, 9) + 0.0, axis=0, return_inverse=True)[1].ravel()


def goes_with(half, name, bones, alike):
    """(the number in `alike` (b,) of those of the `bones` that most of a soft structure's surface lies nearest to, the
    one that each of its points (n,) does)."""
    V, F = half.soft[name]
    nearest = np.argmin([away(V, *half.bones[bone]) for bone in bones], axis=0)
    way = alike[nearest]
    whole = (way[F] == way[F[:, :1]]).all(1)
    return int(np.bincount(way[F[whole, 0]], meshops.face_areas(V, F)[whole]).argmax()), nearest


def beside(half, names, bones, matrices):
    """The half with some soft structures that a region does not work out as walls round it, bones of the name `beside/`
    and that of the bone they go with. Each point goes with that of the region's `bones` which it lies nearest to, and
    the structure as most of its surface does; those that go alike in all poses (`matrices`) make one wall. What of a
    structure lies nearer to a bone that goes another way is left out: a wall is open where a joint turns."""
    alike, walls = ways(matrices), {}
    for name in names:
        V, F = half.soft[name]
        way, nearest = goes_with(half, name, bones, alike)
        used, at = np.unique(F[(alike[nearest] == way)[F].all(1)], return_inverse=True)
        walls.setdefault(way, []).append((V[used], at.reshape(-1, 3)))
    shapes, weights = dict(half.bones), dict(half.weights)
    for way, parts in walls.items():
        bone = bones[int(np.argmax(alike == way))]
        starts = np.cumsum([0, *(len(V) for V, _ in parts)])
        shapes[f"beside/{bone}"] = (
            np.concatenate([V for V, _ in parts]),
            np.concatenate([F + start for (_, F), start in zip(parts, starts)]),
        )
        weights[f"beside/{bone}"] = half.weights[bone]
    return Half(half.skeleton, half.soft, shapes, weights)


def load():
    """The right half of the body at work, midline structures whole, as the geometry stage left it."""
    layer = {s.id: s.layer for s in catalog.load()}
    meshes, skeleton = lattice.load_meshes(), rig.build()
    soft, bones, weights = {}, {}, {}
    fixed = rig.bone_weights(skeleton, meshes)
    for sid, parts in meshes.items():
        for key, V, F in parts:
            V, F = V.astype(np.float64), F.astype(np.int64)
            if layer[sid] == "bones":
                name = sid if key == sid else f"{sid}/{key}"
                bones[name], weights[name] = (V, F), fixed[(sid, key)]
            else:
                soft[sid] = V, F
    return Half(skeleton, soft, bones, weights)


@functools.cache
def _tree(V, F):
    return cKDTree(meshops.surface_points(V.it, F.it, SAMPLING)[0])


class _Same:
    """An array as the key of a cache: itself."""

    def __init__(self, it):
        self.it = it

    def __hash__(self):
        return id(self.it)

    def __eq__(self, other):
        return self.it is other.it


def away(P, V, F):
    """The distance of points from a surface, to about half of SAMPLING."""
    return nearest(P, V, F)[0]


def nearest(P, V, F, within=np.inf):
    """That distance, and the place on the surface; no further `within`, beyond it none: inf, and any place."""
    tree = _tree(_Same(V), _Same(F))
    far, which = tree.query(P, distance_upper_bound=within)
    return far, tree.data[np.minimum(which, len(tree.data) - 1)]


def _epicondyle(V, beside):
    """The outermost place of the lower end of a long bone with the points V, on the side of the places `beside` it."""
    low = V[V[:, 1] < V[:, 1].min() + LOWER]
    return low[(np.sign(beside[:, 0].mean() - low[:, 0].mean()) * low[:, 0]).argmax()]


def ends(half, structure, spec):
    """{"from": {partner: points}, "to": ...} of a structure: which points of its surface each end holds, by the bone's
    part or the soft structure it is joined to. The distance that counts as lying on it is that of stretch.py, wider
    only where so few points lie there."""
    V, out = half.soft[structure][0], {}
    for end in ("from", "to"):
        partners = [part for name in spec[end] for part in (half.parts(name) or [name])]
        for name in partners:
            if name not in half.bones and name not in half.soft:
                raise ValueError(f"{structure}: {end} names {name!r}, which the figure does not have")
        d = {name: away(V, *(half.bones.get(name) or half.soft[name])) for name in partners}
        for reach in (stretch.CONTACT, *stretch.REACH):
            found = {name: np.flatnonzero(near < reach) for name, near in d.items()}
            if sum(map(len, found.values())) >= ENOUGH:
                break
        for bone, far in spec.get("sheet", {}).items() if end == "from" else ():
            found |= {name: np.flatnonzero(d[name] < max(far, reach)) for name in half.parts(bone)}
        for bone, (joint, low, high) in spec.get("heights", {}).items():
            above = V[:, 1] - half.skeleton.positions[half.skeleton.index(f"{joint}_r")][1]
            found |= {name: at[(above[at] >= low) & (above[at] <= high)]
                      for name, at in found.items() if name in (bone, *half.parts(bone))}  # fmt: skip
        for bone, far in spec.get("below", {}).items() if end == "from" else ():
            found |= {name: at[V[at, 1] >= _epicondyle(half.bones[name][0], V[at])[1] - far]
                      for name, at in found.items() if name in half.parts(bone) and len(at)}  # fmt: skip
        if sum(map(len, found.values())) < stretch.MIN_CONTACTS:  # the least that stretch.py calls an attachment
            raise ValueError(f"{structure} does not lie on {', '.join(spec[end])}: its end is not defined")
        out[end] = {name: at for name, at in found.items() if len(at)}
    middle = {end: V[np.concatenate(list(own.values()))].mean(0) for end, own in out.items()}
    if "tip" in spec:  # joined to its partner only as far as this from the last place where they touch
        at = np.concatenate(list(out["to"].values()))
        last = V[at[np.linalg.norm(V[at] - middle["from"], axis=1).argmax()]]
        out["to"] = {n: p[np.linalg.norm(V[p] - last, axis=1) <= spec["tip"]] for n, p in out["to"].items()}
    if "upto" in spec:  # beyond this share of the way it lies on the bone and is not fixed to it
        at = np.concatenate(list(out["from"].values()))
        first = V[at[np.linalg.norm(V[at] - middle["to"], axis=1).argmax()]]
        way = middle["to"] - first
        share = {n: (V[p] - first) @ way / (way @ way) for n, p in out["from"].items()}
        out["from"] = {
            n: p[share[n] <= spec["upto"]] for n, p in out["from"].items() if (share[n] <= spec["upto"]).any()
        }
    return out


def table():
    return tables.read(TABLE)
