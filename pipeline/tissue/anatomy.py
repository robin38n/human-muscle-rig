import functools
from dataclasses import dataclass

import numpy as np

from .. import catalog, meshops, rig, shaping, stretch, tables
from ..paths import RIG
from ..tree import Tree
from . import measure

TABLE = RIG / "tissue.yaml"
SAMPLING = 0.001
ENOUGH = 6
LOWER, ASIDE = 0.03, 0.004


@dataclass
class Half:
    skeleton: rig.Skeleton
    soft: dict
    bones: dict
    weights: dict

    def parts(self, structure):
        return [name for name in self.bones if name.partition("/")[0] == structure]

    def bone_matrices(self, names, matrices):
        return np.einsum("bj,jik->bik", np.array([self.weights[name] for name in names]), matrices)


def stilled(half, still):
    soft, bones, weights = dict(half.soft), dict(half.bones), dict(half.weights)
    for name, joint in still.items():
        bones[name] = soft.pop(name)
        weights[name] = np.eye(len(half.skeleton.names))[half.skeleton.index(joint)]
    return Half(half.skeleton, soft, bones, weights)


def ways(matrices):
    goes = np.stack(matrices, axis=1).reshape(len(matrices[0]), -1)
    return np.unique(np.round(goes, 9) + 0.0, axis=0, return_inverse=True)[1].ravel()


def goes_with(half, name, bones, alike):
    V, F = half.soft[name]
    nearest = np.argmin([away(V, *half.bones[bone]) for bone in bones], axis=0)
    way = alike[nearest]
    whole = (way[F] == way[F[:, :1]]).all(1)
    return int(np.bincount(way[F[whole, 0]], meshops.face_areas(V, F)[whole]).argmax()), nearest


def beside(half, names, bones, matrices):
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
    layer = {s.id: s.layer for s in catalog.load()}
    meshes, skeleton = shaping.meshes(), rig.build()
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
    points = meshops.surface_points(V.it, F.it, SAMPLING)[0]
    return Tree(points), points[-1:].copy()


class _Same:
    def __init__(self, it):
        self.it = it

    def __hash__(self):
        return id(self.it)

    def __eq__(self, other):
        return self.it is other.it


@functools.cache
def _rims(V, F):
    return measure.Enclosure(V.it, F.it)


def inside(points, V, F):
    return _rims(_Same(V), _Same(F)).inside(points)


def release():
    _tree.cache_clear()
    _rims.cache_clear()


def away(P, V, F):
    tree, _ = _tree(_Same(V), _Same(F))
    return tree.query(P)[0]


def nearest(P, V, F, within=np.inf):
    tree, last = _tree(_Same(V), _Same(F))
    far, at = tree.sampled(P, within)
    if len(last):
        at[np.isinf(far)] = last[0]
    return far, at


def _epicondyle(V, beside):
    low = V[V[:, 1] < V[:, 1].min() + LOWER]
    return low[(np.sign(beside[:, 0].mean() - low[:, 0].mean()) * low[:, 0]).argmax()]


def _ridge(V, F, beside):
    tip, P = _epicondyle(V, beside), meshops.surface_points(V, F, SAMPLING)[0]
    P, out = P[P[:, 1] >= tip[1]], np.sign(tip[0] - V[:, 0].mean())
    level = np.floor(P[:, 1] / SAMPLING)
    order = np.lexsort((out * P[:, 0], level))
    return P[order[np.append(np.diff(level[order]) > 0, True)]], out


def on_septum(half, structure, spec):
    (V, F), found = half.soft[structure], {}
    for bone, far in spec.get("septum", {}).items():
        for name in half.parts(bone):
            ridge, out = _ridge(*half.bones[name], V)
            away, at = Tree(ridge).query(V)
            beside = out * (V[:, 0] - ridge[at, 0]) > -ASIDE
            found[name] = np.flatnonzero((away < far) & beside & (meshops.vertex_normals(V, F)[:, 2] > 0))
    return found


def ends(half, structure, spec):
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
        if sum(map(len, found.values())) < stretch.MIN_CONTACTS:
            raise ValueError(f"{structure} does not lie on {', '.join(spec[end])}: its end is not defined")
        out[end] = {name: at for name, at in found.items() if len(at)}
    middle = {end: V[np.concatenate(list(own.values()))].mean(0) for end, own in out.items()}
    if "tip" in spec:
        at = np.concatenate(list(out["to"].values()))
        last = V[at[np.linalg.norm(V[at] - middle["from"], axis=1).argmax()]]
        out["to"] = {n: p[np.linalg.norm(V[p] - last, axis=1) <= spec["tip"]] for n, p in out["to"].items()}
    if "upto" in spec:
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
