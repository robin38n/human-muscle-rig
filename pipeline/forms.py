from dataclasses import dataclass, field

import numpy as np

from . import meshops, native
from .paths import BODY, RIG

FITTED = RIG / "tissue"
VERSION = 5
MEANT, LARGEST, STEP = 0.001, 0.003, 5e-5
VOLUME = 0.02
LIMBS = {"arm": ("arm", "shoulder"), "leg": ("leg", "hip")}
WIDTH = 0.05
BESIDE = 0.1


@dataclass
class Form:
    id: str
    joints: list
    index: np.ndarray
    parents: np.ndarray
    poses: np.ndarray
    scale: np.ndarray
    offset: np.ndarray
    factors: np.ndarray
    width: np.ndarray

    @property
    def names(self):
        return [f"{self.id}_{k + 1}" for k in range(len(self.offset))]

    def __call__(self, turns):
        return self._kernel(turns, self.poses, self.scale, self.width) @ self.factors + self.offset

    @staticmethod
    def _kernel(turns, poses, scale, width):
        near = np.einsum("...ji,rji->...rj", np.asarray(turns, float), poses)
        return np.sqrt(np.maximum((1 - near**2) @ scale.T + width**2, 0)).sum(-1)

    @classmethod
    def of(cls, name, skeleton, joints, poses, wanted, width=WIDTH, axes=None):
        turns = np.asarray(poses, float)
        poses, joints, far = turns.copy(), list(joints), 1 - np.einsum("rji,sji->rsj", turns, turns) ** 2
        measures = np.eye(len(joints)) if len(joints) == 1 else np.vstack([np.eye(len(joints)), np.ones(len(joints))])
        counts = np.full(len(measures), BESIDE)
        counts[0] = 1 - counts[1:].sum()
        scale = counts[:, None] ** 2 * measures / np.maximum(far.max((0, 1)), 1e-6)
        width = counts * width
        for joint, axis in (axes or {}).items():
            j, n = joints.index(joint), np.asarray(axis, float) / np.linalg.norm(axis)
            v, w = turns[:, j, :3], turns[:, j, 3:]
            poses[:, j] = np.append(w * n + np.cross(v, n), -(v @ n)[:, None], axis=1)
            width, scale[:, j] = np.sqrt(width**2 + scale[:, j]), -scale[:, j]
        index = np.array([skeleton.index(joint) for joint in joints])
        n = len(poses)
        K = np.zeros((n + 1, n + 1))
        K[:n, :n], K[n, :n], K[:n, n] = cls._kernel(turns, poses, scale, width), 1, 1
        x = np.linalg.solve(K, np.concatenate([wanted, np.zeros((1, wanted.shape[1]))]))
        parents = np.array(skeleton.parents)[index]
        return cls(name, joints, index, parents, poses, scale, x[n], x[:n], width)

    def mirrored(self, name, skeleton):
        joints = [skeleton.names[skeleton.mirror[i]] for i in self.index]
        index = np.array([skeleton.index(joint) for joint in joints])
        poses = self.poses * [1.0, -1.0, -1.0, 1.0]
        return Form(name, joints, index, np.array(skeleton.parents)[index], poses, self.scale, self.offset,
                    self.factors, self.width)  # fmt: skip


def quaternions(R):
    R = np.asarray(R, float)
    m = np.moveaxis(R.reshape(*R.shape[:-2], 9), -1, 0)
    xx, xy, xz, yx, yy, yz, zx, zy, zz = m
    four = np.stack([1 + xx - yy - zz, 1 - xx + yy - zz, 1 - xx - yy + zz, 1 + xx + yy + zz], -1)
    rows = np.stack([
        np.stack([four[..., 0], xy + yx, xz + zx, zy - yz], -1),
        np.stack([xy + yx, four[..., 1], yz + zy, xz - zx], -1),
        np.stack([xz + zx, yz + zy, four[..., 2], yx - xy], -1),
        np.stack([zy - yz, xz - zx, yx - xy, four[..., 3]], -1)], -2)  # fmt: skip
    best = np.take_along_axis(rows, four.argmax(-1)[..., None, None], -2)[..., 0, :]
    return best / np.linalg.norm(best, axis=-1, keepdims=True)


@dataclass
class Forms:
    forms: list

    @property
    def names(self):
        return [name for form in self.forms for name in form.names]

    def of_rotations(self, rotations):
        return np.concatenate([form(np.asarray(rotations)[..., form.index, :]) for form in self.forms], axis=-1)

    def of_matrices(self, matrices):
        R = np.asarray(matrices)[..., :3, :3]
        return np.concatenate(
            [
                form(quaternions(np.swapaxes(R[..., form.parents, :, :], -1, -2) @ R[..., form.index, :, :]))
                for form in self.forms
            ],
            axis=-1,
        )


def driven(shaped):
    sizes, joints, numbers, rows, columns, shifts, used = [], [], [], [], [], [], {}
    count = 0
    for drive, moves in shaped:
        which = []
        for form in drive.forms:
            key = id(form)
            if key not in used:
                n, r, g, k = len(form.index), len(form.poses), len(form.width), len(form.offset)
                if form.poses.shape != (r, n, 4) or form.scale.shape != (g, n) or form.factors.shape != (r, k):
                    raise ValueError(f"{form.id} does not match its joints, poses and shapes")
                sizes.append((n, r, g, k))
                joints.extend(zip(form.index, form.parents, strict=True))
                numbers.extend([a.ravel() for a in (form.poses, form.scale, form.width**2, form.offset, form.factors)])
                used[key] = range(count, count + k)
                count += k
            which.extend(used[key])
        for column, (points, shift) in zip(which, moves, strict=True):
            if len(points):
                rows.append(points)
                columns.append(np.full(len(points), column))
                shifts.append(shift)
    spans, at, delta = [], [], []
    if rows:
        vertex = np.concatenate(rows)
        order = np.argsort(vertex, kind="stable")
        start = np.flatnonzero(np.r_[True, np.diff(vertex[order]) != 0])
        spans = np.column_stack([vertex[order[start]], start, np.r_[start[1:], len(order)]])
        at, delta = np.concatenate(columns)[order], np.concatenate(shifts)[order]
    return native.struct(
        "morphs",
        "Forms",
        sizes=sizes,
        joints=joints,
        numbers=np.concatenate(numbers) if numbers else [],
        spans=spans,
        columns=at,
        delta=delta,
    )


def path(body=BODY):
    return FITTED / f"{body}.npz"


def digest(V, F):
    from . import kept

    return kept.key(np.asarray(V, np.float32), np.asarray(F, np.int64))[:16]


def skeleton_key(sk):
    from . import kept

    def rounded(values):
        return np.round(np.asarray(values, float), 6) + 0.0

    axes = [[(turn, rounded(v)) for turn, v in sk.axes[name].items()] for name in sk.names]
    follows = {j: (leader, rounded(point)) for j, (leader, point) in sk.follows.items()}
    return kept.key(
        sk.names, sk.parents, sk.mirror.tolist(), rounded(sk.positions), axes, sk.eases, follows, sk.twists,
        sk.keeps, sk.driven, sk.config.get("drivers", {}),
    )  # fmt: skip


def spec_of(turns, angles):
    out = {}
    for turn, angle in zip(turns, angles):
        joint, rotation = turn.split(".")
        out.setdefault(f"{joint}_r", {})[rotation] = angle
    return out


def off(Y, Z, area):
    return spread(np.linalg.norm(Y - Z, axis=1), area)


def spread(d, area):
    order = np.argsort(d)
    share = np.cumsum(area[order])
    return float(d[order][np.searchsorted(share, 0.95 * share[-1])]), float(d.max())


def between(Y, Z, faces, area):
    return tuple(map(max, zip(*by_structure(Y, Z, faces, area))))


def by_structure(Y, Z, faces, area):
    d = apart(Y, Z, faces)
    parts = [slice(int(F.min()), int(F.max()) + 1) for F in faces]
    return [spread(d[part], area[part]) for part in parts]


def apart(Y, Z, faces):
    d = np.zeros(len(Y))
    for F in faces:
        low, high = int(F.min()), int(F.max()) + 1
        for P, Q in ((Y[low:high], Z[low:high]), (Z[low:high], Y[low:high])):
            way = P - meshops.onto(P, Q, F - low, meshops.vertex_normals(P, F - low))
            far = np.minimum(np.linalg.norm(way, axis=1), np.linalg.norm(P - Q, axis=1))
            d[low:high] = np.maximum(d[low:high], far)
    return d


def proofs(body=BODY):
    out = {}
    if path(body).exists():
        with np.load(path(body)) as data:
            for region in data["regions"].tolist():
                get = lambda key: data[f"proof/{region}/{key}"]  # noqa: B023, E731
                if f"proof/{region}/surface" in data:
                    places = zip(get("angles").tolist(), get("held").tolist(), get("surface") * STEP + get("middle"))
                    out[region] = data[f"form/{region}/names"].tolist(), get("turns").tolist(), list(places)
    return out


def extended(points, edges):
    if edges is None:
        return points
    for part in meshops.generations(len(points), edges):
        points = np.concatenate([points, points[part].mean(1)])
    return points


@dataclass
class Fitted:
    rest: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    forms: Forms = field(default_factory=lambda: Forms([]))
    moves: dict = field(default_factory=dict)
    changed: list = field(default_factory=list)
    edges: dict = field(default_factory=dict)
    faces: dict = field(default_factory=dict)

    def limb(self, structure):
        own = {region for name, region in self.moves if name == structure}
        return next((2 * k + 1 for k, regions in enumerate(LIMBS.values()) if own & set(regions)), 0)

    def shapes(self, structure, side, V, F):
        out, at = np.zeros((len(V), len(self.forms.names), 6), np.float32), 0
        N = meshops.vertex_normals(V, F)
        for form in self.forms.forms:
            region, own = form.id.rsplit("_", 1)
            moves = self.moves.get((structure, region)) if own == side else None
            for k in range(len(form.offset)):
                if moves is not None:
                    out[:, at, :3] = moves[k] * ([-1.0, 1.0, 1.0] if side == "l" else 1.0)
                    out[:, at, 3:] = meshops.vertex_normals(V + out[:, at, :3], F) - N
                at += 1
        return out


def limbs():
    return ["", *(f"{limb}_{side}" for limb in LIMBS for side in "rl")]


def load(skeleton, meshes, log=print, body=BODY):
    if not path(body).exists():
        return Fitted()
    out = Fitted()
    with np.load(path(body)) as data:
        if int(data["version"]) != VERSION:
            out.changed = data["structures"].tolist()
            log(f"{path(body).name} was fitted by another version and is left out: run `pipeline tissue --only fit`")
            return out
        if str(data.get("skeleton", "")) != skeleton_key(skeleton):
            out.changed = data["structures"].tolist()
            log(f"{path(body).name} has a different skeleton and is left out: run `pipeline tissue`")
            return out
        for name in data["structures"].tolist():
            _, V, F = meshes[name][0] if len(meshes.get(name, ())) == 1 else (None, np.empty((0, 3)), np.empty((0, 3)))
            if digest(V, F) != str(data[f"{name}/of"]):
                out.changed.append(name)
                continue
            out.rest[name] = data[f"{name}/V"]
            if f"{name}/edges" in data:
                edges = data[f"{name}/edges"].astype(np.int64)
                faces = data[f"{name}/faces"].astype(np.int64)
                if (
                    edges.ndim != 2
                    or edges.shape[1] != 2
                    or (edges < 0).any()
                    or (edges >= (len(V) + np.arange(len(edges)))[:, None]).any()
                    or len(V) + len(edges) != len(out.rest[name])
                    or faces.ndim != 2
                    or faces.shape[1] != 3
                    or (faces < 0).any()
                    or (faces >= len(out.rest[name])).any()
                    or f"{name}/joints" not in data
                ):
                    raise ValueError(f"{name}: invalid subdivision")
                out.edges[name], out.faces[name] = edges, faces
            if f"{name}/joints" in data:
                out.weights[name] = data[f"{name}/joints"].astype(np.uint16), data[f"{name}/weights"]
        both = []
        for region in data["regions"].tolist():
            get = lambda key: data[f"form/{region}/{key}"]  # noqa: B023, E731
            joints = get("joints").tolist()
            index = np.array([skeleton.index(joint) for joint in joints])
            right = Form(f"{region}_r", joints, index, np.array(skeleton.parents)[index], get("poses"), get("scale"),
                         get("offset"), get("factors"), get("width"))  # fmt: skip
            both += [right, right.mirrored(f"{region}_l", skeleton)]
            shapes, at = get("shapes"), 0
            for name in get("names").tolist():
                if name in out.rest:
                    size = len(out.rest[name])
                    out.moves[name, region] = shapes[:, at : at + size]
                else:
                    size = len(data[f"{name}/V"])
                at += size
        out.forms = Forms(both)
    if out.changed:
        log(f"changed since their tissue was worked out, and left as they are: {', '.join(out.changed)}")
    return out


def moved(layer, matrices, points=slice(None)):
    V = layer.V[points].astype(np.float64)
    if layer.shapes is None:
        return V
    share = layer.drive.of_matrices(matrices)
    some = np.flatnonzero(np.abs(share) > 1e-9)
    return V + np.einsum("k,nki->ni", share[some], layer.shapes[points][:, some, :3], optimize=True)
