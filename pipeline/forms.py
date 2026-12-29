"""The shapes beside the skin weights (ADR 62): moves of a surface's points in the rest pose, before the skinning, for
what weights alone cannot do in a deep bend, and how much of each a pose takes.

The shapes of a region belong to one side of the body and are driven by the turns of its few joints alone:

    c(q) = offset + sum over the poses r of factors_r d_r(q),
    d_r(q) = sum over the measures m of sqrt(width_m^2 + sum over the joints j of scale_mj (1 - <q_j, q_rj>^2))

with q the joints' local rotations as unit quaternions and q_r those of the poses the shapes were made from. How far
two poses are apart, d, is measured by each joint alone and, where there are several, by all together. It is smooth, the
same for q and -q, 0 at rest and exact in those poses. 1 - <q, q_r>^2 is the squared sine of half the angle between two
turns, so it is bounded, and nothing runs off beyond the poses. An app needs no angles, only the rotations it sets
itself.

A joint may have scales below 0. That is for one which turns about a single axis in all of the poses and about others
besides, as the knee about the shin's length and the foot to its side. Its q_r are then those of the poses with half a
turn more about that axis, and width_m^2 is larger by |scale_mj|: the two add up to |scale_mj| <q, q_r>^2, which for a
turn about the axis is what it would have been, and a turn of which no pose says anything takes next to nothing from the
shapes. With the knee at 90 degrees and turned by 20 it had moved points by 2.8 mm (95 %), and by 0.5 now.
"""

from dataclasses import dataclass, field

import numpy as np

from . import meshops
from .paths import BODY, RIG

FITTED = RIG / "tissue"  # what pipeline/tissue/fit.py worked out, a file for each body
VERSION = 3  # of what it writes, raised when that is told in another way
# metres that a model may be off the tissue it was fitted to, 95 % of the surface and all of it (specification 4.1), and
# the steps that the tissue's own positions are kept in
MEANT, LARGEST, STEP = 0.001, 0.003, 5e-5
VOLUME = 0.02  # of a muscle's volume at rest that a pose may add or take (specification 4.1)
LIMBS = {"arm": ("arm", "shoulder"), "leg": ("leg", "hip")}  # the parts the figure's files hold apart: {limb: regions}
# width of a pose's influence, where the furthest of the poses is 1 away: with three times as much what lies between the
# poses of a knee was told half as badly again
WIDTH = 0.05
# what each further joint of a region by itself, and all of them together, count beside the first by itself: most
# muscles of an arm hardly heed the forearm's own turn, and those of a thigh none of the foot. With both joints as one
# distance they were told of the knee at 120 degrees what they do at 130 with the foot down: each pose left out in turn
# and told by the others, 95 % of the surface lay 1.5 mm off up to 95 degrees and 4.5 beyond, with this 0.9 and 2.7
BESIDE = 0.1


@dataclass
class Form:
    id: str  # the region and its side, arm_r; its shapes are arm_r_1, arm_r_2, ...
    joints: list  # names of the joints that drive it
    index: np.ndarray  # (j,) their numbers in the skeleton
    parents: np.ndarray  # (j,) and those of their parents
    poses: np.ndarray  # (r, j, 4) their local rotations (x, y, z, w) in the poses it was made from, the rest pose first
    scale: np.ndarray  # (m, j) of each measure; below 0 for a joint that turns about one axis in all of them
    offset: np.ndarray  # (k,)
    factors: np.ndarray  # (r, k)
    width: np.ndarray  # (m,)

    @property
    def names(self):
        return [f"{self.id}_{k + 1}" for k in range(len(self.offset))]

    def __call__(self, turns):
        """How much of each shape (..., k) the joints' local rotations (..., j, 4) take."""
        return self._kernel(turns, self.poses, self.scale, self.width) @ self.factors + self.offset

    @staticmethod
    def _kernel(turns, poses, scale, width):
        near = np.einsum("...ji,rji->...rj", np.asarray(turns, float), poses)
        return np.sqrt(np.maximum((1 - near**2) @ scale.T + width**2, 0)).sum(-1)

    @classmethod
    def of(cls, name, skeleton, joints, poses, wanted, width=WIDTH, axes=None):
        """The form that takes `wanted` (r, k) in the poses (r, j, 4), the first of which is the rest pose, with 0. The
        first joint by itself counts most of how far two poses are apart, the others and all together by BESIDE each.
        `axes`: {joint: (3,)} of those that turn about one axis in all of them and about others besides."""
        turns = np.asarray(poses, float)
        poses, joints, far = turns.copy(), list(joints), 1 - np.einsum("rji,sji->rsj", turns, turns) ** 2
        measures = np.eye(len(joints)) if len(joints) == 1 else np.vstack([np.eye(len(joints)), np.ones(len(joints))])
        counts = np.full(len(measures), BESIDE)
        counts[0] = 1 - counts[1:].sum()
        scale = counts[:, None] ** 2 * measures / np.maximum(far.max((0, 1)), 1e-6)  # drawn into the roots
        width = counts * width
        for joint, axis in (axes or {}).items():
            j, n = joints.index(joint), np.asarray(axis, float) / np.linalg.norm(axis)
            v, w = turns[:, j, :3], turns[:, j, 3:]
            poses[:, j] = np.append(w * n + np.cross(v, n), -(v @ n)[:, None], axis=1)  # half a turn more
            width, scale[:, j] = np.sqrt(width**2 + scale[:, j]), -scale[:, j]
        index = np.array([skeleton.index(joint) for joint in joints])
        n = len(poses)
        K = np.zeros((n + 1, n + 1))
        K[:n, :n], K[n, :n], K[:n, n] = cls._kernel(turns, poses, scale, width), 1, 1
        x = np.linalg.solve(K, np.concatenate([wanted, np.zeros((1, wanted.shape[1]))]))
        parents = np.array(skeleton.parents)[index]
        return cls(name, joints, index, parents, poses, scale, x[n], x[:n], width)

    def mirrored(self, name, skeleton):
        """The same for the other side of the body."""
        joints = [skeleton.names[skeleton.mirror[i]] for i in self.index]
        index = np.array([skeleton.index(joint) for joint in joints])
        poses = self.poses * [1.0, -1.0, -1.0, 1.0]
        return Form(name, joints, index, np.array(skeleton.parents)[index], poses, self.scale, self.offset,
                    self.factors, self.width)  # fmt: skip


def quaternions(R):
    """Unit quaternions (..., 4), x, y, z, w, of rotation matrices (..., 3, 3)."""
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
    """All shapes of a model in the order in which its layers hold them (`model.Layer.shapes`)."""

    forms: list

    @property
    def names(self):
        return [name for form in self.forms for name in form.names]

    def of_rotations(self, rotations):
        """How much of each shape (..., k) local rotations of all joints (..., J, 4) take."""
        return np.concatenate([form(np.asarray(rotations)[..., form.index, :]) for form in self.forms], axis=-1)

    def of_matrices(self, matrices):
        """The same for skin matrices (..., J, 4, 4): the bind pose turns no joint, so they hold the world rotations."""
        R = np.asarray(matrices)[..., :3, :3]
        return np.concatenate(
            [
                form(quaternions(np.swapaxes(R[..., form.parents, :, :], -1, -2) @ R[..., form.index, :, :]))
                for form in self.forms
            ],
            axis=-1,
        )


def path(body=BODY):
    return FITTED / f"{body}.npz"


def digest(V, F):
    """What tells a mesh that shapes were worked out for from one that has changed since."""
    from . import kept

    return kept.key(np.asarray(V, np.float32), np.asarray(F, np.int64))[:16]


def spec_of(turns, angles):
    """A pose as in rig/motion/, on the right side: `turns` (joint.rotation) of a region by these angles."""
    out = {}
    for turn, angle in zip(turns, angles):
        joint, rotation = turn.split(".")
        out.setdefault(f"{joint}_r", {})[rotation] = angle
    return out


def off(Y, Z, area):
    """(95th percentile over the surface, most) of the distance between two places of it, metres."""
    return spread(np.linalg.norm(Y - Z, axis=1), area)


def spread(d, area):
    """(95th percentile over the surface, most) of a distance (n,) of its points."""
    order = np.argsort(d)
    share = np.cumsum(area[order])
    return float(d[order][np.searchsorted(share, 0.95 * share[-1])]), float(d.max())


def between(Y, Z, faces, area):
    """The same of the distance between two surfaces (`apart`). That is what one sees, and what the limits of an export
    are asked of."""
    return spread(apart(Y, Z, faces), area)


def apart(Y, Z, faces):
    """(n,) how far two places of a surface are from each other at each point, of each structure by itself (`faces`:
    those of each, numbered through) and both ways, the worse counts: one that has only slid along itself is where it
    was."""
    d = np.zeros(len(Y))
    for F in faces:
        low, high = int(F.min()), int(F.max()) + 1
        for P, Q in ((Y[low:high], Z[low:high]), (Z[low:high], Y[low:high])):
            way = P - meshops.onto(P, Q, F - low, meshops.vertex_normals(P, F - low))
            # its own point is a place of the other too: in a fold it may face so that the nearest is passed over
            far = np.minimum(np.linalg.norm(way, axis=1), np.linalg.norm(P - Q, axis=1))
            d[low:high] = np.maximum(d[low:high], far)
    return d


def proofs(body=BODY):
    """{region: (its structures, its turns, [(angles, whether it was kept back, positions (n, 3))])}: the tissue at rest
    in the poses that the model is judged by."""
    out = {}
    if path(body).exists():
        with np.load(path(body)) as data:
            for region in data["regions"].tolist():
                get = lambda key: data[f"proof/{region}/{key}"]  # noqa: B023, E731
                if f"proof/{region}/surface" in data:
                    places = zip(get("angles").tolist(), get("held").tolist(), get("surface") * STEP + get("middle"))
                    out[region] = data[f"form/{region}/names"].tolist(), get("turns").tolist(), list(places)
    return out


@dataclass
class Fitted:
    """What the tissue worked out before gives a model: the right sides' surfaces at rest, weights and shapes."""

    rest: dict = field(default_factory=dict)  # {structure: V (n, 3)}, those that lie beside a region too
    weights: dict = field(default_factory=dict)  # {structure of a region: (joints (n, 4), weights (n, 4))}
    forms: Forms = field(default_factory=lambda: Forms([]))  # each region's right side and after it its left
    moves: dict = field(default_factory=dict)  # {(structure, region): (k, n, 3)}
    changed: list = field(default_factory=list)  # structures whose mesh is no longer the one they were worked out for

    def limb(self, structure):
        """The number of the limb a structure is held apart with, 1 and on by LIMBS and side, 0 for none."""
        own = {region for name, region in self.moves if name == structure}
        return next((2 * k + 1 for k, regions in enumerate(LIMBS.values()) if own & set(regions)), 0)

    def shapes(self, structure, side, V, F):
        """Each shape's move and turn of the normals (n, K, 6) of a structure's points on one side of the body."""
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
    """The names of the limbs by their number (`Fitted.limb`), side by side."""
    return ["", *(f"{limb}_{side}" for limb in LIMBS for side in "rl")]


def load(skeleton, meshes, log=print, body=BODY):
    """What is kept for a body (`Fitted`), for `meshes` {structure: [(key, V, F)]}; nothing where there is none."""
    if not path(body).exists():
        return Fitted()
    out = Fitted()
    with np.load(path(body)) as data:
        if int(data["version"]) != VERSION:
            out.changed = data["structures"].tolist()
            log(f"{path(body).name} was fitted by another version and is left out: run `pipeline tissue --only fit`")
            return out
        for name in data["structures"].tolist():
            _, V, F = meshes[name][0] if len(meshes.get(name, ())) == 1 else (None, np.empty((0, 3)), np.empty((0, 3)))
            if digest(V, F) != str(data[f"{name}/of"]):
                out.changed.append(name)
                continue
            out.rest[name] = data[f"{name}/V"]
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
            at = 0
            for name in get("names").tolist():
                size = int(data[f"{name}/V"].shape[0])
                if name in out.rest:
                    out.moves[name, region] = get("shapes")[:, at : at + size]
                at += size
        out.forms = Forms(both)
    if out.changed:
        log(f"changed since their tissue was worked out, and left as they are: {', '.join(out.changed)}")
    return out


def moved(layer, matrices, points=slice(None)):
    """The rest positions (n, 3) of a layer's points with what a pose takes of its shapes."""
    V = layer.V[points].astype(np.float64)
    if layer.shapes is None:
        return V
    share = layer.drive.of_matrices(matrices)
    some = np.flatnonzero(np.abs(share) > 1e-9)
    return V + np.einsum("k,nki->ni", share[some], layer.shapes[points][:, some, :3], optimize=True)
