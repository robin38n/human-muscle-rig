"""Muscles strung between the places they attach to (pipeline/strung.py), and the collarbone and blade they hang on."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import drape, pose, rig, strung
from pipeline.paths import BODIES, build_of

ANCHOR = np.array([0.0, 0.0, 0.0])  # where the muscle of the tests begins, on the blade
SHOULDER = np.array([-0.10, 0.02, 0.0])
END = np.array([-0.16, -0.06, 0.0])  # and where it ends, on the arm


def skeleton():
    """A trunk, a blade on it and an arm on the blade, with a rider at either end of a muscle between the two."""
    names = ["spine_05", "scapula_r", "upper_arm_r", "begin_r", "end_r"]
    positions = np.array([[0.1, 0.0, 0.0], [0.05, 0.0, 0.0], SHOULDER, ANCHOR, END])
    axes = {"spine_05": {}, "scapula_r": {}, "upper_arm_r": {"lift": np.array([0.0, 0.0, 1.0])}, "begin_r": {},
            "end_r": {}}  # fmt: skip
    return rig.Skeleton(names, [-1, 0, 1, 1, 2], positions, axes, {}, np.arange(5), {}, keeps={3: 0, 4: 0})


def box(centre, size):
    corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(size) / 2
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
             (0, 6, 4), (1, 5, 7), (1, 7, 3)]  # fmt: skip
    return np.asarray(centre) + corners, np.array(faces)


def tube(start, end, radius, rings=24, sides=10):
    """A closed tube between two points."""
    along = (end - start) / np.linalg.norm(end - start)
    across = np.cross(along, [0.0, 0.0, 1.0])
    turn = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = radius * (np.cos(turn)[:, None] * across + np.sin(turn)[:, None] * np.cross(along, across))
    V = np.concatenate([start + s * (end - start) + ring for s in np.linspace(0, 1, rings)] + [[start], [end]])
    F = []
    for r in range(rings - 1):
        for k in range(sides):
            a, b = r * sides + k, r * sides + (k + 1) % sides
            F += [(a, b, a + sides), (b, b + sides, a + sides)]
    F += [(len(V) - 2, (k + 1) % sides, k) for k in range(sides)]
    last = (rings - 1) * sides
    F += [(len(V) - 1, last + k, last + (k + 1) % sides) for k in range(sides)]
    return V, np.array(F)


def moved(sk, V, W, **angles):
    q = pose.Motion(sk, []).solve({joint: turns for joint, turns in angles.items()})
    M = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    return pose.skin(V, np.tile(np.arange(W.shape[1]), (len(V), 1)), W, M), M


SPEC = {"from": ["begin"], "to": ["end"], "origin": ["scapula"], "insertion": ["humerus"], "within": 0.03,
        "ends": [0.1, 0.1]}  # fmt: skip


def strung_tube():
    sk = skeleton()
    V, F = tube(ANCHOR, END, 0.008)
    bones = {"scapula": [("scapula", *box(ANCHOR, (0.004, 0.03, 0.03)))],
             "humerus": [("humerus", *box(END, (0.03, 0.004, 0.03)))]}  # fmt: skip
    J = np.eye(len(sk.names))
    held = {("scapula", "scapula"): J[1], ("humerus", "humerus"): J[2]}
    given = np.tile((J[1] + J[2]) / 2, (len(V), 1))
    return sk, V, F, strung.weights(sk, SPEC, [(V, F)], given, bones, held)


def test_a_strung_muscle_runs_straight_between_its_ends_whatever_the_joint_does():
    sk, V, _, W = strung_tube()
    assert np.allclose(W.sum(axis=1), 1) and (W >= 0).all()
    middle = np.arange(24 * 10).reshape(24, 10)
    for angle in (0, 60, 120, -70):
        P, M = moved(sk, V, W, upper_arm_r={"lift": angle})
        line = P[middle].mean(axis=1)[4:-4]
        off = line - line.mean(axis=0)
        off -= np.outer(off @ np.linalg.svd(off)[2][0], np.linalg.svd(off)[2][0])
        assert np.linalg.norm(off, axis=1).max() < 0.001, angle
        # and points at its two ends, from the ring four before each
        for end, ring in ((ANCHOR, line[0]), ((M[2] @ np.append(END, 1))[:3], line[-1])):
            assert np.linalg.norm(end - ring) < 0.035
        # as thick as it was: the riders at its ends keep the same turn
        width = np.linalg.norm(P[middle] - P[middle].mean(axis=1)[:, None], axis=2)[4:-4]
        assert np.allclose(width, 0.008, atol=2e-4)


def test_the_bones_hold_the_ends_of_a_strung_muscle():
    sk, V, _, W = strung_tube()
    P, M = moved(sk, V, W, upper_arm_r={"lift": 100})
    first, last = np.arange(10), np.arange(23 * 10, 24 * 10)
    assert np.abs(P[first] - V[first]).max() < 0.003  # the blade stands still
    assert np.abs(P[last] - (V[last] @ M[2][:3, :3].T + M[2][:3, 3])).max() < 0.003


def test_a_muscle_that_lies_on_no_bone_of_its_ends_is_refused():
    sk = skeleton()
    V, F = tube(ANCHOR, END, 0.008)
    far = {"scapula": [("scapula", *box([1, 1, 1], (0.01,) * 3))], "humerus": [("humerus", *box(END, (0.01,) * 3))]}
    with pytest.raises(ValueError, match="lies on no bone of its origin"):
        strung.weights(sk, SPEC, [(V, F)], np.ones((len(V), 5)) / 5, far, {})


APART = 0.008  # metres between the points in which a muscle and what it lies on are compared
NEAR, BESIDE = 0.014, 0.006  # metres, off a surface and along it, up to which a point counts as above or below it


def surface(meshes):
    """Points spread over the faces of meshes [(V, F)] and the faces' outward normals there."""
    points, normals = [], []
    for V, F in meshes:
        corners = np.asarray(V, float)[F]
        a, b, c = corners.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
        steps = np.maximum(np.ceil(longest / APART).astype(int), 1)
        for n in np.unique(steps):  # the middles of the upright small triangles of a face cut n times
            at, which = np.array([(i + 1 / 3, j + 1 / 3) for i in range(n) for j in range(n - i)]) / n, steps == n
            shares = np.c_[at, 1 - at.sum(axis=1)]
            points.append(np.einsum("sk,kfd->fsd", shares, np.stack([a, b, c])[:, which]).reshape(-1, 3))
            normals.append(np.repeat(normal[which], len(shares), axis=0))
    return np.concatenate(points), np.concatenate(normals)


def above(points, tree, at, normals):
    """Which of `points` have a surface near them, straight before or behind them, and how far above it they are; less
    than none is below. The surface is given by points `at`, their `tree` and the normals there."""
    distance, nearest = tree.query(points, distance_upper_bound=NEAR)
    k = np.flatnonzero(np.isfinite(distance))
    off, normal = points[k] - at[nearest[k]], normals[nearest[k]]
    up = np.einsum("ij,ij->i", off, normal)
    straight = np.linalg.norm(off - up[:, None] * normal, axis=1) < BESIDE
    return k[straight], up[straight]


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    import pickle

    stored = build_of(request.param) / "model.pkl"
    if not stored.exists():
        pytest.skip("build the model first")
    return pickle.loads(stored.read_bytes())


def test_riders_keep_the_turn_of_their_joint(built):
    sk = built.skeleton
    q = pose.Motion(sk, []).solve({"upper_arm_r": {"flexion": 120, "rotation": 30}, "scapula_r": {"elevation": 12},
                                   "spine": {"side_bend": 4}})  # fmt: skip
    world = pose.world_matrices(sk, q)
    assert len(sk.keeps) > 30
    for rider, kept in sk.keeps.items():
        assert np.allclose(world[rider, :3, :3], world[kept, :3, :3], atol=1e-9), sk.names[rider]


# Collarbone and blade against the trunk with the arm raised to about 145, by bone pins, in degrees: the blade turned up
# 49, tipped back 10 and turned in 33 to 43 (Braman and others 2009), the collarbone drawn back 35 to 44 and up 12 to 23
# (Ludewig and others 2009, Ebaugh and others 2005); and 8 round that, as far as people differ
RAISED = {"up": (41, 57), "back": (2, 18), "in": (25, 51), "collar_back": (27, 52), "collar_up": (4, 31)}


def girdle(built, **arm):
    """The angles of collarbone and blade against the trunk with the right arm raised so."""
    sk = built.skeleton
    M = drape.matrices(sk, {"upper_arm_r": arm})
    trunk = np.linalg.inv(M[sk.index("spine_05")])
    bones, cell = built.layers["bones"], {i.id: i.cell for i in built.instances}
    blade, collar = (bones.V[bones.cell == cell[sid]].astype(float) for sid in ("scapula_r", "clavicle_r"))
    angle, acromion = blade[blade[:, 1].argmin()], blade[(blade @ [-1.0, 0.35, -0.8]).argmax()]
    medial = blade[blade[:, 0] > np.quantile(blade[:, 0], 0.97)]
    root = medial[np.abs(medial[:, 1] - (acromion[1] - 0.035)).argmin()]

    def at(joint, point):
        return (trunk @ M[sk.index(joint)] @ np.append(point, 1))[:3]

    a, r, i = (at("scapula_r", p) for p in (acromion, root, angle))
    out = (a - r) / np.linalg.norm(a - r)
    level = np.array([0.0, 1.0, 0.0]) - out * out[1]
    level /= np.linalg.norm(level)
    front = np.cross(level, out) * np.sign(np.cross(level, out)[2])
    plane = np.cross(a - i, r - i)
    plane *= np.sign(plane[2]) / np.linalg.norm(plane)
    up = np.cross(out, plane) * np.sign(np.cross(out, plane)[1])
    end = at("scapula_r", collar[collar[:, 0].argmin()]) - sk.positions[sk.index("clavicle_r")]
    return {
        "up": np.degrees(np.arcsin(out[1])),
        "in": np.degrees(np.arctan2(out[2], -out[0])),
        "back": np.degrees(np.arctan2(-(up @ front), up @ level)),
        "collar_back": np.degrees(np.arctan2(-end[2], -end[0])),
        "collar_up": np.degrees(np.arcsin(end[1] / np.linalg.norm(end))),
    }


def test_collarbone_and_blade_turn_with_the_arm_as_bone_pins_found_them(built):
    rest, raised = girdle(built), girdle(built, flexion=145)
    for what, (low, high) in RAISED.items():
        assert low <= raised[what] <= high, f"{what} {raised[what]:.1f}"
    assert raised["up"] - rest["up"] > 28  # about a quarter of the way the arm rises, as in a body


def test_the_shoulder_moves_with_the_raised_arm_as_far_as_in_a_body(built):
    """Arms overhead bring the shoulder up and a little in, and the collarbone stays on the blade."""
    sk = built.skeleton
    M = drape.matrices(sk, {"upper_arm_r": {"flexion": 170}})
    shoulder = sk.positions[sk.index("upper_arm_r")]
    move = (M[sk.index("scapula_r")] @ np.append(shoulder, 1))[:3] - shoulder
    assert 0.015 < move[0] < 0.045 and 0.035 < move[1] < 0.075 and abs(move[2]) < 0.02, move.round(3)
    ends = [
        (M[sk.index(j)] @ np.append(sk.positions[sk.index("acromion_r")], 1))[:3] for j in ("scapula_r", "clavicle_r")
    ]
    assert np.linalg.norm(ends[0] - ends[1]) < 0.002


def test_the_shoulder_drawn_up_lifts_the_joint_and_leaves_the_arm_where_it_points(built):
    """In a hang the weight draws the shoulder up beside the head, further than the arm's rhythm takes it: the
    collarbone turns up at the breastbone, up to 35 to 38 (derived from passive shrugs: Peeters and others 2023), and
    the blade turns back on it, so that it stays flat on the ribs and the arm keeps its direction."""
    sk = built.skeleton
    arm, joint, stature = (
        sk.index("upper_arm_r"),
        sk.positions[sk.index("upper_arm_r")],
        np.ptp(built.layers["bones"].V[:, 1]),
    )
    at = {}
    for up in (0, 21):
        M = drape.matrices(sk, {"upper_arm": {"flexion": 160}, "shoulder": {"elevation": up}})
        at[up] = M, (M[arm] @ np.append(joint, 1))[:3] - joint
        ends = [
            (M[sk.index(j)] @ np.append(sk.positions[sk.index("acromion_r")], 1))[:3]
            for j in ("scapula_r", "clavicle_r")
        ]
        assert np.linalg.norm(ends[0] - ends[1]) < 0.002  # the collarbone stays on the blade
    assert 0.018 < at[0][1][1] / stature < 0.032
    assert 0.042 < at[21][1][1] / stature < 0.062, at[21][1]  # the centre 8 to 10 cm up in all
    assert np.allclose(at[21][0][arm][:3, :3], at[0][0][arm][:3, :3], atol=1e-9)
    # with the arm hanging it is a shrug: up, and a little forward and in
    M = drape.matrices(sk, {"shoulder": {"elevation": 20}})
    move = (M[arm] @ np.append(joint, 1))[:3] - joint
    assert 0.015 < move[1] / stature < 0.035 and abs(move[2]) < 0.045


def test_no_strung_muscle_shows_the_ribs_through_it(built):
    """With the arm raised, out to the side, across and behind, the outside of the broad muscles of the back stays above
    the ribs but for a few points."""
    layers = {i.id: (built.layers[i.structure.layer], i.cell) for i in built.instances}

    def mesh(sid, M):
        layer, cell = layers[sid]
        P = pose.skin(layer.V, layer.joints, layer.weights, M)
        return P, layer.F[layer.cell[layer.F[:, 0]] == cell].astype(np.int64)

    sk = built.skeleton
    for arm in ({"flexion": 170}, {"abduction": 90}, {"abduction": 90, "horizontal": 100}, {"flexion": -50}):
        M = drape.matrices(sk, {"upper_arm_r": arm})
        ribs = surface([mesh(sid, M) for sid in ("ribs_r", "intercostals_r")])
        tree = cKDTree(ribs[0])
        for sid in ("latissimus_dorsi_r", "trapezius_lower_r"):
            V, F = mesh(sid, M)
            points, normals = surface([(V, F)])
            near, up = above(points, tree, *ribs)
            facing = np.einsum("ij,ij->i", normals[near], ribs[1][tree.query(points[near])[1]])
            assert ((up < -0.002) & (facing > 0.3)).sum() < 0.02 * len(points), (sid, arm)  # 0.6 % at rest


def test_the_upper_chest_keeps_its_outer_side_out_with_the_arms_raised(built):
    """What of the pectoral's clavicular head faces out at rest (light in the baked shade) turns with the collarbone.
    Turned with the blade it rolled over, and its dark deep side showed under the collarbone."""
    layer, sk = built.layers["muscles"], built.skeleton
    cell = next(i.cell for i in built.instances if i.id == "pectoralis_major_clavicular_r")
    F = layer.F[layer.cell[layer.F[:, 0]] == cell].astype(np.int64)
    F = F[layer.occlusion[F].min(axis=1) > 0.5]

    def facing(V):
        out = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]).sum(axis=0)
        return out / np.linalg.norm(out)

    rest = facing(layer.V.astype(float))
    for arm in ({"flexion": 135}, {"flexion": 180}, {"abduction": 165, "rotation": 60}):
        raised = facing(pose.skin(layer.V, layer.joints, layer.weights, drape.matrices(sk, {"upper_arm_r": arm})))
        assert raised @ rest > 0.25, (arm, round(float(raised @ rest), 2))  # rolled over it came to -0.24 to 0.12
