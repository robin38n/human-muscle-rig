import dataclasses
import pickle
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import Delaunay, cKDTree

from pipeline import (
    bodies,
    breast,
    catalog,
    closed,
    cover,
    cover_fat,
    cover_skin,
    detail,
    drape,
    kept,
    meshops,
    model,
    morphs,
    motionfile,
    outline,
    pose,
    rays,
    subcutis,
    unfold,
)
from pipeline.checks import cover as cover_check
from pipeline.paths import BODIES, ROOT, build_of

from .shapes import box, sphere


def _layer(V, F, cell=504):
    """A layer of one mesh, rigid on joint 0."""
    n = len(V)
    weights = np.zeros((n, 4), np.float32)
    weights[:, 0] = 1
    return model.Layer("test", V.astype(np.float32), np.zeros((n, 3), np.float32), np.zeros((n, 2), np.float32),
                       np.zeros((n, 4), np.uint16), weights, F.astype(np.uint32), np.full(n, cell, np.uint16),
                       np.ones(n, np.float32))  # fmt: skip


def test_a_cover_hides_what_lies_within_it():
    shown, hit = cover.through(_layer(*sphere(0.2)), [_layer(*box((-0.1,) * 3, (0.1,) * 3))], np.eye(4)[None])
    assert hit > 1000 and shown == 0


def test_what_comes_out_of_a_cover_shows():
    shown, hit = cover.through(_layer(*sphere(0.2)), [_layer(*box((-0.1,) * 3, (0.1, 0.3, 0.1)))], np.eye(4)[None])
    assert 0 < shown < hit


def test_a_point_of_the_midline_stays_on_it():
    V, F = meshops.symmetrize_x(*sphere(0.2))
    middle = V[:, 0] == 0
    V[middle, 0] = np.resize([3e-19, -3e-19], middle.sum())  # as a move along smoothed normals leaves them
    _, N = cover_skin._symmetric(V, F)
    assert middle.sum() > 10 and not V[middle, 0].any() and not N[middle, 0].any()


def test_the_light_is_evened_out_over_wide_faces_and_kept_where_they_are_fine():
    V, F = sphere(0.2)
    true = V / np.linalg.norm(V, axis=1, keepdims=True)
    rough = cover_skin._unit(true + np.random.default_rng(0).normal(0, 0.1, V.shape))
    fine = V[:, 1] > 0
    even = cover_fat._calmed(V, F, rough, fine, 0.03)
    assert np.allclose(even[fine], rough[fine])
    off = [np.linalg.norm(N - true, axis=1)[V[:, 1] < -0.05].mean() for N in (even, rough)]
    assert off[0] < 0.6 * off[1]


def test_the_faces_themselves_come_to_lie_as_the_evened_light_says():
    # RealityKit works the normals of a skinned mesh out from its faces, whatever the file gives
    V, F = meshops.symmetrize_x(*sphere(0.2))
    out = V / np.linalg.norm(V, axis=1, keepdims=True)
    mirror, _ = cover_skin._symmetric(V, F)
    bumps = np.random.default_rng(0).normal(0, 0.0004, len(V))
    V = V + (bumps + bumps[mirror])[:, None] * out
    fine = V[:, 1] > 0
    mirror, N = cover_skin._symmetric(V, F)
    calm = cover_fat._calm(V, F, N, mirror, fine, 0.03)
    assert np.allclose(calm[fine], V[fine]) and np.linalg.norm(calm - V, axis=1).max() <= cover_fat.BUMP + 1e-9
    off = [np.linalg.norm(meshops.vertex_normals(P, F) - out, axis=1)[V[:, 1] < -0.05].mean() for P in (calm, V)]
    assert off[0] < 0.7 * off[1]


def test_a_kept_result_sees_what_the_fat_hides():
    hides = [cover.Cover(None, covered={"humerus_r": depots}) for depots in (["fat_a"], ["fat_a", "fat_b"])]
    assert kept.key(hides[0]) != kept.key(hides[1])


def test_the_check_of_the_cover_records_each_example_and_fails_past_the_see_through_s_limit(monkeypatch):
    clip = {"name": "nod", "rotations": [np.zeros(4), np.ones(4)]}
    motion = SimpleNamespace(poses={"rest": {}}, local=lambda name: (np.zeros(4), 0.0))
    release = SimpleNamespace(clips=[clip], full=None, cover=None, patches={"full": []})
    shares = {"pose rest": (0.0, 0.001), "nod frame 0": (0.0001, 0.002), "nod frame 1": (0.0015, 0.011)}
    monkeypatch.setattr(cover_check, "shares", lambda *_: shares)
    values = {}
    ok, detail = cover_check.check_cover(release, motion, values)
    assert ok and "skin at most 0.150% (nod frame 1; limit 0.16%)" in detail
    assert values == {
        "pose rest": {"full": {"cover_skin": 0.0, "cover_fat": 0.001}},
        "clip nod": {"full": {"cover_skin": 0.0015, "cover_fat": 0.011}},
    }
    shares["nod frame 0"] = (0.0017, 0.002)
    assert not cover_check.check_cover(release, motion)[0]


def test_the_cover_layers_and_their_cells():
    assert catalog.COVER == ("fat", "skin", "hair")
    structures = [s for s in catalog.load() if s.layer in catalog.COVER]
    for s in structures:
        assert catalog.in_layer(s.cell, s.layer) and s.side == "midline" and s.variants == ("full",)
    skin = {s.id: s for s in structures if s.layer == "skin"}
    assert skin["skin"].parts[0].element == "FJ2810"
    face = {"skin_head", "scalp", "lips", "eyebrows", "eye_front", "iris_front", "pupil_front"}
    assert set(skin) == {"skin", "nails"} | face
    assert [s.id for s in structures if s.layer == "hair"] == ["hair", "eyelashes"]
    fat = [s.id for s in structures if s.layer == "fat"]
    assert fat == [sid for sid, _ in subcutis.depots()] + ["mammary_gland"]  # every depot, in the file's order


def test_every_segment_lies_in_one_depot():
    assert sorted(k for _, segs in subcutis.depots() for k in segs) == list(range(len(subcutis.SEGMENTS)))


def _limb(body, name):
    """Points round a limb between its joints, one metre long and hanging, the front, outer, back and inner side in
    turn, and its skeleton."""
    start, end = (f"{joint}_r" for joint in subcutis.LIMBS[name])
    joints = [start, end, "hip", "shoulder"]
    positions = np.array([[-1, 1, 0], [-1, 0, 0], [0, 0, 0], [0, 1, 0]])
    sk = SimpleNamespace(body=body, index=joints.index, positions=positions)
    sides = np.array([[0, 0, 0.1], [-0.1, 0, 0], [0, 0, -0.1], [0.1, 0, 0]])
    return np.concatenate([sides + [-1, y, 0] for y in (0.95, 0.6, 0.3)]), sk


@pytest.mark.parametrize("body", BODIES)
def test_the_fat_of_a_limb_follows_its_measured_points_and_keeps_the_segment_s_mean(body):
    for name in subcutis.LIMBS:
        V, sk = _limb(body, name)
        area = np.arange(1.0, len(V) + 1)
        skin, fat = subcutis.targets(V, area, np.full(len(V), subcutis.SEGMENTS.index(name)), sk)
        assert np.allclose(skin * 1000, subcutis.load(body)["skin"][name])
        assert np.isclose(np.average(fat, weights=area) * 1000, subcutis.literature_fat(name, body))
        if name == "upper_arm":
            assert (fat[2::4] > fat[0::4]).all()  # over triceps more than over biceps
        elif name == "thigh":
            assert (fat[4] > fat[5]) and (fat[7] > fat[5])  # in the middle least on the outer side
        mirrored = subcutis.targets(V * [-1, 1, 1], area, np.full(len(V), subcutis.SEGMENTS.index(name)), sk)[1]
        assert np.allclose(fat, mirrored)


@pytest.mark.parametrize("body", BODIES)
def test_the_fat_of_the_trunk_runs_smoothly_round_it_and_up(body):
    y, round_ = np.meshgrid(np.linspace(0.46, 0.8, 60), np.linspace(-np.pi, np.pi, 73))
    V = np.column_stack([0.15 * np.sin(round_.ravel()), y.ravel(), 0.1 * np.cos(round_.ravel())])
    V = np.concatenate([V, [[0, 0, 0], [0, 1, 0]]])  # sole and crown give the stature
    mm = subcutis._on_trunk(V, np.arange(len(V)) < len(V) - 2, body)[:-2].reshape(y.shape)
    table = np.array(list(subcutis.load(body)["trunk"][body].values()))
    assert mm.min() > table.min() - 0.1 and mm.max() < table.max() + 0.1
    round_it, up = (np.abs(np.diff(mm, axis=axis)).max() / table.max() for axis in (0, 1))
    assert round_it < 0.11 and up < 0.2
    navel, front, back = 0.604, mm[36], mm[0]  # over the navel's height the front midline has more than the back's
    level = np.abs(y[0] - navel).argmin()
    assert front[level] > 1.5 * back[level]


def test_a_place_on_head_hand_or_foot_has_its_own_values():
    if not all((build_of(body) / "bones.npz").exists() for body in BODIES[:1]):
        pytest.skip("build the geometry first")
    spec = subcutis.load("male")["places"]
    for name, places in spec.items():
        at = np.array([place[0] for place in places]) / 1000
        skin, fat = subcutis._at_places(at, name, "male")
        asked = np.array([place[1:3] for place in places])
        assert np.allclose(skin, asked[:, 0], atol=0.2) and np.allclose(fat, asked[:, 1], atol=1.0)


def test_blending_does_not_jump_across_a_fold():
    V, F = box((0, 0, 0), (0.01, 0.01, 0.01))
    points = np.vstack([V, V + [0.0101, 0, 0]])  # two surfaces 0.1 mm apart
    faces = np.vstack([F, F + len(V)])
    value = np.repeat([0.0, 1.0], len(V))
    assert np.allclose(cover_skin._diffuse(points, faces, value, 0.03), value)
    value[0] = 1
    mixed = cover_skin._diffuse(points, faces, value, 0.03)
    assert np.all((0 < mixed[: len(V)]) & (mixed[: len(V)] < 1))
    assert np.allclose(mixed[len(V) :], 1)


def test_what_stands_before_a_straight_front_is_cut_and_the_front_stays():
    y, z = np.arange(20), np.arange(60)
    thigh = np.zeros((6, 20, 60), bool)
    thigh[:] = z <= 20 + y[:, None]  # its front comes forward a cell a row
    thigh[5, :4] = False  # the column at the midline begins above the lowest row
    padded = thigh.copy()
    padded[:, 6:14, :45] = True
    cut = padded.copy()
    taken = cover_skin._straight_front(cut, 2, 16, np.array([20.0, 0, 0, 0, 0, 0]))
    assert (cut[1:5] == thigh[1:5]).all() and taken == (padded & ~cut).sum() > 0
    assert (cut[0] == padded[0]).all()  # as far as is spared
    assert (cut[5] <= padded[5]).all() and not (cut[5] & ~thigh[4]).any()


def test_neighbouring_depots_share_the_same_triangles_on_a_curved_wall():
    outer = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    inner = outer - [0, 0, 0.1]
    inner[2, 0] += 0.05  # the four corners along the common edge (0, 2) are not coplanar
    N = np.tile([0, 0, 1], (4, 1))

    def wall(face):
        V, _, F, source = cover._shell(outer, inner, np.array([face]), N, N)
        common = F[np.isin(source[F], [0, 2]).all(axis=1)]
        assert len(common) == 2
        return {frozenset(map(tuple, tri)) for tri in V[common]}

    assert wall([0, 1, 2]) == wall([0, 2, 3])


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    path = build_of(request.param) / "cover.pkl"
    if not path.exists():
        pytest.skip(f"build the {request.param} cover first")
    return pickle.loads(path.read_bytes())


def test_closed_mirrored_layers(built):
    assert list(built.layers) == list(catalog.COVER)
    for name, layer in ((name, built.layers[name]) for name in ("fat", "skin")):  # the hair is neither
        V, F = layer.V.astype(np.float64), layer.F.astype(np.int64)
        # along a border of two colours, and where the eye meets the lids, the points are there twice
        same = np.unique(V, axis=0, return_inverse=True)[1].reshape(-1)
        if name == "skin":
            assert meshops.edge_stats(same[F]) == (0, 0)
        else:
            assert meshops.edge_stats(F) == (0, 0)
        assert meshops.volume(V, F) > 0, name
        assert np.allclose(np.linalg.norm(layer.N, axis=1), 1), name
        assert np.allclose(layer.weights.sum(axis=1), 1, atol=1e-5), name
        W = np.zeros((len(V), len(built.skeleton.names)))
        np.add.at(W, (np.arange(len(V))[:, None], layer.joints), layer.weights)
        for cell in np.unique(layer.cell):  # each structure its own mirror image (depots share their edges' places)
            here = layer.cell == cell
            mirror = cover.closed.mirror_map(V[here])
            assert np.allclose(W[here], W[here][mirror][:, built.skeleton.mirror], atol=1e-6), cell
    skin = built.layers["skin"]
    same = np.unique(skin.V, axis=0, return_inverse=True)[1].reshape(-1)
    F = same[skin.F.astype(np.int64)]
    assert len(np.unique(meshops.components(F, same.max() + 1))) == 1
    # A closed triangular surface has 3F/2 edges. An accidental bridge between fingers, toes or under an arm
    # leaves a tunnel even if every edge has two faces.
    assert same.max() + 1 - len(F) // 2 == 2


def _over_breasts(built, points):
    """Which points lie under her breasts (pipeline/breast.py), none on a body without them."""
    own = breast.spec(built.skeleton.body)
    if not own:
        return np.zeros(len(points), bool)
    skin = built.layers["skin"].V.astype(np.float64)
    foot = breast.footprint(skin, own, np.ones(len(skin), bool))
    nearest = cKDTree(skin).query(points)[1]
    return (foot["s"] < 1.15)[nearest] & foot["front"][nearest]


def test_the_fitted_depots_stay_near_their_regional_targets(built):
    fat, cell = built.layers["fat"], {s.id: s.cell for s in built.instances}
    for sid, segs in subcutis.depots():
        here = fat.cell == cell[sid]
        V = fat.V[here].astype(np.float64)
        n = len(V) // 2
        thick = np.linalg.norm(V[:n] - V[n:], axis=1) * 1000
        thick = thick[~_over_breasts(built, V[:n])]  # the breast is no measure of the chest's own fat
        assert thick.min() > 0.2, sid  # also at the cut edges of the compressed layer
        values = [subcutis.literature_fat(subcutis.SEGMENTS[s], built.skeleton.body) for s in segs]
        if None not in values:  # else it lies by places alone
            assert min(values) * 0.5 < np.median(thick) < max(values) * 1.5, (sid, np.median(thick), values)
        for field in (fat.joints, fat.weights):
            outer, inner = np.split(field[here], 2)
            assert np.array_equal(outer, inner), sid


@pytest.fixture(scope="module")
def beneath(built):
    path = build_of(built.skeleton.body) / "model.pkl"
    if not path.exists():
        pytest.skip("build the underlying model first")
    return pickle.loads(path.read_bytes())


def test_the_skin_covers_the_model_and_the_fat_at_rest(built, beneath):
    identity = np.tile(np.eye(4), (len(beneath.skeleton.names), 1, 1))
    shown, hit = cover.through(built.layers["skin"], [built.layers["fat"], *beneath.layers.values()], identity)
    assert shown / hit < 1e-4, f"{shown} of {hit} rays meet something else before the skin"


def test_fat_leaves_drawn_what_no_fat_lies_over(built, beneath):
    assert {"auricle_r", "nasal_cartilages", "eyeball_r"}.isdisjoint(built.covered)
    assert {"humerus_r", "scapula_r", "clavicle_r"} <= built.covered.keys()
    layers = cover.drawn_under_fat(beneath, built)
    shown = {cell for layer in layers for cell in np.unique(layer.cell[layer.F[:, 0]])}
    assert {s.id for s in beneath.instances if s.cell in shown} >= {"auricle_r", "nasal_cartilages", "eyeball_r"}


def _stretched(built, beneath, name):
    """How many times its length at rest every edge of the skin is in a pose, and the edges' share of its area."""
    sk = built.skeleton
    if not motionfile.examples(sk.body).exists():
        pytest.skip("build the example poses first")
    q, _ = pose.Motion.of(beneath).local(name)
    matrices = pose.skin_matrices(sk, pose.world_matrices(sk, q))
    skin = built.layers["skin"]
    moved = pose.skinned(skin, matrices)
    F = skin.F.astype(np.int64)
    E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    rest = np.linalg.norm(skin.V[E[:, 0]] - skin.V[E[:, 1]], axis=1)
    long = rest > 5e-4
    times = np.linalg.norm(moved[E[:, 0]] - moved[E[:, 1]], axis=1) / np.maximum(rest, 1e-9)
    return times[long], np.repeat(meshops.face_areas(skin.V.astype(float), F), 3)[long], matrices


def test_raising_the_arms_draws_on_the_skin_of_the_flank_not_on_a_strip_of_it(built, beneath):
    times, area, matrices = _stretched(built, beneath, "arms_overhead")
    # Taken from the muscles beneath alone, the weights tore it 11 times its length at the end of the armpit's fold.
    assert np.average(times > 3, weights=area) < 0.0003  # 0.01 %
    assert np.quantile(times, 0.999) < 3  # 2.5 on him, 2.8 on her, at the end of the armpit's fold
    shown, hit = cover.through(built.layers["skin"], [], matrices)
    assert shown / hit < 0.0005


@pytest.mark.parametrize("name", ["squat_bottom", "pancake", "chin_up_hang", "front_split"])
def test_the_skin_hardly_stretches_beyond_three_times_in_deep_poses(built, beneath, name):
    times, area, _ = _stretched(built, beneath, name)
    assert np.average(times > 3, weights=area) < 0.0005  # at most 0.03 %


# arms as people raise them, and the share of the skin round the shoulder that may be drawn to more than twice its
# length there: people's skin stretches by 53 to 61 % at most, and breaks at 54 +- 17 % when cut out
RAISED = {
    "hanging": ({"flexion": 163, "abduction": 12, "rotation": -57}, 21, 0.02),
    "overhead": ({"flexion": 160}, 0, 0.02),
    "up at the side": ({"abduction": 148, "rotation": 45}, 0, 0.012),
    "level at the side": ({"abduction": 80}, 0, 0.002),
    "level in front": ({"flexion": 90}, 0, 0.003),
}


@pytest.mark.parametrize("arm", RAISED)
def test_a_raised_arm_shows_an_even_armpit_in_the_right_light(built, arm):
    """With the fold as low as the muscles touched, 4 % of this skin was beyond twice its length in a hang and 4 to 5 %
    lit from more than 60 degrees off, at the end of the fold: a jagged edge ran round the arm."""
    turns, up, most = RAISED[arm]
    sk, skin = built.skeleton, built.layers["skin"]
    M = drape.matrices(sk, {"upper_arm": turns, "shoulder": {"elevation": up}})
    V, F = skin.V.astype(float), skin.F.astype(np.int64)
    P, N = pose.skinned(skin, M), pose.morphed(skin, M)[1]
    near = np.linalg.norm(np.c_[-np.abs(V[:, 0]), V[:, 1:]] - sk.positions[sk.index("upper_arm_r")], axis=1) < 0.25
    E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    area = np.repeat(meshops.face_areas(V, F), 3)
    rest = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    here = near[E[:, 0]] & (rest > 5e-4)
    times = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)[here] / rest[here]
    assert np.average(times > 2, weights=area[here]) < most
    # the normals as an app turns them, against those of the posed skin
    turned = sum(w[:, None] * np.einsum("nab,nb->na", M[j, :3, :3], N) for j, w in zip(skin.joints.T, skin.weights.T))
    turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-9)
    _, same = np.unique(V, axis=0, return_inverse=True)  # along the borders of two colours points are there twice
    welded = np.zeros((same.max() + 1, 3))
    welded[same.ravel()] = P
    there = meshops.vertex_normals(welded, same.ravel()[F])[same.ravel()]
    off = np.einsum("ij,ij->i", turned, there) < 0.5
    share = np.bincount(F.ravel(), np.repeat(meshops.face_areas(V, F) / 3, 3), len(V))
    assert np.average(off[near], weights=share[near]) < 0.03


def _welded(built, spec):
    """The skin posed: (points at rest, posed, faces, weights, matrices), a point of two colours once."""
    sk, skin = built.skeleton, built.layers["skin"]
    M = drape.matrices(sk, spec)
    V, first, same = np.unique(skin.V.astype(float), axis=0, return_index=True, return_inverse=True)
    W = np.zeros((len(V), len(sk.names)))
    np.add.at(W, (np.arange(len(V))[:, None], skin.joints[first].astype(int)), skin.weights[first])
    return V, pose.skinned(skin, M)[first], same.ravel()[skin.F.astype(np.int64)], W, M


UP = {"upper_arm": {"flexion": 178, "rotation": -50}}  # straight up as people hold it, turned in
HANGING = {"upper_arm": {"flexion": 163, "abduction": 12, "rotation": -57}, "shoulder": {"elevation": 21}}


def test_the_turn_of_a_raised_arm_runs_out_over_the_whole_upper_arm(built):
    """All of it under the deltoid, the arm looked wrung."""
    V, P, F, _, M = _welded(built, UP)
    sk = built.skeleton
    shoulder, elbow = (sk.positions[sk.index(name)] for name in ("upper_arm_r", "forearm_r"))
    long = np.linalg.norm(elbow - shoulder)
    way, bone = (elbow - shoulder) / long, M[sk.index("upper_arm_r")]
    aside = np.cross(way, [0.0, 0.0, 1.0])
    ahead = np.cross(way, aside)

    def round_the_bone(points):
        off = points - shoulder
        return off @ way, off @ aside + 1j * (off @ ahead)

    (down, before), (now, after) = map(round_the_bone, (V, (P - bone[:3, 3]) @ bone[:3, :3]))
    arm = (V[:, 0] < shoulder[0] + 0.015 + np.clip(down - 0.08, 0, None) / 10) & (np.abs(before) < 0.085)
    share = np.bincount(F.ravel(), np.repeat(meshops.face_areas(V, F), 3), len(V))
    at = np.arange(0.03, 0.8 * long, 0.01)
    turned = [(after * np.conj(before) * share)[arm & (np.abs(now - y) < 0.01)].sum() for y in at]
    a_centimetre = np.convolve(np.diff(np.degrees(np.unwrap(np.angle(turned)))), np.ones(3) / 3, "valid")
    assert np.abs(a_centimetre).max() < 6  # degrees: 6.8 on him and 6.4 on her with the joints' weights alone


@pytest.mark.parametrize("spec", [UP, {"upper_arm": {"flexion": 150, "rotation": 5}}], ids=["straight up", "ahead"])
def test_no_furrow_runs_from_a_raised_arm_s_pit_to_the_top_of_the_shoulder(built, spec):
    """Chest and arm went into each other there, in a line like a cut."""
    _, P, F, W, M = _welded(built, spec)
    sk = built.skeleton
    centre = morphs._place(sk, M, "upper_arm_r")
    near = (np.linalg.norm(P - centre, axis=1) < 0.18) & (P[:, 0] < -0.01) & (morphs._held(W, sk, "head") < 0.3)
    deep = outline.Filled(morphs._headless(P, W, sk, M), F, P[near])(P[near])[0]
    share = np.bincount(F.ravel(), np.repeat(meshops.face_areas(P, F), 3), len(P))[near]
    assert np.average(deep < -0.003, weights=share) < 0.0075  # 0.85 and 1.6 % on him before


def test_a_raised_arm_leaves_the_skin_under_the_hair_in_its_place(built):
    """The hair has no morphs: moved by 3 to 5 mm the skin of her nape showed in flecks between it."""
    sk, hair = built.skeleton, cKDTree(built.layers["hair"].V)
    for spec in (UP, HANGING):
        V, P, _, W, M = _welded(built, spec)
        under = (hair.query(V)[0] < 0.004) & (V[:, 1] > sk.positions[sk.index("neck_02"), 1])
        joints = np.einsum("nj,jab,nb->na", W, M[:, :3], np.c_[V, np.ones(len(V))])
        assert under.sum() > 1000 and np.linalg.norm(P - joints, axis=1)[under].max() < 0.002


def test_a_blade_moved_on_its_own_tears_no_skin(built):
    """Found with the blade only where the arm sets it, the morphs grew without bounds where a pose moves it: the skin
    before the shoulder broke into plates, 60 to 170 cm2 of it inside out."""
    pushed = (
        {"upper_arm": {"flexion": 51}, "scapula": {"protraction": 20}},
        {"upper_arm": {"flexion": 115}, "scapula": {"protraction": 18}},
        {"upper_arm": {"flexion": 80}, "scapula": {"protraction": -18, "elevation": -9}},
        {"upper_arm": {"abduction": 136, "rotation": -18}, "scapula": {"protraction": 11, "elevation": 13}},
    )
    matrices = np.array([drape.matrices(built.skeleton, spec) for spec in pushed])
    assert max(cover_check.turned_over(built.layers["skin"], built.skeleton)(matrices)) < 10


def test_the_check_of_raised_arms_sees_skin_that_a_pose_turns_over():
    x, y = (a.ravel() for a in np.meshgrid(np.linspace(-0.1, 0.1, 21), np.linspace(-0.1, 0.1, 21)))
    corner = np.arange(20 * 21).reshape(20, 21)[:, :20].ravel()  # of every square centimetre
    V = np.column_stack([x, y, np.zeros(len(x))])
    F = np.concatenate([corner[:, None] + (0, 1, 22), corner[:, None] + (0, 22, 21)])
    middle = np.flatnonzero((np.abs(x) < 0.015) & (np.abs(y) < 0.015))  # four of them, as an arm turns by 90 degrees
    turn = model.Morph("", (1, 0, 1, 0), middle.astype(np.uint32), np.float32(V[middle] * [-2, 0, 0]), np.zeros((9, 3)))
    names = ["spine_05", "upper_arm_r", "upper_arm_l"]
    sk = SimpleNamespace(names=names, index=names.index, positions=np.array([[0, -0.2, 0], [0, 0, 0], [1, 0, 0]]))
    M = np.tile(np.eye(4), (2, 3, 1, 1))
    M[1, 1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    still, turned = cover_check.turned_over(dataclasses.replace(_layer(V, F), morphs=[turn]), sk)(M)
    assert still == 0 and 4 <= turned < 12


def test_a_packed_file_holds_what_the_morphs_do_to_the_normals(built):
    """It keeps nothing beyond 1: cut off there, the light of single points was wrong and they stood out dark."""
    assert all(np.abs(m.turns).max() <= 1 for name in ("fat", "skin") for m in built.layers[name].morphs)


def test_the_armpit_s_fold_is_open_to_its_end(built):
    """Arm and flank lie apart up there too. Where the making of her outline closed the fold its faces shrank to a
    tenth, and a raised arm tore them."""
    skin, sk = built.layers["skin"], built.skeleton
    V, F = skin.V.astype(np.float64), skin.F.astype(np.int64)
    P, tree = V[F].mean(axis=1), meshops.triangle_tree(V, F)
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    size = np.linalg.norm(N, axis=1)
    N /= np.maximum(size, 1e-15)[:, None]
    x, y, z = sk.positions[sk.index("upper_arm_r")]
    near = np.flatnonzero((np.abs(P - (x + 0.02, y - 0.1, z + 0.04)) < (0.05, 0.05, 0.08)).all(axis=1))
    gaps = {k: gap for k in near if (gap := tree.ray_cast(P[k] + 1e-6 * N[k], N[k], 0.012)[3]) is not None}
    # cut 2.6 mm wide and more, and evened out until the two sides are unfold.APART from each other, but for 0.2 to
    # 2.1 % of its skin in the corner where it ends; closed over its last 12 mm it is 6 to 8 %
    close = sum(size[k] for k, gap in gaps.items() if gap < unfold.APART) / sum(size[k] for k in gaps)
    assert len(gaps) > 100 and close < 0.04, close


def test_the_armpit_s_fold_ends_where_the_axilla_lies(built):
    """Men's armpits lie at 0.762 of their stature and women's at 0.757 (ANSUR): looked for as the highest place between
    arm and flank where the skin faces down."""
    skin = built.layers["skin"]
    V, F = skin.V.astype(np.float64), skin.F.astype(np.int64)
    sk = built.skeleton
    shoulder, elbow = (sk.positions[sk.index(f"{name}_r")] for name in ("upper_arm", "forearm"))
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15)
    P = V[F].mean(axis=1)
    here = (np.abs(P[:, 0] - shoulder[0]) < 0.06) & (np.abs(P[:, 2] - shoulder[2]) < 0.05)
    here &= (P[:, 1] < shoulder[1] - 0.04) & (P[:, 1] > elbow[1]) & (N[:, 1] < -0.7)
    share = (P[here, 1].max() - V[:, 1].min()) / np.ptp(V[:, 1])
    assert abs(share - (0.762 if sk.body == "male" else 0.757)) < 0.02, share


def _check_intersections(body):
    import bpy  # noqa: F401  (registers mathutils)

    folder = build_of(body)
    layers = pickle.loads((folder / "cover.pkl").read_bytes()).layers
    del layers["hair"]  # its locks lie in each other, and what stands off the skin begins beneath it
    V, _, _, F = rays.joined(pickle.loads((folder / "model.pkl").read_bytes()))
    inside = meshops.triangle_tree(V, F)
    trees = {name: meshops.triangle_tree(layer.V, layer.F) for name, layer in layers.items()}
    assert not trees["fat"].overlap(trees["skin"]), body
    for name, tree in trees.items():
        assert not tree.overlap(inside), (body, name)
        # Two depots have separate copies of their common rim and walls. Only faces sharing a point may meet.
        layer = layers[name]
        _, vertex = np.unique(layer.V, axis=0, return_inverse=True)
        for i, j in tree.overlap(tree):
            assert np.isin(vertex[layer.F[i]], vertex[layer.F[j]]).any(), (body, name, i, j)

    # Quantising both sides of a narrow gap can reintroduce crossings. Use the signed 14-bit position grid
    # of the compressed GLB, centred and scaled on the whole body.
    skin = layers["skin"].V.astype(float)
    centre = (skin.max(axis=0) + skin.min(axis=0)) / 2
    step = np.ptp(skin, axis=0).max() / (2 * (2**13 - 1))

    def rounded(points, faces):
        return meshops.triangle_tree(np.rint((points - centre) / step) * step, faces)

    fat = layers["fat"]
    assert not rounded(fat.V, fat.F).overlap(rounded(V, F)), body
    if own := breast.spec(body):
        # Check the distance to the nearest triangles, also between vertices, on the exported surfaces.
        cells = {s.id: s.cell for s in catalog.load()}
        chest = np.flatnonzero(fat.cell == cells["subcutaneous_fat_chest"])
        inner = chest[len(chest) // 2 :]
        back = meshops.triangle_tree(fat.V, fat.F[np.isin(fat.F, inner).all(axis=1)])
        gland = fat.cell == cells["mammary_gland"]
        triangles = fat.V[fat.F[gland[fat.F[:, 0]]]]
        midpoints = (triangles + np.roll(triangles, 1, axis=1)) / 2
        samples = np.concatenate([fat.V[gland], triangles.mean(axis=1), midpoints.reshape(-1, 3)])
        for surface, limit in ((trees["skin"], "gland_front"), (back, "gland_back")):
            nearest = min(surface.find_nearest(v)[3] for v in samples)
            assert nearest >= own[limit], (limit, nearest)


def test_no_intersecting_triangles_at_rest(built):
    # Blender and OpenUSD can load incompatible versions of the same DLL in a shared pytest process.
    if not (build_of(built.skeleton.body) / "model.pkl").exists():
        pytest.skip("build the underlying model first")
    code = "import sys; from tests.test_cover import _check_intersections; _check_intersections(sys.argv[1])"
    subprocess.run([sys.executable, "-c", code, built.skeleton.body], cwd=ROOT, check=True)


def test_every_segment_has_its_skin_and_its_fat():
    spec = subcutis.load("male")
    for name in subcutis.SEGMENTS:
        if name in subcutis.PARTS:  # by places: millimetres of epidermis and dermis, of his fat and of hers
            values = np.array([place[1:] for place in spec["places"][name]])
            assert 1.0 < values[:, 0].min() and values[:, 0].max() < 3.0 and 0.3 < values[:, 1:].min() < 20
            continue
        assert 1.0 < spec["skin"][name] < 3.5, name
        for body in BODIES:
            assert 0 < subcutis.literature_fat(name, body) < 17, name


def test_her_skin_is_thinner_and_her_fat_thicker_than_his():

    ratio = bodies.load("female")["subcutis"]["skin"]
    for name in set(subcutis.SEGMENTS) - set(subcutis.PARTS):
        his, hers = subcutis.load("male")["skin"][name], subcutis.load("female")["skin"][name]
        assert np.isclose(hers, his * ratio.get(name, 1.0)) and 0.7 < hers / his < 1.1, name
        assert subcutis.literature_fat(name, "female") > subcutis.literature_fat(name, "male"), name


def test_the_breast_runs_out_into_the_chest_without_an_edge():
    own, s = breast.spec("female"), np.linspace(0, 1.6, 1601)
    for way in ("up", "down", "in", "out"):
        b, soft = own["profile"][way], own["crease"][way]
        foot = {"s": s, "b": np.full(len(s), b), "crease": np.full(len(s), soft), "front": np.ones(len(s), bool)}
        rise, flat = (breast.heights(foot | {"rounded": top}, 1.0) for top in (own["rounded"], 0))
        assert rise[0] == pytest.approx(1) and (np.diff(rise) <= 0).all()
        assert np.allclose(flat[s < 0.7], (1 - s[s < 0.7] ** 2) ** b, atol=0.03)
        assert 1 - rise[100] < 0.7 * (1 - flat[100])  # round at the top: it falls off from there more slowly
        assert (rise[s >= breast.RISES] == 0).all() and rise[s < breast.RISES].min() < 1e-3
        slope = np.diff(rise) / np.diff(s)
        assert np.abs(np.diff(slope)[s[1:-1] < breast.RISES - 0.01]).max() < 0.02


def test_the_chest_beneath_a_breast_lies_over_the_relief_of_its_muscles():
    def chest(relief, n):
        """A chest over a grid of n by n points with such a relief, how much it rises, and which points lie outside."""
        x, y = np.meshgrid(np.linspace(-2, 2, n), np.linspace(-2, 2, n), indexing="ij")
        at = np.arange(n * n).reshape(n, n)
        a, b, c, d = at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]
        F = np.stack([np.stack([a, b, c], -1), np.stack([a, c, d], -1)]).reshape(-1, 3)
        z = 0.06 - 0.008 * (x**2 + 0.5 * y**2) + relief(x, y)
        foot = {"xn": x.ravel(), "yn": y.ravel(), "front": np.ones(n * n, bool)}
        ahead = np.tile([0.0, 0.0, 1.0], (n * n, 1))
        rise = breast.filled(np.stack([0.06 * x, 0.06 * y, z], axis=-1).reshape(-1, 3), F, ahead, foot)
        return z, rise.reshape(n, n), np.hypot(x, y)

    def bend(z, off):
        return np.abs(np.diff(z, 2, axis=1))[off[:, 1:-1] < 0.9].max()

    for relief, least, bent in (
        (lambda x, y: 0.004 / (1 + np.exp(-20 * y)), 0.002, 0.3),  # a muscle that ends across the middle
        (lambda x, y: -0.004 * np.exp(-((y / 0.12) ** 2)) * (np.abs(x) < 0.8), 0.0035, 0.3),  # a groove
        (lambda x, y: 0 * x, -1e-6, 1.01),
    ):
        z, rise, off = chest(relief, 65)
        assert rise.max() > least and bend(z + rise, off) < bent * bend(z, off)
        assert rise.min() > -0.0005 and (rise[off >= breast.EVEN[1]] == 0).all()  # held up from beneath
        assert np.allclose(chest(relief, 129)[1][::2, ::2], rise, atol=0.0005)  # whatever its faces


def test_only_she_has_breasts():
    assert breast.spec("male") is None
    own = breast.spec("female")
    assert 0.7 < own["height"] < 0.75 and 0.1 < own["breadth"] < 0.12 and 1.0 < own["depth"] < 1.05
    assert 0.15 < own["gland"] < 0.3 and own["gland_front"] > own["gland_back"] > 0


def test_refining_leaves_no_point_in_the_middle_of_an_edge():
    V, F = sphere(0.1)
    inside = V[:, 0] > 0.05
    V2, F2, pairs = meshops.refine(V, F, inside, pairs=True)
    assert np.array_equal(V2[len(V) :], V[pairs].mean(axis=1))
    assert meshops.edge_stats(F2) == (0, 0) and len(F2) > len(F)
    assert np.isclose(meshops.area(V2, F2), meshops.area(V, F), rtol=0.01)  # flat splits: the same surface
    assert (meshops.face_areas(V2, F2) > 0).all()
    assert np.array_equal(V2[: len(V)], V)
    E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    assert (cKDTree((V[E[:, 0]] + V[E[:, 1]]) / 2).query(V2[len(V) :])[0] < 1e-12).all()  # new points: middles


def test_refining_can_leave_short_edges_whole():
    V, F = box((0, 0, 0), (0.01, 0.01, 0.001))
    V2, F2 = meshops.refine(V, F, np.ones(len(V), bool), 0.005)
    assert meshops.edge_stats(F2) == (0, 0) and np.isclose(meshops.area(V2, F2), meshops.area(V, F))
    corners = np.array([(x, y, 0.0005) for x in (0, 0.01) for y in (0, 0.01)])
    assert cKDTree(V2).query(corners)[0].min() > 0.0004  # no point in the middle of the four edges of 1 mm
    assert len(V2) == len(V) + 14  # one in that of the others and of the diagonals
    whole = meshops.refine(V, F, np.ones(len(V), bool), 0.02)
    assert np.array_equal(whole[0], V) and len(whole[1]) == len(F)


def test_refining_splits_both_sides_alike():
    # rows of points half a step apart: isosceles faces, whose two ways to split are as short as each other
    V = np.array([(x + y % 2 / 2, 0.8 * y, 0.0) for y in range(9) for x in range(-6, 7 - y % 2)])
    F = Delaunay(V[:, :2]).simplices
    flip = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2] < 0
    F[flip] = F[flip][:, ::-1]  # all facing +z, as a closed surface's faces all face out
    mirror = cKDTree(V).query(V * [-1, 1, 1])[1]
    F = F[[set(f) != set(mirror[f]) for f in F]]  # a face that is its own mirror image cannot split as one
    rng = np.random.default_rng(0)
    for _ in range(20):
        pick = rng.random(len(V)) < 0.15
        V2, F2 = meshops.refine(V, F, pick | pick[mirror])
        mirror2 = cKDTree(V2).query(V2 * [-1, 1, 1])[1]
        assert {tuple(sorted(f)) for f in mirror2[F2]} == {tuple(sorted(f)) for f in F2}


def test_the_skin_s_faces_follow_the_furrows_of_its_relief():
    V, F = sphere(0.1)  # its edges are some 1.5 cm long, the furrow round it 1 cm wide

    def lean(V, N):
        slope = 60 * V[:, 1] * np.exp(-((V[:, 1] / 0.008) ** 2))
        return slope[:, None] * (np.array([0.0, 1.0, 0.0]) - N[:, 1:2] * N)

    V2, F2 = cover_skin._following(V, F, lean)
    assert meshops.edge_stats(F2) == (0, 0) and len(closed.mirror_map(V2)) == len(V2)
    new = np.abs(V2[cKDTree(V).query(V2)[0] > 1e-9, 1])
    assert len(new) > 50 and new.max() < 0.03  # none far from it

    def missed(V, F):
        N, (i, j) = meshops.vertex_normals(V, F), meshops.edges_of(F)[0].T
        at = lean(V, N)
        return np.linalg.norm(lean((V[i] + V[j]) / 2, cover_skin._unit(N[i] + N[j])) - (at[i] + at[j]) / 2, axis=1)

    assert missed(V2, F2).max() < missed(V, F).max() / 2


def test_the_skin_sees_how_far_the_other_side_of_a_fold_is():
    P, F = box((-0.02, 0.0, 0.0), (-0.002, 0.03, 0.03))
    Q, G = box((0.002, 0.0, 0.0), (0.02, 0.03, 0.03))  # 4 mm beside it
    middle, away = np.array([[-0.002, 0.012, 0.011]]), np.array([[-0.02, 0.012, 0.011]])
    V, faces = np.concatenate([P, Q, middle, away]), np.concatenate([F, G + len(P)])
    N = np.concatenate([np.tile([0.0, 0.0, 1.0], (len(V) - 2, 1)), [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]])
    ahead = cover_fat._ahead(V, faces, N)
    assert np.isclose(ahead[-2], 0.004, atol=1e-5) and np.isinf(ahead[-1])


def test_a_slanted_column_keeps_its_volume():
    bottom = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    assert breast._slab(bottom + [1, 0, 1], bottom, faces) == pytest.approx(1.0)


def test_her_gland_lies_in_her_breasts(built):
    fat = built.layers["fat"]
    cell = next(s.cell for s in catalog.load() if s.id == "mammary_gland")
    here = fat.cell == cell
    if not breast.spec(built.skeleton.body):
        assert not here.any()
        return
    gland = fat.V[here].astype(np.float64)
    assert _over_breasts(built, gland).mean() > 0.95
    faces = fat.F[here[fat.F].all(axis=1)].astype(np.int64)
    local = np.full(len(fat.V), -1)
    local[np.flatnonzero(here)] = np.arange(here.sum())
    volume = meshops.volume(gland, local[faces]) / 2 * 1e6
    assert 30 < volume < 150, volume  # cm3 a breast: MRI finds about 50 to 90 in young women
    assert built.covered["mammary_gland"] == ["subcutaneous_fat_chest"]


def test_her_breasts_are_smooth_and_face_the_front_at_every_height(built):
    own = breast.spec(built.skeleton.body)
    if not own:
        return
    skin = built.layers["skin"]
    V, same = np.unique(skin.V.astype(np.float64), axis=0, return_inverse=True)  # closed over the borders of its cells
    F = same.reshape(-1)[skin.F.astype(np.int64)]
    foot = breast.footprint(V, own, np.ones(len(V), bool))
    assert foot["front"][foot["s"] < 0.8].all()  # a row of the trunk taken for its back would stay flat
    inside = F[(foot["s"][F] < 1).all(axis=1)]
    normal = np.cross(V[inside[:, 1]] - V[inside[:, 0]], V[inside[:, 2]] - V[inside[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    across = cover_fat._neighbours(F, len(V))[(foot["s"][F] < 1).all(axis=1)]
    face_normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    face_normal /= np.linalg.norm(face_normal, axis=1, keepdims=True)
    bend = np.degrees(np.arccos(np.clip(np.einsum("nd,nkd->nk", normal, face_normal[across]), -1, 1)))
    assert np.quantile(bend, 0.99) < 30, np.quantile(bend, 0.99)  # degrees between neighbouring faces


def _arm_share(layer, skeleton):
    arm = [i for i, name in enumerate(skeleton.names) if name.startswith(("upper_arm", "forearm", "hand"))]
    return (layer.weights * np.isin(layer.joints, arm)).sum(axis=1)


def test_her_bust_is_as_deep_as_women_s_measures_ask(built):
    own = breast.spec(built.skeleton.body)
    if not own:
        return
    skin = built.layers["skin"]
    V, F = skin.V.astype(np.float64), skin.F.astype(np.int64)
    depth = breast.bust(V, F, _arm_share(skin, built.skeleton) < 0.5, own)[0]
    assert abs(depth - breast.depth_target(own)) < 0.001, depth


def test_raised_arms_draw_her_breasts_in_and_up_and_make_them_flatter(built, beneath):
    own = breast.spec(built.skeleton.body)
    if not own:
        return
    skin, sk = built.layers["skin"], built.skeleton
    V = skin.V.astype(np.float64)
    foot = breast.footprint(V, own, _arm_share(skin, sk) < 0.5)
    mine, off = foot["front"] & (V[:, 0] < 0), np.hypot(foot["xn"], foot["yn"])
    fold = mine & (np.abs(foot["xn"]) < 0.3) & (np.abs(foot["yn"] + 1) < 0.1)

    def posed(layer, arm):
        matrices = drape.matrices(sk, {"upper_arm": arm})
        return pose.skinned(layer, matrices)

    def depth(arm):
        muscles = cKDTree(np.concatenate([posed(layer, arm) for layer in beneath.layers.values()]))
        return muscles.query(posed(skin, arm)[mine & (off < 0.35)])[0].max()

    rest = depth({})
    up = {"abduction": 148, "rotation": 45}, {"flexion": 178}
    for arm, inwards in (({"abduction": 90}, 0.004), (up[0], 0.012), (up[1], 0.012)):
        way = posed(skin, arm) - V
        assert inwards < way[mine & (off < 0.12), 0].mean() < 0.022, arm  # 15 to 20 mm are measured with the arms up
        assert way[mine & (off < 0.12), 1].mean() > 0.003 and np.linalg.norm(way[fold], axis=1).max() < 0.008, arm
        assert depth(arm) < 0.97 * rest, arm


def test_the_navel_shows(built):
    V, body = built.layers["skin"].V.astype(np.float64), built.skeleton.body
    at = np.array([detail.spec()["navel"]["at"]]) / 1000
    if body != BODIES[0]:
        at = bodies.carry_points(body, at)
    off, front = np.hypot(V[:, 0], V[:, 1] - at[0, 1]), V[:, 2] > at[0, 2] - 0.03
    deep, beside = (V[front & (off > lo) & (off < hi), 2].mean() for lo, hi in ((-1, 0.004), (0.018, 0.026)))
    assert 0.003 < beside - deep < 0.008


def test_no_skin_hangs_on_the_other_side_s_shoulder(built):
    sk = built.skeleton
    far = np.array([name.endswith("_l") and drape._hangs(sk, j, "spine_05") for j, name in enumerate(sk.names)])
    for layer in (built.layers["skin"], built.layers["fat"]):
        beside = layer.V[:, 0] < -drape.MIDDLE[0]
        assert (layer.weights * far[layer.joints]).sum(axis=1)[beside].max() < 0.01


def test_her_breasts_move_with_the_rib_cage_not_the_arms(built):
    own = breast.spec(built.skeleton.body)
    if not own:
        return
    skin, fat = built.layers["skin"], built.layers["fat"]
    V = np.concatenate([skin.V, fat.V]).astype(np.float64)  # the skin sets the frame: floor, stature, bust point
    foot = breast.footprint(V, own, np.ones(len(V), bool))
    share = np.concatenate([_arm_share(skin, built.skeleton), _arm_share(fat, built.skeleton)])
    # its middle not at all; towards the edge a raised arm draws the skin along, 13 mm at 0.8 of the radius
    for radius, most in ((0.6, 0.001), (0.8, 0.06)):
        here = (foot["s"] < radius) & foot["front"]
        assert here[: len(skin.V)].sum() > 100 and here[len(skin.V) :].sum() > 100
        assert share[here].max() < most, radius
