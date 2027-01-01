import functools
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy import ndimage, sparse

from pipeline import anchors, bodies, catalog, lattice, masses, meshops, rig, shape, stretch, tree, voxel
from pipeline.paths import BODIES, DIST, RIG, build_of, dist_of

HIS, HERS = (build_of(body) for body in BODIES)
both = pytest.mark.skipif(
    not all((folder / "model.pkl").exists() for folder in (HIS, HERS)),
    reason="run `uv run python -m pipeline all`, plain and with --body female, first",
)
SPEC = yaml.safe_load((RIG / "bodies" / "female.yaml").read_text(encoding="utf-8"))


@functools.cache
def models():
    return tuple(pickle.loads((folder / "model.pkl").read_bytes()) for folder in (HIS, HERS))


@functools.cache
def meshes():
    return tuple(lattice.load_meshes(folder) for folder in (HIS, HERS))


def test_a_limb_segment_keeps_its_round_ends_and_takes_its_length_in_the_shaft():
    start, end, at = np.zeros(3), np.array([0.0, -0.4, 0.0]), np.array([0.1, 1.0, 0.0])
    moved = shape.Segment(start, end, at, 0.30, 0.9, np.eye(3))
    assert moved(start[None])[0] == pytest.approx(at)
    assert moved(end[None])[0] == pytest.approx(at + [0.0, -0.30, 0.0])
    for joint in (start, end):
        ball = joint + 0.01 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]], float)
        assert np.linalg.norm(moved(ball) - moved(joint[None]), axis=1) == pytest.approx(0.009, rel=0.03)
    down = moved(np.column_stack([np.zeros(50), -np.linspace(0, 0.4, 50), np.zeros(50)]))[:, 1]
    assert (np.diff(down) < 0).all()


def test_a_turned_segment_turns_about_its_first_joint():
    turn = bodies.about_z(10.0)
    moved = shape.Segment(np.zeros(3), np.array([0.0, -0.3, 0.0]), np.zeros(3), 0.3, 1.0, turn)
    end = moved(np.array([[0.0, -0.3, 0.0]]))[0]
    assert end == pytest.approx([-0.3 * np.sin(np.radians(10)), -0.3 * np.cos(np.radians(10)), 0.0])


def test_every_muscle_has_a_volume_and_the_body_names_no_structure_that_is_not_there():
    structures = catalog.load()
    asked = shape.targets(structures, SPEC)
    assert set(asked) == {s.id for s in structures if s.layer == "muscles"}
    with_bones = {s.id for s in structures if s.layer == "muscles" and s.group in ("face_muscles", "eyes")}
    assert {sid for sid, ratio in asked.items() if ratio is None} == with_bones | {"pelvic_floor", "tongue"}
    assert all(0.4 < ratio < 1 for ratio in asked.values() if ratio is not None)
    wrong = {**SPEC, "muscles": {**SPEC["muscles"], "no_such_group": 0.5}}
    with pytest.raises(ValueError, match="no_such_group"):
        shape.targets(structures, wrong)


SPACING = 3 * lattice.H


def bent(counts=(17, 28, 14), by=0.006):
    at = bodies.centres(counts, np.array([-counts[0] * SPACING, 0.1, -0.02]), SPACING)
    wave = np.sin(60 * at[..., [1, 2, 0]]) + np.cos(45 * at[..., [2, 0, 1]])
    return bodies.Carried([(by * wave).astype(np.float32)], np.array([-counts[0] * SPACING, 0.1, -0.02]), SPACING)


def _in_numpy(monkeypatch, module, kernel):
    monkeypatch.setattr(module, "native", SimpleNamespace(compiled=lambda *_: kernel))


def test_the_way_back_is_that_followed_by_scipy_and_leads_to_the_point(monkeypatch):
    carried, rng = bent(), np.random.default_rng(1)
    points = carried.origin + rng.uniform(-0.1, 1.1, (900, 3)) * [0.07, 0.1, 0.05]
    fast = carried.back(points, 0, 1.0)

    def followed(points, rounds, step, enough, _shift, _shape, _origin, _spacing, found):
        active = np.arange(len(points))
        for _ in range(rounds):
            delta = carried(found[active]) - points[active]
            found[active] -= step * delta
            active = active[np.abs(delta).max(axis=1) > enough]

    _in_numpy(monkeypatch, bodies, followed)
    assert np.array_equal(fast, carried.back(points, 0, 1.0))
    there = np.linalg.norm(carried(fast) - points, axis=1) < 1e-7
    assert there[(np.abs(points - carried.origin - [0.03, 0.05, 0.025]) < 0.02).all(axis=1)].all()


def _sources(back, grid):
    low, share = back._between(grid)
    out = np.moveaxis(back.way[tuple(slice(cell[0], cell[-1] + 2) for cell in low)], -1, 0).astype(float)
    for a in range(3):
        own = low[a] - low[a][0]
        below = out.take(own, a + 1)
        out = below + share[a].reshape(-1, *(1,) * (2 - a)) * (out.take(own + 1, a + 1) - below)
    return out.astype(np.float32)


def test_what_comes_from_a_solid_is_what_scipy_reads_at_each_source():
    way = bodies.centres((9, 21, 11), np.array([-9 * SPACING, 0.1, -0.02]), SPACING)
    way = (way + 0.002 * np.sin(90 * way[..., ::-1])).astype(np.float32)
    way[:2], way[:, 18:] = shape.NOWHERE, shape.NOWHERE
    origin = np.array([-9 * SPACING, 0.1, -0.02])
    back = shape.Back(way, origin, SPACING)
    grid = voxel.Grid((-25, 78, -17), (25, 64, 33), lattice.H)
    solid = np.zeros((26, 60, 34), bool)
    solid[8:19, 6:50, 9:13], solid[12:26, 30:36, 10:30] = True, True
    share = np.random.default_rng(2).random((9, 21, 11)).astype(np.float32)
    sources, inside = _sources(back, grid), np.zeros(grid.shape, bool)
    back.within(grid, share, origin, inside)
    there = [(p - o) / SPACING - 0.5 for p, o in zip(sources, origin)]
    assert np.array_equal(inside, ndimage.map_coordinates(share, there, order=1, mode="constant") > 0.5)
    assert 0.1 < inside.mean() < 0.9
    for reach in (2, 5, 9):
        distance, lo = voxel.sdf(solid, lattice.H, smooth=0, reach=reach), (-26, 80, -18)
        at = [p / lattice.H - o - 0.5 for p, o in zip(sources, lo)]
        d = ndimage.map_coordinates(distance, at, order=1, mode="nearest").ravel()
        found, depth = back.taken(grid, distance, lo, reach)
        assert np.array_equal(found, np.flatnonzero(d <= 0)) and np.array_equal(depth, d[d <= 0]) and len(found) > 1000


def _pulls_one_by_one(cells, stretch):
    fixed, right = cells.fixed.reshape(-1, 3), np.zeros((cells.n, 3))
    for axis, (i, j, w) in enumerate(cells.pairs):
        step = (stretch[i, :, axis] + stretch[j, :, axis]) * (cells.spacing / 2 * w)[:, None]
        a, b = cells.index[i], cells.index[j]
        for p, q, other, sign in ((a, b, j, -1.0), (b, a, i, 1.0)):
            mine = p >= 0
            np.add.at(right, p[mine], sign * step[mine])
            held = mine & (q < 0)
            np.add.at(right, p[held], w[held, None] * fixed[other[held]])
    return right


def _links_by_scipy(cells):
    rows, columns, values = [], [], []
    for i, j, w in cells.pairs:
        a, b = cells.index[i], cells.index[j]
        for p, q in ((a, b), (b, a)):
            both_free = (p >= 0) & (q >= 0)
            rows.append(p[both_free]), columns.append(q[both_free]), values.append(-w[both_free])
    off = np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))
    return sparse.csr_matrix(off, shape=(cells.n, cells.n)) + sparse.diags(cells.diagonal, format="csr")


def test_the_tissue_is_pulled_as_numpy_adds_it_up_and_linked_as_scipy_links_it(monkeypatch):
    handed = []
    monkeypatch.setattr(shape.conjugate.System, "of", lambda *given: handed.append(given))
    rng, form = np.random.default_rng(3), (7, 9, 6)
    kind = rng.choice(3, form, p=(0.1, 0.25, 0.65))
    cells = SimpleNamespace(domain=kind > 0, bone=kind == 1, free=kind == 2, owner=rng.integers(0, 3, form))
    cells.limb, cells.joined, cells.spacing = rng.integers(0, 2, form), rng.random(form) < 0.5, SPACING
    cells.fixed = rng.normal(size=(*form, 3))
    shape.Tissue.link(cells, lambda _: None)
    stretch = rng.normal(size=(kind.size, 3, 3)).astype(np.float32)
    fast = shape.Tissue._pulls(cells, stretch)
    assert np.array_equal(fast, _pulls_one_by_one(cells, stretch)) and (fast != 0).any(axis=1).mean() > 0.9
    (matrix, wall), expected = handed[0], _links_by_scipy(cells)
    for part in ("indptr", "indices", "data"):
        assert np.array_equal(getattr(matrix, part), getattr(expected, part)), part
    assert np.array_equal(wall, 2 * cells.wall)


@both
def test_her_proportions_are_his_times_the_ratios_of_the_body_file():
    his, hers = (m.skeleton for m in models())

    def at(sk, name):
        return sk.positions[sk.index(name)]

    def apart(sk, a, b):
        return np.linalg.norm(at(sk, a) - at(sk, b))

    size = SPEC["stature"]
    tall = [max(layer.V[:, 1].max() for layer in m.layers.values()) for m in models()]
    low = [min(layer.V[:, 1].min() for layer in m.layers.values()) for m in models()]
    assert (tall[1] - low[1]) / (tall[0] - low[0]) == pytest.approx(size, abs=0.004)
    for (a, b), ratio in {
        ("thigh_r", "thigh_l"): SPEC["pelvis"]["hip_joint"],
        ("upper_arm_r", "forearm_r"): SPEC["limbs"]["upper_arm"]["length"],
        ("forearm_r", "hand_r"): SPEC["limbs"]["forearm"]["length"],
        ("hand_r", "middle_01_r"): SPEC["limbs"]["hand"]["length"],
    }.items():
        assert apart(hers, a, b) / apart(his, a, b) == pytest.approx(size * ratio, rel=0.02), (a, b)
    assert hers.positions[hers.mirror] == pytest.approx(hers.positions * [-1, 1, 1], abs=1e-9)


@both
def test_the_humeral_and_scapular_attachments_stay_when_the_muscle_recovers_its_volume():
    muscle = next(s for s in catalog.load() if s.id == "coracobrachialis")
    (part,) = muscle.parts
    source = meshops.volume(*lattice.source_mesh(part))
    with np.load(HERS / "shape.npz") as mapped:
        ratio = dict(zip(mapped["muscles"], mapped["volumes"]))[muscle.id]
    for folder, mesh, target in zip((HIS, HERS), meshes(), (source, source * ratio)):
        ((_, original, _),) = lattice.load_meshes(folder, before=True)[muscle.id]
        ((_, V, F),) = mesh[muscle.id]
        assert meshops.volume(V, F) == pytest.approx(target, rel=1e-8, abs=0)
        assert not np.array_equal(V, original)
        for bone in ("scapula", "humerus"):
            support = tree.Surface(*meshops.merge([item[1:] for item in mesh[bone]]))
            held = support.nearest(original)[2] < stretch.CONTACT
            assert held.any()
            np.testing.assert_array_equal(support.nearest(V)[2] < stretch.CONTACT, held)
            np.testing.assert_array_equal(V[held], original[held])


@both
def test_her_muscles_have_the_volumes_the_body_file_asks_for():
    asked = shape.targets(catalog.load(), SPEC)
    his, hers = ({sid: sum(meshops.volume(V, F) for _, V, F in parts) for sid, parts in m.items()} for m in meshes())
    off = {
        sid: hers[sid] / his[sid] / ratio - 1
        for sid, ratio in asked.items()
        if ratio and sid in hers and his[sid] > 20e-6
    }
    assert max(map(abs, off.values())) < 0.12, {k: round(v, 3) for k, v in off.items() if abs(v) > 0.08}
    region = {g["id"]: g["region"] for g in catalog.groups()}
    sums = {}
    for s in catalog.load():
        if s.layer == "muscles" and s.id in hers:
            both_ = sums.setdefault(region[s.group], [0.0, 0.0])
            both_[0] += his[s.id]
            both_[1] += hers[s.id]
    assert sums["upper_body"][1] / sums["upper_body"][0] == pytest.approx(0.57, abs=0.02)
    assert sums["lower_body"][1] / sums["lower_body"][0] == pytest.approx(0.71, abs=0.02)


@both
def test_her_map_turns_no_face_over():
    def normals(V, F):
        return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])

    his, hers = meshes()
    over = sum(((normals(a[1], a[2]) * normals(b[1], b[2])).sum(1) < 0).sum()
               for sid in hers for a, b in zip(his[sid], hers[sid]))  # fmt: skip
    assert over <= 5, f"{over} faces"


@both
def test_both_full_models_have_the_same_faces_in_the_same_cells():
    releases = [folder / "release.pkl" for folder in (HIS, HERS)]
    if not all(path.exists() for path in releases):
        pytest.skip("build both bodies first")
    his, hers = (pickle.loads(path.read_bytes()).full for path in releases)
    assert list(his.layers) == list(hers.layers)
    for name, layer in his.layers.items():
        assert np.array_equal(layer.F, hers.layers[name].F), name
        assert np.array_equal(layer.cell, hers.layers[name].cell), name


@both
def test_her_anchors_lie_on_her_skin_and_a_bar_as_proud_of_her_palm_as_of_his():
    far = []
    for m in models():
        sk, named = m.skeleton, anchors.load(m.skeleton)
        V = np.concatenate([layer.V for layer in m.layers.values()])
        far.append({
            name: float(np.linalg.norm(V - (sk.positions[a.joint] + a.offset), axis=1).min())
            for name, a in named.items()
            if a.joint is not None
        })  # fmt: skip
    his, hers = far
    assert set(his) == set(hers)
    for name in his:
        assert hers[name] == pytest.approx(his[name], abs=0.003), name
    assert 0.015 < hers["palm_r"] < 0.017


@both
def test_her_segments_are_a_womans():
    his, hers = (masses.Mass(m.skeleton) for m in models())
    assert his.segments == hers.segments and hers.mass.sum() == pytest.approx(1.0)
    share = dict(zip(hers.segments, hers.mass))
    assert share["thigh_r"] == pytest.approx(0.1478, abs=0.001)
    heights = []
    for m, mass in zip(models(), (his, hers)):
        world = np.tile(np.eye(4), (len(m.skeleton.names), 1, 1))
        world[:, :3, 3] = m.skeleton.positions
        V = np.concatenate([layer.V[:, 1] for layer in m.layers.values()])
        heights.append((mass.centre(world)[1] - V.min()) / (V.max() - V.min()))
    assert 0.54 < heights[1] < 0.57, heights


@both
def test_the_skeleton_says_whose_it_is_and_the_male_one_is_the_plain_one():
    assert [m.skeleton.body for m in models()] == list(BODIES)
    assert rig.Skeleton([], [], np.zeros((0, 3)), {}, {}, np.zeros(0), {}).body == BODIES[0]


def test_her_files_are_marked_and_named_after_her():
    folder = dist_of("female")
    if not folder.exists():
        pytest.skip("build the female body first")
    assert all(path.name.startswith("human-muscle-rig.female.") for path in folder.iterdir())
    meta = json.loads((folder / "human-muscle-rig.female.json").read_text())
    motion = json.loads((folder / meta["files"]["motion"]).read_text())
    assert meta["body"] == motion["body"] == "female"
    male = json.loads((DIST / "human-muscle-rig.json").read_text())
    assert "body" not in male and "body" not in json.loads((DIST / male["files"]["motion"]).read_text())
    assert meta["compatibility"] != male["compatibility"]
    for key in ("poses", "setups", "anchors"):
        assert set(meta[key]) == set(male[key]), key
    assert [c["name"] for c in meta["clips"]] == [c["name"] for c in male["clips"]]
    assert [j["name"] for j in meta["joints"]] == [j["name"] for j in male["joints"]]
    hers, his = ([(s["id"], s["cell"]) for s in data["structures"]] for data in (meta, male))
    assert hers == his
