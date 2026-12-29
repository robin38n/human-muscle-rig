import numpy as np

from pipeline import meshops
from pipeline.tissue import equilibrium, expel, touch

from .test_tissue_equilibrium import MU, box


def data():
    vertices = np.array([[-0.015, 0, -0.00015], [0.015, 0, -0.00015], [0, 0.0015, 0.005], [0, -0.0015, 0.005]])
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    a, b, c = np.moveaxis(vertices[faces], 1, 0)
    reverse = (np.cross(b - a, c - a) * (a - vertices.mean(0))).sum(1) < 0
    faces[reverse] = faces[reverse, ::-1]
    plate = box([-0.004, -0.006, -0.005], [0.004, 0.006, 0], (2, 1, 1))
    P, F = meshops.merge([(vertices, faces), plate])
    rigid = np.arange(len(P)) >= len(vertices)
    s = object.__new__(equilibrium.System)
    s.yields, s.tight = np.zeros(len(P), bool), (None, None)
    s.on = on = touch.Surfaces.of(P, F, rigid, rigid, np.full((len(P), 1), -1), np.full(len(P), 0.0003))
    on.bare = rigid[F[:, 0]]
    closed = np.zeros(len(F), bool)
    s.uncover(closed, P)
    return on, P, closed, s.met


def test_both_sides_of_a_fold_pass_a_bone_edge():
    on, P, closed, found = data()
    late = on.all_bare()
    regular = expel.places(on, P, late, closed, MU)
    out = expel.places(on, P, late, closed, MU, found=found)
    n = len(regular.pairs)
    x = np.einsum("ni,nij->nj", out.shares[n:, :3], P[out.pairs[n:, :3]])
    e = np.flatnonzero((on.edges == [0, 1]).all(1))[0]
    reverse = found[on.rigid[on.edges[found[:, 0], 0]] > 0, 0]
    bone, count = np.unique(reverse, return_counts=True)
    interior = bone[(count == 2) & (np.abs(P[on.edges[bone], 0].mean(1)) < 0.004)]
    assert len(x) == 3
    assert np.allclose(out.ways[n:], [0, 0, 1])
    assert np.allclose(out.firm[n:], MU * (on.edge_area[e] + on.edge_area[interior]) / 4 / expel.CLEAR)
    assert np.allclose(out.levels[n:], expel.CLEAR)
    assert np.allclose(x[:, 2], -0.00015)
    on.bare = np.zeros(len(closed), bool)
    other = expel._edge_contacts(on, P, regular, found, closed, MU, {(0, 1)})
    assert other is regular


def test_a_fold_and_its_edge_contact_use_the_same_potential():
    on, P, closed, found = data()
    late = on.all_bare()
    regular = expel.places(on, P, late, closed, MU)
    out = expel.places(on, P, late, closed, MU, found=found)
    assert len(out.pairs) > len(regular.pairs)
    E, g, H = out.pressed(P)
    assert E > 0 and np.allclose(g.sum(1), 0)
    assert np.allclose(H, np.swapaxes(H, 1, 2))
    assert np.allclose(out.shares[:, :3].sum(1), 1)
    d = np.random.default_rng(42).normal(size=P.shape)
    d[on.rigid > 0] = 0
    e = 1e-8
    forward = out.pressed(P + e * d, False)
    backward = out.pressed(P - e * d, False)
    slope = (forward[0] - backward[0]) / (2 * e)
    direction = d[out.pairs]
    assert np.isclose(slope, np.einsum("nki,nki->", g, direction), rtol=1e-6)
    bend = (forward[1] - backward[1]) / (2 * e)
    assert np.allclose(bend.reshape(-1, 12), np.einsum("nij,nj->ni", H, direction.reshape(-1, 12)), atol=1e-6)
    away = P.copy()
    away[on.rigid == 0, 2] += expel.STEP
    assert not out.pressed(away)[1].any()


def test_a_nearly_parallel_bone_edge_uses_the_contact_mollifier():
    on, P, closed, _ = data()
    theta = np.deg2rad(89.0)
    c, s = np.cos(theta), np.sin(theta)
    P[on.rigid > 0, :2] = P[on.rigid > 0, :2] @ np.array([[c, s], [-s, c]])
    system = object.__new__(equilibrium.System)
    system.yields, system.tight = np.zeros(len(P), bool), (None, None)
    system.on = on
    on.bare = on.rigid[on.faces[:, 0]] > 0
    system.uncover(closed, P)
    late = on.all_bare()
    before = expel.places(on, P, late, closed, MU)
    out = expel.places(on, P, late, closed, MU, found=system.met)
    n = len(before.pairs)
    x = np.einsum("ni,nij->nj", out.shares[n:, :3], P[out.pairs[n:, :3]])
    middle = np.flatnonzero(np.abs(x[:, 0]) < 1e-8)
    assert len(middle) == 1
    e = np.flatnonzero((on.edges == [0, 1]).all(1))[0]
    A = P[on.edges]
    top = np.flatnonzero((A[:, :, 2] == 0.0).all(1) & np.isclose(np.linalg.norm(A.mean(1), axis=1), 0))[0]
    q = c**2 / touch.PARALLEL
    area = (on.edge_area[e] + on.edge_area[top]) / 4
    assert 0 < q < 1
    assert np.isclose(out.firm[n + middle[0]], MU * area * q * (2 - q) / expel.CLEAR)
