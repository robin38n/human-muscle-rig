import numpy as np
import pytest

from pipeline.tissue import anatomy, apart, measure, rest, touch

from .test_tissue_equilibrium import box


def _on(*meshes, rigid=(), tied=None):
    V = np.concatenate([V for V, _ in meshes])
    starts = np.cumsum([0, *(len(V) for V, _ in meshes)])
    F = np.concatenate([F + s for (_, F), s in zip(meshes, starts)])
    body = np.repeat(np.arange(len(meshes)), np.diff(starts))
    bond = np.full((len(V), 1), -1) if tied is None else tied(V, body)
    return V, touch.Surfaces.of(V, F, body, np.isin(body, rigid), bond, np.full(len(V), 3e-4))


BLOCKS = box([0, 0, 0], [0.04, 0.04, 0.02], (5, 5, 3)), box([0.0011, 0.0007, 0.019], [0.0391, 0.0407, 0.04], (6, 4, 3))


@pytest.mark.parametrize("kind", [touch.FACE, touch.EDGE])
def test_the_shares_of_the_nearest_places_make_the_way_between_them(kind):
    x = np.random.default_rng(3).uniform(-1, 1, (500, 4, 3))
    share = touch.foot(kind, x)
    way = np.einsum("nk,nki->ni", share, x)
    assert np.allclose(np.linalg.norm(way, axis=1), touch.distance(kind, x), atol=1e-9)
    assert np.allclose(share.sum(1), 0) and (np.abs(share) <= 1 + 1e-9).all()


def test_volume_crossings_and_depth_of_two_blocks_that_overlap_by_a_millimetre(monkeypatch):
    V, on = _on(*BLOCKS)
    assert measure.volumes(on, V, 2) == pytest.approx([3.2e-5, 0.038 * 0.04 * 0.021], rel=1e-9)
    found = measure.crossings(on, V)
    assert set(measure.between(on, found)) == {(0, 1)} and len(found) > 10
    assert max(measure.depths(on, V, found).values()) == pytest.approx(0.001, rel=0.02)
    apart_ = V + np.where(on.body[:, None] == 1, [0, 0, 0.002], 0)
    assert not len(measure.crossings(on, apart_)) and not measure.depths(on, apart_, measure.crossings(on, apart_))
    inner = np.array([[0.02, 0.02, 0.01], [0.02, 0.02, 0.05]])
    faces = on.faces[on.body[on.faces[:, 0]] == 0]
    assert np.allclose(measure.winding(inner, V, faces), [1, 0], atol=1e-9)
    some = np.random.default_rng(1).uniform(-0.01, 0.05, (300, 3))
    found = measure.winding(some, V, faces[3:])
    monkeypatch.setattr(touch, "_kernel", lambda name: None)
    assert np.allclose(found, measure.winding(some, V, faces[3:]), atol=1e-8) and np.ptp(found) > 0.9


def test_the_same_edges_cross_the_same_faces_when_the_coordinates_are_columns(monkeypatch):
    V, on = _on(*BLOCKS, rigid=(0,))
    P = np.asfortranarray(V)
    found = measure.crossings(on, P)
    assert len(found) > 10
    monkeypatch.setattr(touch, "_kernel", lambda name: None)
    np.testing.assert_array_equal(found, measure.crossings(on, V))


def test_neighbours_that_overlap_come_apart_by_as_little_as_it_takes():
    V, on = _on(*BLOCKS)
    made = apart.separate(V, on)
    assert made.before > 10 and not made.left and made.nearest >= 0.8 * apart.GAP
    moved = np.linalg.norm(made.V - V, axis=1)
    assert moved.max() < 0.0012
    assert np.allclose(measure.volumes(on, made.V, 2), measure.volumes(on, V, 2), rtol=0.05)


def test_a_wall_that_moves_away_from_a_muscle_still_sees_the_next_one(monkeypatch):
    from types import SimpleNamespace

    skin, near = BLOCKS
    away = np.array([0, 0, -0.02 - rest.WAY - apart.LOOK / 2])
    next_to = skin[0] + away, skin[1]
    far = skin[0] + [1, 0, 0], skin[1]
    half = SimpleNamespace(soft=dict(wall=skin, first=near, second=next_to, last=far))
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": {"beside": ["wall"]}}})
    V, on = _on(skin, near, next_to, far, rigid=(1, 2, 3))
    separate = apart.separate
    expected = separate(V, on, most=rest.WAY).V[: len(skin[0])]

    def checked(V, on, most):
        assert on.body.max() == 2
        return separate(V, on, most=most)

    monkeypatch.setattr(apart, "separate", checked)
    found = {name: half.soft[name][0] for name in ("first", "second", "last")}
    actual = rest._beside(half, found, lambda *_: None)
    np.testing.assert_array_equal(actual["wall"], expected)


def test_a_bone_stays_and_what_is_joined_is_left_as_it_is():
    V, on = _on(*BLOCKS, rigid=(0,))
    made = apart.separate(V, on)
    assert np.array_equal(made.V[on.body == 0], V[on.body == 0]) and not made.left
    V, on = _on(*BLOCKS, tied=lambda V, body: np.where(body == 0, 1, 0)[:, None])
    made = apart.separate(V, on)
    assert made.before == 0 and np.array_equal(made.V, V)


def test_grazing_a_triangle_and_cutting_its_edge_agree_with_the_plane_test(monkeypatch):
    x = np.random.default_rng(59).uniform(-1, 1, (1000, 5, 3))
    x[:8, 2:] = np.eye(3) * [1, 1, 0]
    x[:8, 0] = [0.25, 0.25, -1]
    x[:8, 1] = [0.25, 0.25, 1]
    x[1, :, 2] = 0
    x[2, :2, 0] = 0
    x[3, :2, :2] = 0
    x[4, :2, :2] = 0.5
    x[5, 1, 2] = 0
    x[6:8, 1, 0] -= 0.5
    x[6:8, :2, 2] *= measure.PLANE * np.array([[0.125], [0.375]])
    edges, faces = (np.ascontiguousarray(part) for part in np.split(np.arange(x.size // 3).reshape(-1, 5), [2], axis=1))
    pairs = np.repeat(np.arange(len(x))[:, None], 2, axis=1)
    P = x.reshape(-1, 3)
    found = measure._cuts(P, edges, faces, pairs)
    assert found[found[:, 0] < 8, 0].tolist() == [0, 2, 3, 4, 5, 7]
    monkeypatch.setattr(touch, "_kernel", lambda name: None)
    np.testing.assert_array_equal(found, measure._cuts(P, edges, faces, pairs))


@pytest.mark.parametrize("rigid", [(), (0,), (1,), (0, 1)])
def test_only_the_normals_of_the_moving_surfaces_have_to_be_found_again(rigid):
    X, on = _on(*BLOCKS, rigid=rigid)
    sides = np.column_stack(
        [np.searchsorted(on.key(on.edges), on.key(on.faces[:, side])) for side in ([0, 1], [1, 2], [2, 0])]
    )
    normals = apart._moving_normals(on, X, sides)
    rng = np.random.default_rng(42)
    for _ in range(3):
        P = X + (on.rigid == 0)[:, None] * rng.normal(size=X.shape) * 0.0001
        for found, expected in zip(normals(P), apart._normals(P, on.faces, sides, len(on.edges))):
            np.testing.assert_array_equal(found, expected)
