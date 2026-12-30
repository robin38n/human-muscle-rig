from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import carry, native, pose, props, shapes, tiles
from tests.shapes import chain_skeleton

BOX = props.Prop("box", "box", (0.1, 0.3, 0.0), size=(0.5, 0.6, 0.4))
BAR = props.Prop("bar", "cylinder", (0.0, 0.9, 0.0), axis="x", radius=0.02, length=1.0)
SOLIDS = {props.FLOOR: None, "box": BOX, "bar": BAR}


def layer(n, seed=0):
    sk, rng = chain_skeleton(6, 0.2), np.random.default_rng(seed)
    joints = np.array([rng.choice(len(sk.names), 3, replace=False) for _ in range(n)])
    weights = rng.dirichlet((4, 1, 0.3), n) * (rng.random((n, 3)) > [0, 0.3, 0.3])
    V = sk.positions[joints[:, 0]] + rng.normal(size=(n, 3)) * 0.06
    return sk, V, joints.astype(np.uint16), weights / weights.sum(axis=1, keepdims=True)


@pytest.fixture(scope="module")
def figure():
    sk, V, joints, weights = layer(5000)
    skin, names = pose.Skinned(sk, V, joints, weights), sk.names
    made = carry.Figure.__new__(carry.Figure)
    made.sk, made.skin, made.tiles = sk, skin, (tiles.skin(V, joints, weights),) * 2
    made.mass = SimpleNamespace(centre=lambda world: world[:, :3, 3].mean(axis=0))
    rng = np.random.default_rng(1)
    q = np.array(
        [pose.quat(axis / np.linalg.norm(axis), rng.uniform(-40, 40)) for axis in rng.normal(size=(len(names), 3))]
    )
    world = pose.world_matrices(sk, q, (0.0, 0.1, 0.0))
    return made, world, skin.posed(pose.skin_matrices(sk, world))


def test_every_point_lies_in_one_tile_and_within_its_bounds():
    _, V, joints, weights = layer(3000)
    laid = tiles.skin(V, joints, weights).arrays
    assert sorted(laid["vertex"]) == list(range(len(V)))
    assert (laid["vertex"][laid["place"]] == np.arange(len(V))).all()
    assert (laid["points"] == V[laid["vertex"]]).all()
    small, wide = laid["first_point"], laid["first_point"][laid["first_tile"]]
    begins, ends = np.r_[small[:-1], wide[:-1]], np.r_[small[1:], wide[1:]]
    assert np.diff(small).min() > 0 and np.diff(small).max() <= 32 and np.diff(wide).max() <= 512
    for k, (begin, end) in enumerate(zip(begins, ends)):
        off = np.linalg.norm(laid["points"][begin:end] - laid["middle"][k], axis=1)
        assert off.max() <= laid["radius"][k] * (1 + 1e-12)
        held = laid["joints"][begin:end][laid["weights"][begin:end] > 0]
        assert set(laid["bones"][slice(*laid["first_bone"][k : k + 2])]) == set(held)
        assert len(set(laid["lead"][begin:end])) == 1


def test_what_is_near_a_prop_is_what_a_look_at_every_point_finds(figure):
    him, world, P = figure
    near, watched = him.touched(world, SOLIDS)
    lead = him.skin.joints[np.arange(len(P)), np.argmax(him.skin.weights, axis=1)]
    for on, prop in SOLIDS.items():
        off = shapes.distances(prop, P)
        ids, mine = near[on]
        assert ids.tolist() == np.flatnonzero(off < 0.015).tolist() and len(ids)
        assert mine == pytest.approx(off[ids], abs=1e-12)
        few = []
        for joint in np.unique(lead[ids]):
            own, got = ids[lead[ids] == joint], []
            for v in own[np.argsort(off[own], kind="stable")]:
                if len(got) < carry.WATCHED and all(np.linalg.norm(P[v] - P[w]) > 0.02 for w in got):
                    got.append(v)
            few += got
        assert watched[on][0].tolist() == few
        assert watched[on][1] == pytest.approx(P[few], abs=1e-12)


def test_a_figure_stands_as_far_within_its_support_as_every_point_that_bears_says(figure):
    him, world, P = figure
    solids = {on: SOLIDS[on] for on in (props.FLOOR, "box")}
    on_top = [(np.abs(P[:, 1]) < 0.01) & (P[:, 1] > -0.01), np.abs(shapes.distances(BOX, P)) < 0.01]
    on_top[1] &= P[:, 1] > BOX.at[1] + BOX.half[1] - 0.01
    at, inside, out = him.stood(world, solids)
    expected, way = shapes.within(P[on_top[0] | on_top[1]][:, [0, 2]], at)
    assert inside == pytest.approx(expected, abs=1e-12) and out == pytest.approx(way, abs=1e-9)
    assert him.stood(world + np.array([0, 9, 0, 0])[:, None] * np.array([0, 0, 0, 1]), solids) is None


def test_the_same_skin_is_laid_out_in_the_same_bytes():
    _, V, joints, weights = layer(2000)
    one, other = (tiles.skin(V, joints, weights).arrays for _ in range(2))
    assert all(one[name].tobytes() == other[name].tobytes() for name in one)
    assert native.compiled("tiled", "laid")
