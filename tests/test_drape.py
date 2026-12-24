"""The skin's weights fitted over the range of motion (pipeline/drape.py)."""

from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import closed, drape, limits, meshops
from pipeline.paths import build_of

from .shapes import sphere


def test_the_nearest_weights_are_not_negative_and_sum_to_one():
    W = np.random.default_rng(1).normal(0.2, 0.6, (500, 7))
    near = drape._simplex(W)
    assert (near >= 0).all() and np.allclose(near.sum(axis=1), 1)
    already = np.random.default_rng(2).dirichlet(np.ones(7), 50)
    assert np.allclose(drape._simplex(already), already)
    # what is barred stays without weight
    barred = drape._simplex(np.where(np.arange(7) < 3, W, -1e3))
    assert (barred[:, 3:] == 0).all() and np.allclose(barred.sum(axis=1), 1)


def test_the_sheet_spans_every_edge_also_over_the_midline():
    V, F = meshops.symmetrize_x(*sphere(0.1))
    mirror = closed.mirror_map(V)
    sheet = drape._Sheet(V, F, mirror, np.ones(len(V), bool))
    assert (V[sheet.points, 0] <= 0).all()
    spans = np.stack([step @ V[sheet.points][:, c] for c, step in enumerate(sheet.steps)], axis=1)
    assert np.allclose(np.linalg.norm(spans, axis=1), sheet.length)
    # each edge once, on the right side or over the midline, and with it half of the area
    assert np.isclose((sheet.cost * np.maximum(sheet.length, 0.0015) ** 2).sum(), meshops.area(V, F) / 2, rtol=0.05)
    assert np.allclose(sheet.graph @ np.ones(len(sheet.points)), 0, atol=1e-6)


def test_the_poses_stay_within_the_joints_and_show_every_arm_with_other_legs():
    import pickle

    path = build_of("male") / "model.pkl"
    if not path.exists():
        pytest.skip("build the model first")
    skeleton = pickle.loads(path.read_bytes()).skeleton
    ranges = limits.load(skeleton)
    data, poses = drape.load(), drape.poses()
    assert len(poses) == data["times"] * len(data["arm"])
    for spec in poses:
        for target, angles in spec.items():
            for joint in skeleton.joints(target):
                for name, angle in angles.items():
                    lo, hi = ranges[joint][name]["limit"]
                    assert lo <= angle <= hi, (joint, name, angle)
    can = limits.Together(skeleton)
    for spec in (*poses, *data["unfolded"], *data["open"]):  # their arms, each that a body can take
        arm = {f"{joint}_r": spec[joint] for joint in ("upper_arm", "shoulder", "scapula") if joint in spec}
        assert not can.outside(arm), arm
    together = {(tuple(p["upper_arm"].values()), tuple(p["thigh"].values())) for p in poses}
    assert len(together) == len(poses)
    for name, angles in data["bent"].items():  # every bend comes, as often as the others
        joint, rotation = name.split(".")
        given = [spec[joint][rotation] for spec in poses]
        assert max(map(given.count, angles)) - min(map(given.count, angles)) <= 1, name


def test_a_point_out_of_line_takes_the_four_joints_that_bring_it_back():
    rng = np.random.default_rng(3)
    B, w = rng.normal(size=(4, 30)), np.array([0.5, 0.3, 0.2, 0.0])
    found, cost = drape._nearest_mix(B, w @ B)
    assert np.allclose(found, w, atol=1e-6) and cost < 1e-9
    found, _ = drape._nearest_mix(B, 1.5 * B[0] - 0.5 * B[1])  # beyond what a mix can reach
    assert (found >= 0).all() and np.isclose(found.sum(), 1) and found[0] > 0.9


def test_a_point_goes_back_to_what_it_lies_on_and_to_the_skin_laid_over_a_raised_arm():
    """In a pose without such a skin from what it stands off or sinks into, in one with it to that alone; and where that
    runs over a hollow the other poses leave it the room."""
    x, z = (a.ravel() for a in np.meshgrid(np.linspace(-0.06, 0.0, 31), np.linspace(-0.03, 0.03, 31)))
    ground = np.stack([x, np.zeros(len(x)), z], axis=1)
    layer = SimpleNamespace(V=ground, N=np.tile([0.0, 1.0, 0.0], (len(x), 1)), joints=np.zeros((len(x), 1), int))
    layer.weights = np.ones((len(x), 1))
    V = np.array([[-0.03, 0.004, 0.0], [-0.02, 0.004, 0.0], [-0.01, 0.004, 0.0]])

    def laid(points):  # 12 mm over the ground; it says nothing of the last point
        return points[:, 1] - 0.012, np.tile([0.0, 1.0, 0.0], (len(points), 1)), np.array([True, True, False])

    model = SimpleNamespace(layers={"muscles": layer})
    proud, face = np.array([0.0, 0.003, 0.0]), np.array([[0, 1, 2]])
    under = drape.Under(V, model, np.tile(np.eye(4), (2, 1, 1, 1)), (laid,), proud, face)
    depth, slack = (np.full(3, 0.004), np.full(3, 0.005)), drape.SLACK  # 4 mm at rest, but it is 5 thick
    high = np.array([0.012 + slack, 0.015 + slack, 0.005])  # the second lies 3 mm off the laid one

    to, much = under.pull(np.stack([V + [0, 0.02, 0]] * 2, axis=1), depth)
    assert np.allclose(to[:, 0, 1], high + drape.LOOSE, atol=1e-6) and np.allclose(much[:, 0], drape.LIFT)
    assert np.allclose(to[:, 1, 1], high + [0, 0, drape.LOOSE], atol=1e-6)
    assert np.allclose(much[:, 1], [drape.LAID, drape.LAID, drape.LIFT])
    to, much = under.pull(np.stack([V - [0, 0.003, 0]] * 2, axis=1), depth)
    assert np.allclose(to[:, 0, 1], drape.LEAST) and np.allclose(much[:, 0], drape.SINK)
    assert np.allclose(to[:, 1, 1], [0.012 - slack, 0.015 - slack, drape.LEAST], atol=1e-6)
    assert np.allclose(much[:, 1], [drape.LAID, drape.LAID, drape.SINK])

    for z, down in ((0.01, 0), (-0.01, drape.PLEAT)):  # a face that lies inside out goes under what is laid
        to, _ = under.pull(np.stack([V + [[0, 0.02, 0], [0, 0.02, z], [0, 0.02, 0]]] * 2, axis=1), depth)
        assert np.allclose(to[:2, 1, 1], high[:2] - down, atol=1e-6)
