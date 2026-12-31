from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import forms, meshops
from pipeline.tissue import anatomy, cage, equilibrium, measure, refine, region, touch

from .test_tissue_equilibrium import box


def test_cut_uses_only_long_edges_between_distinct_attachments():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    F = np.array([[0, 1, 2], [1, 3, 2]])
    ends = {"from": {"radius": [0, 1]}, "to": {"ulna": [2], "soft": [3]}}
    held = refine.pins(len(V), ends, ["radius", "ulna"])
    np.testing.assert_array_equal(held, [0, 0, 1, -1])
    for step, count in [(2.0, 0), (1.25, 1), (1.0, 4)]:
        X, G, split = refine.cut(V, F, held, step)
        assert len(split) == count
        np.testing.assert_array_equal(X[: len(V)], V)
        np.testing.assert_array_equal(X[len(V) :], V[split].mean(1))
        assert np.all(held[split[:, 0]] != held[split[:, 1]])
        assert np.all(meshops.face_areas(X, G) > 0)
        np.testing.assert_allclose(meshops.face_areas(X, G).sum(), 1)
        assert (np.cross(X[G[:, 1]] - X[G[:, 0]], X[G[:, 2]] - X[G[:, 0]])[:, 2] > 0).all()


def test_edges_leaving_an_attachment_are_cut_again_without_moving_the_end():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    F = np.array([[0, 1, 2], [1, 3, 2]])
    pin = np.array([3, -1, -1, -1])
    X, G, split = refine.finer(V, F, pin, 0.5)
    assert split.max() >= len(V)
    np.testing.assert_array_equal(forms.extended(V, split), X)
    np.testing.assert_allclose(meshops.face_areas(X, G).sum(), 1)
    assert (np.cross(X[G[:, 1]] - X[G[:, 0]], X[G[:, 2]] - X[G[:, 0]])[:, 2] > 0).all()
    near = X[G[(G == 0).any(1)]]
    assert np.linalg.norm(near, axis=2).max() <= 0.25
    tags = np.full((len(V), touch.TIES), -1)
    tags[0, 0] = 3
    for part in meshops.generations(len(V), split):
        tags = refine.links(tags, part)
    assert (tags[len(V) :, 0] == 3).all()


def test_extra_points_keep_their_soft_links_without_dropping_an_excess_link():
    links = np.full((3, touch.TIES), -1)
    links[0, :3], links[1, :2] = [4, 1, 7], [3, 4]
    split = np.array([[0, 1], [1, 2]])
    made = refine.links(links, split)
    np.testing.assert_array_equal(made[:3], links)
    np.testing.assert_array_equal(made[3, :5], [1, 3, 4, 7, -1])
    np.testing.assert_array_equal(made[4, :3], [3, 4, -1])
    links[0] = 100 + np.arange(touch.TIES)
    with pytest.raises(ValueError, match="too many bodies"):
        refine.links(links, split)


def test_refining_preserves_the_original_spring_area_and_rim():
    V, F = box([0, 0, 0], [0.03, 0.03, 0.075], (4, 4, 4))
    held = np.where(V[:, 2] == 0, 0, -1)
    faces = touch.Surfaces.of(
        V, F, np.zeros(len(V), int), np.zeros(len(V), bool), np.full((len(V), 1), -1), np.full(len(V), region.REACH)
    )
    core, area = equilibrium.attachments(faces, held)
    assert core.sum() == 9
    assert np.all(area > 0)
    X, G, split = refine.cut(V, F, held, 0.01)
    assert len(split) > 0
    anchors = np.r_[held, np.full(len(split), -1)]
    s = equilibrium.thin("s", X, G, 0.001, 1000, anchors)
    bone = equilibrium.Bone("wall", *box([0, 0, -0.05], [0.03, 0.03, -0.01], (1, 1, 1)))
    sys = equilibrium.System([s], [bone], region.MU, region.REACH, anchors=(core, area))
    assert np.array_equal(sys.bonds[:, 0], np.flatnonzero(held >= 0))
    assert np.allclose(sys.firm[:, 0, 0], area * equilibrium.BOND * equilibrium.RIM)
    assert np.array_equal(cage.around(X, F, 0.01).nodes.shape, (len(X), 4))


def test_cutting_a_narrow_triangle_measures_the_new_gap_before_contact():
    V = np.array([[0, 0, 0], [0.01, 0, 0], [0.005, 0.00015, 0]])
    X, G, split = refine.cut(V, np.array([[0, 1, 2]]), np.array([0, -1, -1]), 0.006)
    tissue = equilibrium.thin("s", X, G, 0.001, 1000, tied=np.full((len(X), touch.TIES), -1))
    s = equilibrium.System([tissue], [], region.MU, region.REACH)
    stress = equilibrium.CONTACT * s.stress
    assert len(touch.contacts(s.on, s.rest, stress, False)[0]) == 2
    refine.release(s, {"s": split}, region.REACH)
    altitude = 0.005 * V[2, 1] / np.linalg.norm(V[2])
    np.testing.assert_allclose(s.on.reach, 0.45 * altitude)
    assert not len(touch.contacts(s.on, s.rest, stress, False)[0])
    closer = s.rest.copy()
    closer[2, 1] = altitude / 4
    assert len(touch.contacts(s.on, closer, stress, False)[0]) == 2


def test_a_free_new_point_only_keeps_bone_links_blocked_at_rest():
    V = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0]])
    V = np.vstack([V, V + [2.0, 0, 0]])
    F = np.array([[0, 1, 2], [3, 4, 5]])
    X, G, split = refine.cut(V, F, np.tile([0, -1, -1], 2), 1.0)
    tied = np.full((6, touch.TIES), -1)
    tied[[0, 3], 0] = 1
    s = equilibrium.thin("s", X, G, 0.001, 1000, tied=refine.links(tied, split))
    wall = equilibrium.Bone("wall", *box([0.45, -0.05, -0.05], [0.55, 0.05, 0.05], (1, 1, 1)))
    sys = equilibrium.System([s], [wall], region.MU, region.REACH)
    refine.release(sys, {"s": split}, region.REACH)
    assert np.array_equal(sys.on.tied[: len(X)], s.tied)
    assert (sys.on.tied[[0, 3], 0] == 1).all()
    assert np.array_equal(sys.on.tied[6:10, 0], np.where(X[6:, 0] < 2, 1, -1))
    sys.begin()
    assert np.array_equal(sys.on.tied[: len(X)], s.tied)
    assert not len(measure.crossings(sys.on, sys.rest))


def test_the_arm_and_shoulder_divide_the_same_surface(monkeypatch):
    V, F = box([0, 0, 0], [0.03, 0.03, 0.075], (2, 2, 2))
    names = ["muscle"]
    ends = {"muscle": {"from": {"radius": [0, 1]}, "to": {"scapula": [5, 8]}}}
    half = SimpleNamespace(parts=lambda n: [n], soft={"muscle": (V, F)})
    spec = dict(soft=names, bones=["radius", "scapula"], side=0.01, turns=[], fit=[], pilot=[], held=[])
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": spec}})
    monkeypatch.setattr(region, "fixed", lambda *a: (ends, {}))
    arm = region._divisions("arm", half, half, names, spec["bones"], ends)
    other = region._divisions("arm", half, half, names, ["scapula"], {})
    assert len(arm["muscle"][2])
    for a, b in zip(arm["muscle"], other["muscle"]):
        np.testing.assert_array_equal(a, b)


def test_the_free_side_of_an_attachment_can_touch_the_bone_again():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]], dtype=float)
    F = np.array([[0, 1, 2], [3, 4, 5]])
    tied = np.full((len(V), touch.TIES), -1)
    tied[:, 0] = 1
    bound = np.array([-1, -1, -1, 0, -1, -1])
    tissue = equilibrium.thin("s", V, F, 0.001, 1000, bound, tied)
    X, G = box([-0.1, -0.1, -0.1], [0.1, 0.1, 0.1], (1, 1, 1))
    links = np.full((len(X), touch.TIES), -1)
    links[:, 1] = 0
    wall = equilibrium.Bone("wall", X, G, links)
    sys = equilibrium.System([tissue], [wall], region.MU, region.REACH)
    bonds, firm = sys.bonds.copy(), sys.firm.copy()
    refine.sliding(sys, {"wall": ["s"]}, region.REACH)
    assert np.array_equal(bonds, sys.bonds) and np.array_equal(firm, sys.firm)
    np.testing.assert_array_equal(tissue.tied[:, 0], [1, -1, -1, 1, -1, -1])
    assert (wall.tied < 0).all()
    np.testing.assert_array_equal(sys.on.tied, sys._tied)
    assert not len(measure.crossings(sys.on, sys.rest))
    moved = sys.rest.copy()
    moved[4] = [0.02, 0.01, 0.03]
    assert len(measure.crossings(sys.on, moved))


def test_a_bone_only_keeps_its_own_exceptions_where_the_surfaces_already_cross():
    V = np.array([[-0.2, -0.2, 0.03], [0.35, -0.2, 0.03], [0, 0.35, 0.03]])
    tissue = equilibrium.thin("s", V, np.array([[0, 1, 2]]), 0.001, 1000)
    X, G = box([-0.1, -0.1, -0.1], [0.1, 0.1, 0.1], (1, 1, 1))
    links = np.full((len(X), touch.TIES), -1)
    links[X[:, 2] > 0, 1] = 0
    wall = equilibrium.Bone("wall", X, G, links)
    sys = equilibrium.System([tissue], [wall], region.MU, region.REACH)
    original = sys.on.tied.copy()
    assert not len(measure.crossings(sys.on, sys.rest))
    refine.sliding(sys, {"wall": ["s"]}, region.REACH)
    assert (sys.on.tied[: len(V)] < 0).all()
    assert (wall.tied == 0).any()
    assert ((sys.on.tied == original) | (sys.on.tied == -1)).all()
    assert not len(measure.crossings(sys.on, sys.rest))
