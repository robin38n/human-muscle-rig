"""The eyes (eyes.py) at the sizes catalog/sheets.yaml gives, and what lies round them."""

import numpy as np
import pytest

from pipeline import eyes, geometry, meshops
from pipeline.paths import build_of


def _off_axis(V):
    return np.hypot(*(V - eyes.spec()["front"])[:, :2].T)


def test_the_eye_is_closed_and_as_large_as_given():
    own, made = eyes.spec(), eyes.meshes()
    for sid, (V, F) in made.items():
        assert meshops.edge_stats(F) == (0, 0) and meshops.volume(V, F) > 0, sid
    V = made["eyeball"][0]
    assert np.ptp(V, axis=0) * 1000 == pytest.approx([own["width"], own["width"], own["length"]])
    assert np.allclose(V[V[:, 2].argmax()], own["front"])


def test_globe_and_cornea_meet_at_the_rim_of_the_cornea():
    own, eye = eyes.spec(), eyes.shape()
    (globe, half), (cornea, bend), rim = eye["globe"], eye["cornea"], eye["limbus"]
    V = eyes.meshes()["eyeball"][0]
    on_cornea = (V[:, 2] > globe[2]) & (_off_axis(V) < rim + 1e-9)
    assert np.allclose(np.linalg.norm(V[on_cornea] - cornea, axis=1), bend)
    assert np.allclose(np.linalg.norm((V[~on_cornea] - globe) / half, axis=1), 1)
    assert 2000 * rim == own["cornea"] and 1000 * bend == own["curvature"]
    assert eyes.surface(np.array([rim - 1e-9]))[0] == pytest.approx(eyes.surface(np.array([rim + 1e-9]))[0], abs=1e-7)


def test_the_distance_to_the_eye_is_that_to_its_nearest_place():
    V, F = eyes.meshes()["eyeball"]
    for off in (0.0, 0.001, 0.003):
        out = eyes.out_of(V, off)
        assert np.allclose(eyes.distance(out.T), off, atol=0.03 * off + 1e-6)
        if off:  # moved no further than it had to
            assert np.linalg.norm(out - V, axis=1).max() < 1.1 * off
    inside = eyes.shape()["globe"][0] + np.array([[0.001, 0.0, 0.0], [0.0, 0.011, 0.002], [-0.004, 0.0, 0.0105]])
    assert (eyes.distance(inside.T) < 0).all() and np.allclose(eyes.distance(eyes.out_of(inside).T), 0, atol=1e-5)


def test_iris_and_pupil_lie_on_the_front_of_the_eye_one_within_the_other():
    own, made = eyes.spec(), eyes.meshes()
    for sid, inner, outer in (("iris", own["pupil"], own["cornea"]), ("pupil", 0, own["pupil"])):
        V = made[sid][0]
        r = _off_axis(V)
        assert 2000 * r.min() == pytest.approx(inner, abs=1e-6) and 2000 * r.max() == pytest.approx(outer), sid
        assert np.allclose(np.abs(V[:, 2] - eyes.surface(r)), eyes.LIFT), sid


def test_what_lies_on_the_source_s_globe_is_drawn_in_to_this_one():
    own, (globe, half) = eyes.spec(), eyes.shape()["globe"]
    centre, size = own["source_centre"], own["source_radius"] / 1000
    way = np.random.default_rng(0).normal(size=(200, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    drawn = lambda off: eyes.drawn_in(centre + way * (size + off))  # noqa: E731
    assert np.allclose(np.linalg.norm((drawn(0) - globe) / half, axis=1), 1)
    assert np.allclose(drawn(eyes.FAR), centre + way * (size + eyes.FAR))
    steps = np.stack([drawn(off) for off in np.linspace(0, 1.2 * eyes.FAR, 60)])
    ahead = np.einsum("knj,nj->kn", np.diff(steps, axis=0), way)
    assert (ahead > 0).all()  # what lies further out stays further out: no fold


built = pytest.mark.skipif(not (build_of("male") / "meshes.npz").exists(), reason="build the geometry first")


@built
def test_both_eyes_are_built_as_mirror_images():
    meshes = geometry.load_meshes(build_of("male"))
    for sid in ("iris", "pupil"):
        ((_, V, F),) = meshes[sid]
        assert len(np.unique(meshops.components(F, len(V)))) == 2, sid
        there = {tuple(p) for p in np.round(V * [-1, 1, 1], 6)}
        assert there == {tuple(p) for p in np.round(V, 6)}, sid
    ((_, V, _),) = meshes["eyeball"]
    assert V[:, 0].max() < 0  # the left one is its mirror image in the model


@built
@pytest.mark.parametrize("sid", ["tarsal_plates", "orbicularis_oculi", "extraocular_muscles"])
def test_nothing_of_the_lids_and_the_muscles_of_the_eye_lies_within_it(sid):
    ((_, V, F),) = geometry.load_meshes(build_of("male"))[sid]
    assert eyes.distance(V.T).min() > -0.00015  # the eye's mesh has flat faces a tenth of a millimetre deep
    middle, area = V[F].mean(axis=1), meshops.face_areas(V, F)
    assert area[eyes.distance(middle.T) < -0.0005].sum() < 0.02 * area.sum()
