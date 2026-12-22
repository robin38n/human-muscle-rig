"""The eyes (eyes.py) at the sizes catalog/sheets.yaml gives, behind the lids of the source."""

import numpy as np
import pytest

from pipeline import bp3d, eyes, geometry, meshops, voxel
from pipeline.paths import build_of

from .shapes import needs_source


def _off_axis(V):
    return np.hypot(*(V - eyes.spec()["front"])[:, :2].T)


def test_the_eye_is_closed_and_as_large_as_given():
    own, made = eyes.spec(), eyes.meshes()
    for sid, (V, F) in made.items():
        assert meshops.edge_stats(F) == (0, 0) and meshops.volume(V, F) > 0, sid
    V = made["eyeball"][0]
    wide, tall, long = np.ptp(V, axis=0) * 1000
    assert wide == pytest.approx(tall) and wide == pytest.approx(own["length"], abs=0.5)
    assert wide < long < wide + 1.5  # the cornea stands out by a little more than a millimetre
    assert np.allclose(V[V[:, 2].argmax()], own["front"])


def test_globe_and_cornea_are_balls_that_meet_at_the_rim_of_the_cornea():
    own, eye = eyes.spec(), eyes.shape()
    (globe, radius), (cornea, bend), rim = eye["globe"], eye["cornea"], eye["limbus"]
    V = eyes.meshes()["eyeball"][0]
    on_cornea = (V[:, 2] > globe[2]) & (_off_axis(V) < rim + 1e-9)
    assert np.allclose(np.linalg.norm(V[on_cornea] - cornea, axis=1), bend)
    assert np.allclose(np.linalg.norm(V[~on_cornea] - globe, axis=1), radius)
    assert 2000 * rim == own["cornea"] and 1000 * bend == own["curvature"]
    assert eyes.surface(np.array([rim - 1e-9]))[0] == pytest.approx(eyes.surface(np.array([rim + 1e-9]))[0], abs=1e-7)


def test_iris_and_pupil_lie_on_the_front_of_the_eye_one_within_the_other():
    own, made = eyes.spec(), eyes.meshes()
    for sid, inner, outer in (("iris", own["pupil"], own["cornea"]), ("pupil", 0, own["pupil"])):
        V = made[sid][0]
        r = _off_axis(V)
        assert 2000 * r.min() == pytest.approx(inner, abs=1e-6) and 2000 * r.max() == pytest.approx(outer), sid
        assert np.allclose(np.abs(V[:, 2] - eyes.surface(r)), eyes.LIFT), sid


def test_what_lies_on_the_source_s_globe_is_drawn_in_to_this_one():
    own, (globe, radius) = eyes.spec(), eyes.shape()["globe"]
    centre, size = own["source_centre"], own["source_radius"] / 1000
    way = np.random.default_rng(0).normal(size=(200, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    drawn = lambda off: eyes.drawn_in(centre + way * (size + off))  # noqa: E731
    assert np.allclose(np.linalg.norm(drawn(0) - globe, axis=1), radius)
    assert np.allclose(drawn(eyes.FAR), centre + way * (size + eyes.FAR))
    steps = np.stack([np.linalg.norm(drawn(off) - globe, axis=1) for off in np.linspace(0, 1.2 * eyes.FAR, 60)])
    assert (np.diff(steps, axis=0) > 0).all()  # what lies further out stays further out: no fold


@needs_source
def test_the_lids_leave_the_pupil_free_and_cover_the_upper_rim_of_the_cornea():
    front, radius = eyes.spec()["front"], eyes.shape()["globe"][1]
    V, F = bp3d.load(*geometry.SKIN)
    here = (np.abs(V - front) < [0.004, 0.02, 0.02]).all(axis=1)[F].any(axis=1)
    g = voxel.Grid.around(front - [0.001, 0.012, 0.02], front + [0.001, 0.012, 0.008], 0.00025, pad=0)
    wall = voxel.surface(V, F[here], g).any(axis=0)  # as seen from the side, over the breadth of the pupil's middle
    face = np.where(wall, g.centers(2), -np.inf).max(axis=1)
    y = g.centers(1) - front[1]
    seen = y[(face < eyes.surface(np.minimum(np.abs(y), radius))) & (np.abs(y) < radius)] * 1000
    over, under = seen.max(), -seen.min()
    assert np.allclose(np.diff(seen), 0.25)  # one opening
    assert eyes.spec()["pupil"] / 2 < over < eyes.spec()["cornea"] / 2 - 0.5  # measured: 3.7 mm (sheets.yaml, RAN)
    assert under == pytest.approx(5.6, abs=0.5)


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


@pytest.mark.xfail(strict=True, reason="drawn in under the skin, the plates of the lids enter the eye")
@built
def test_the_plates_of_the_lids_lie_over_the_eye():
    ((_, V, F),) = geometry.load_meshes(build_of("male"))["tarsal_plates"]
    middle, area, balls = V[F].mean(axis=1), meshops.face_areas(V, F), map(eyes.shape().get, ("globe", "cornea"))
    off = np.min([np.linalg.norm(middle - centre, axis=1) - radius for centre, radius in balls], axis=0)
    assert area[off < -0.0003].sum() < 0.02 * area.sum()
