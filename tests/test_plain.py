"""The head without a face (pipeline/plain.py)."""

import pickle

import numpy as np
import pytest

from pipeline import catalog, meshops, plain
from pipeline.paths import BODIES, build_of


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    """(the plain head, the cover, the model beneath) of a body."""
    paths = [build_of(request.param) / name for name in ("head.pkl", "cover.pkl", "model.pkl")]
    if not all(path.exists() for path in paths):
        pytest.skip(f"build the {request.param} cover first")
    return [pickle.loads(path.read_bytes()) for path in paths]


def test_it_stands_for_the_face_and_leaves_the_neck(built):
    _, cover, m = built
    gone = [i.id for i in m.instances + cover.instances if i.structure.id in catalog.of_a_face()]
    face = {"frontalis_r", "masseter_l", "eyeball_r", "auricle_r", "lips", "skin_head", "subcutaneous_fat_head"}
    face |= {"scalp", "hair", "eyelashes"}  # it stands for anybody
    assert face <= set(gone)
    assert {"sternocleidomastoid_r", "skull", "mandible", "skin", "subcutaneous_fat_neck"}.isdisjoint(gone)


def test_its_form_is_closed_and_its_skin_open_along_the_neck_alone(built):
    head, _, _ = built
    assert list(head.layers) == list(plain.LAYERS)
    for layer in head.layers.values():
        V, F = layer.V.astype(np.float64), layer.F.astype(np.int64)
        assert np.allclose(np.linalg.norm(layer.N, axis=1), 1, atol=1e-5)
        assert np.allclose(layer.weights.sum(axis=1), 1, atol=1e-5)
        assert (meshops.face_areas(V, F) > 0).all()
        partner = plain.closed.mirror_map(V)
        assert np.allclose(layer.N[partner] * [-1, 1, 1], layer.N, atol=1e-3)
    form, skin = head.layers.values()
    assert meshops.edge_stats(form.F.astype(np.int64)) == (0, 0)
    rim = meshops.rim(skin.F.astype(np.int64), len(skin.V))
    assert np.ptp(skin.V[rim, 1]) < 5e-4 and skin.V[:, 1].min() == skin.V[rim, 1].min()


def _gains(layer, morph):
    """What a morph adds to every point of a layer."""
    out = np.zeros_like(layer.V)
    out[morph.points] = morph.moves
    return out


def test_its_skin_runs_on_into_the_neck_s(built):
    head, cover, m = built
    skin, plain_skin = cover.layers["skin"], head.layers["head_skin"]
    neck = skin.F[skin.cell[skin.F[:, 0]] == next(i.cell for i in cover.instances if i.id == "skin")].astype(np.int64)
    same = np.unique(skin.V, axis=0, return_inverse=True)[1].reshape(-1)
    border = np.unique(meshops.rim(same[neck], same.max() + 1))
    at = np.array([np.flatnonzero(same == s)[0] for s in border])
    at = at[np.abs(skin.V[at, 1] - plain_skin.V[:, 1].min()) < 5e-4]
    rim = np.unique(meshops.rim(plain_skin.F.astype(np.int64), len(plain_skin.V)))
    assert len(rim) == len(at) > 40
    joints = len(m.skeleton.names)
    gains = [[_gains(la, morph) for morph in la.morphs] for la in (skin, plain_skin)]
    for k in rim:
        there = at[np.linalg.norm(skin.V[at] - plain_skin.V[k], axis=1).argmin()]
        assert all(np.allclose(a[there], b[k], atol=2e-5) for a, b in zip(*gains, strict=True))  # nor as an arm goes up
        assert np.linalg.norm(skin.V[there] - plain_skin.V[k]) < 1e-6
        weights = [np.bincount(la.joints[i], la.weights[i], joints) for la, i in ((skin, there), (plain_skin, k))]
        assert np.allclose(*weights, atol=1e-4)  # so no gap opens as the neck bends
        assert skin.N[there] @ plain_skin.N[k] > 0.97


def test_it_has_no_face(built):
    """Nothing of it stands out as a nose, lips, brows or ears do: it is nearly convex above the jaw."""
    head, _, _ = built
    from scipy.spatial import ConvexHull

    jaw = head.layers["head"].V[:, 1].min() + 0.045  # where the neck behind has passed into it
    for layer in head.layers.values():
        V, F = layer.V.astype(np.float64), layer.F.astype(np.int64)
        above = V[:, 1] > jaw
        V, F = meshops.compact(V, F[above[F].all(axis=1)])
        hull = ConvexHull(V).equations
        assert (V @ hull[:, :3].T + hull[:, 3]).max(axis=1).min() > -0.004  # no more than 4 mm under its own hull
