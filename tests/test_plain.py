import pickle

import numpy as np
import pytest
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from pipeline import catalog, meshops, plain
from pipeline.paths import BODIES, build_of
from tests.shapes import sphere


@pytest.fixture(scope="module", params=BODIES)
def built(request):
    paths = [build_of(request.param) / name for name in ("head.pkl", "model.pkl")]
    if not all(path.exists() for path in paths):
        pytest.skip(f"build the {request.param} model first")
    return [pickle.loads(path.read_bytes()) for path in paths]


def test_what_lies_on_the_surface_is_spread_as_scipy_solves_it():
    V, F = sphere(radius=0.08, rings=10, segments=16)
    rng = np.random.default_rng(1)
    values, width = rng.random((len(V), 4)), rng.uniform(0.005, 0.03, len(V))
    i, j = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2).T
    rates = (width**2 / np.bincount(i))[i] / np.sum((V[i] - V[j]) ** 2, axis=1)
    graph = coo_matrix((rates, (i, j)), shape=(len(V), len(V))).tocsc()
    expected = spsolve(diags(1 + graph.sum(axis=1).A1, format="csc") - graph, values)
    assert np.allclose(plain._diffuse(V, F, values, width), expected, rtol=0, atol=1e-12)


def test_it_stands_for_the_face_and_leaves_the_neck(built):
    _, m = built
    gone = [i.id for i in m.instances if i.structure.id in catalog.of_a_face()]
    assert {"frontalis_r", "masseter_l", "eyeball_r", "auricle_r"} <= set(gone)
    assert {"sternocleidomastoid_r", "skull", "mandible"}.isdisjoint(gone)


def test_it_is_closed_and_its_own_mirror_image(built):
    head, _ = built
    (layer,) = head.layers.values()
    V, F = layer.V.astype(np.float64), layer.F.astype(np.int64)
    assert np.allclose(np.linalg.norm(layer.N, axis=1), 1, atol=1e-5)
    assert np.allclose(layer.weights.sum(axis=1), 1, atol=1e-5)
    assert (meshops.face_areas(V, F) > 0).all()
    partner = plain.closed.mirror_map(V)
    assert np.allclose(layer.N[partner] * [-1, 1, 1], layer.N, atol=1e-3)
    assert meshops.edge_stats(F) == (0, 0)


def test_it_has_no_face(built):
    head, _ = built
    from scipy.spatial import ConvexHull

    (layer,) = head.layers.values()
    V, F = layer.V.astype(np.float64), layer.F.astype(np.int64)
    above = V[:, 1] > V[:, 1].min() + 0.045
    V, F = meshops.compact(V, F[above[F].all(axis=1)])
    hull = ConvexHull(V).equations
    assert (V @ hull[:, :3].T + hull[:, 3]).max(axis=1).min() > -0.004
