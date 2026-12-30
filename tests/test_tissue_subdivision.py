from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import forms, meshops, model
from pipeline.checks import tissue
from pipeline.tissue import anatomy, fit

from .test_forms import skeleton


def _triangle():
    V = np.array([[-0.2, 1, 0], [-0.2, 0.9, 0], [-0.3, 1, 0]])
    F = np.array([[0, 1, 2]])
    edges, which = meshops.edges_of(F)
    chosen = np.array([True, False, False])
    X, G = meshops.halved(V, F, edges, which, chosen)
    return V, F, X, G, edges[chosen]


def test_coarse_and_fine_do_not_get_mixed_across_regions():
    V, F, X, G, edges = _triangle()
    half = anatomy.Half(None, {"a": (V, F)}, {}, {})

    def told(e, points=X, faces=G):
        own = SimpleNamespace(system=SimpleNamespace(softs=[SimpleNamespace(V=points, F=faces)]), divided=e)
        return SimpleNamespace(own=own, names=["a"])

    arm = told({"a": edges})
    coarse = told({}, V, F)
    later, split = fit._subdivided(half, [arm, arm])
    assert np.array_equal(later.soft["a"][1], G)
    assert np.array_equal(split["a"], edges)
    assert np.array_equal(half.soft["a"][0], V)
    for pair in [[arm, coarse], [coarse, arm], [arm, told({"a": edges}, X, G[::-1])]]:
        with pytest.raises(ValueError, match="regions disagree"):
            fit._subdivided(half, pair)
    with pytest.raises(ValueError, match="original edges"):
        fit._subdivided(half, [told({"a": edges}, X + 0.001)])
    assert not fit._subdivided(half, [coarse])[1]


def test_the_old_surface_is_divided_only_after_skinning():
    V, F, _, _, edges = _triangle()
    half = anatomy.Half(None, dict.fromkeys("abc", (V, F)), {}, {})
    shifted = np.tile(V, (3, 1)) + np.arange(27).reshape(-1, 3)
    split = {"a": edges, "c": edges}
    Y = fit._today(["a", "b", "c"], half, split, shifted)
    assert len(Y) == 11
    np.testing.assert_array_equal(Y[[0, 1, 2, 4, 5, 6, 7, 8, 9]], shifted)
    np.testing.assert_array_equal(Y[[3, 10]], shifted[np.array([[0, 1], [6, 7]])].mean(1))
    assert fit._today(["a", "b", "c"], half, {}, shifted) is shifted


def test_the_same_faces_and_shade_reach_both_sides_of_the_model(tmp_path, monkeypatch):
    V, F, X, G, edges = _triangle()
    monkeypatch.setattr(forms, "FITTED", tmp_path)
    sk = skeleton()
    sk.config["opened"] = []

    def weights(n):
        return np.tile(np.array([[1, 0, 0, 0]], np.uint16), (n, 1)), np.tile(
            np.array([[1, 0, 0, 0]], np.float32), (n, 1)
        )

    data = {
        "skeleton": forms.skeleton_key(sk),
        "structures": ["a"],
        "regions": np.array([], str),
        "a/of": forms.digest(V, F),
        "a/V": X,
        "a/edges": edges,
        "a/faces": G,
        "a/joints": weights(4)[0],
        "a/weights": weights(4)[1],
    }
    meshes = {"a": [("a", V, F)]}
    monkeypatch.setattr(model.lattice, "load_meshes", lambda: meshes)
    monkeypatch.setattr(model.rig, "build", lambda: sk)
    a = SimpleNamespace(layer="muscles", id="a", instances=[("a_r", 1, "r"), ("a_l", 2, "l")])
    monkeypatch.setattr(model.catalog, "load", lambda: [a])
    monkeypatch.setattr(model.catalog, "of_a_face", lambda: set())
    monkeypatch.setattr(model, "_weights", lambda *a: ({("a", "a"): weights(3)}, {}))
    monkeypatch.setattr(model, "_shaded", lambda log: (np.arange(6) / 10, np.zeros(6)))
    monkeypatch.setattr(model.shade, "freed", lambda parts, opened: [np.zeros(len(p[0])) for p in parts])
    np.savez(forms.path(), version=forms.VERSION, **data)
    m = model._assemble(lambda *_: None)
    assert m.divided
    layer = m.layers["muscles"]
    np.testing.assert_array_equal(layer.F[:2], G)
    own, actual = tissue._region(m, meshes, ["a"])
    np.testing.assert_array_equal(own[0][1], np.arange(4))
    np.testing.assert_array_equal(actual[0], G)
    np.testing.assert_allclose(layer.V[:4], X)
    np.testing.assert_allclose(layer.V[4:], X * [-1, 1, 1])
    np.testing.assert_allclose(layer.occlusion, [0, 0.1, 0.2, 0.05, 0.3, 0.4, 0.5, 0.35])
    assert np.array_equal(layer.joints[:, 0], [1] * 4 + [2] * 4)
    base = model.untouched(m)
    assert not base.plain and not base.divided
    before = base.layers["muscles"]
    np.testing.assert_allclose(before.V[:3], V)
    assert len(before.F) == 2 and len(before.V) == 6 and len(layer.V) == 8
    for wrong in ({"a/edges": edges + 3}, {"a/faces": G - 1}, {"a/V": V}, {"a/edges": edges[:, 0]}):
        np.savez(forms.path(), version=forms.VERSION, **(data | wrong))
        with pytest.raises(ValueError, match="invalid subdivision"):
            forms.load(sk, meshes)
