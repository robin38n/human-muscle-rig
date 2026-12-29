from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import forms, lattice, pose
from pipeline.checks import tissue
from pipeline.tissue import anatomy, fit


def _surfaces():
    large = np.vstack([np.zeros(3), np.eye(3)]) * 0.1
    small = large * 0.1 + [0.2, 0, 0]
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return np.vstack([large, small]), faces


def _save(tmp_path, monkeypatch, names, targets, fitted, held):
    monkeypatch.setattr(forms, "FITTED", tmp_path)
    places = [SimpleNamespace(angles=(i + 1,)) for i in range(len(targets))]
    t = SimpleNamespace(
        name="arm", turns=["forearm.flexion"], Y=targets, places=places, some=fitted, proof={(i + 1,) for i in held}
    )
    np.savez_compressed(forms.path(), regions=["arm"], **{"form/arm/names": names}, **fit._proof(t))


def _model(monkeypatch, names):
    V, F = _surfaces()
    meshes = {n: [(None, part, F)] for n, part in zip(names, np.split(V, len(names)))}
    if len(names) == 1:
        meshes[names[0]] = [(None, V, np.vstack([F, F + 4]))]
    layer = SimpleNamespace(
        V=V,
        cell=np.repeat(np.arange(len(names)), len(V) // len(names)),
        shapes=None,
        joints=np.zeros((len(V), 1), int),
        weights=np.ones((len(V), 1)),
    )
    parts = [
        SimpleNamespace(structure=SimpleNamespace(id=n, layer="muscles"), side="r", cell=i) for i, n in enumerate(names)
    ]
    monkeypatch.setattr(lattice, "load_meshes", lambda: meshes)
    monkeypatch.setattr(forms, "load", lambda *_: SimpleNamespace(changed=[]))
    monkeypatch.setattr(pose, "matrices", lambda *_: np.eye(4)[None])
    return SimpleNamespace(skeleton=None, instances=parts, layers={"muscles": layer})


def test_fitted_and_held_surfaces_keep_the_same_grid_and_skip_unrequested_places(tmp_path, monkeypatch):
    V, _ = _surfaces()
    targets = [V + i * 0.000123 for i in range(4)]
    _save(tmp_path, monkeypatch, ["one"], targets, [0, 2], [1])
    _, _, rows = forms.proofs()["arm"]
    assert [(angles, held) for angles, held, _ in rows] == [([1], False), ([2], True), ([3], False)]
    for (_, _, kept), Y in zip(rows, targets):
        np.testing.assert_allclose(kept, Y, rtol=0, atol=forms.STEP / 2)


def test_a_small_muscle_exceeds_the_percentile_limit_on_its_own(tmp_path, monkeypatch):
    V, _ = _surfaces()
    V[4:] += [0.002, 0, 0]
    names = ["large", "small"]
    spec = {"soft": names, "turns": ["forearm.flexion"], "held": [[1]]}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": spec}})
    _save(tmp_path, monkeypatch, names, [V], [], [0])
    passed, report = tissue.check_tissue(_model(monkeypatch, names))
    assert not passed and "kept back" in report and "small at 1" in report


def test_missing_or_mislabelled_references_cannot_pass_even_when_every_surface_matches(tmp_path, monkeypatch):
    V, _ = _surfaces()
    names = ["one"]
    m = _model(monkeypatch, names)
    spec = {
        "soft": names,
        "turns": ["forearm.flexion"],
        "pilot": [[0], [1]],
        "fit": [[1]],
        "more": [[2]],
        "held": [[3]],
        "moves": [[4]],
    }
    regions = {"arm": spec}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": regions})
    _save(tmp_path, monkeypatch, names, [V] * 4, [0, 1], [2, 3])
    assert tissue.check_tissue(m)[0]
    regions["leg"] = spec
    _save(tmp_path, monkeypatch, names, [V] * 4, [0, 2], [])
    passed, report = tissue.check_tissue(m)
    assert not passed and "leg: no reference surfaces" in report
    assert "1 missing fitted" in report and "1 unexpected fitted" in report and "2 missing kept back" in report


def test_the_surface_order_and_the_joint_order_are_part_of_a_proof():
    spec = {"soft": ["one", "two"], "turns": ["a", "b"], "held": [[30, 0]]}
    rows = [([30, 0], True, None)] * 2
    issues = tissue._coverage("arm", spec, ["two", "one"], ["b", "a"], rows)
    assert len(issues) == 3 and "repeated poses" in issues[-1]


@pytest.mark.parametrize("held", [False, True])
def test_the_largest_error_can_be_in_a_pose_with_a_smaller_percentile(tmp_path, monkeypatch, held):
    V, _ = _surfaces()
    other = V.copy()
    other[4:] += [0.004, 0, 0]
    names = ["one"]
    spec = {"soft": names, "turns": ["forearm.flexion"], "held" if held else "fit": [[1], [2]]}
    monkeypatch.setattr(anatomy, "table", lambda: {"regions": {"arm": spec}})
    _save(tmp_path, monkeypatch, names, [V + [0.0008, 0, 0], other], [] if held else [0, 1], [0, 1] if held else [])
    passed, report = tissue.check_tissue(_model(monkeypatch, names))
    assert not passed and "one at 2" in report and ("kept back" in report) == held
