import numpy as np

from pipeline import cache


def test_sources_follow_imports_also_inside_functions():
    names = {path.stem for path in cache.sources("geometry")}
    assert {"geometry", "voxel", "lattice", "generate", "meshops", "parallel", "blender_ops"} <= names
    assert "verify" not in names


def test_key_changes_with_every_kind_of_input(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text("x: 1")
    base = cache.key(path, np.zeros(3), {"b": [1, 2.0]})
    assert cache.key(path, np.zeros(3), {"b": [1, 2.0]}) == base
    assert cache.key(path, np.zeros(3, np.float32), {"b": [1, 2.0]}) != base
    assert cache.key(path, np.zeros(3), {"b": [1, 2.5]}) != base
    path.write_text("x: 2")
    assert cache.key(path, np.zeros(3), {"b": [1, 2.0]}) != base


def test_results_count_only_when_present_and_made_from_the_same_inputs(tmp_path, monkeypatch):
    stamp, result = tmp_path / "x.key", tmp_path / "x.npz"
    stamp.write_text("k")
    assert not cache.valid(stamp, "k", result)
    result.write_bytes(b"")
    assert cache.valid(stamp, "k", result)
    assert not cache.valid(stamp, "other", result)
    monkeypatch.setattr(cache, "enabled", False)
    assert not cache.valid(stamp, "k", result)
