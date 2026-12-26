"""The compiled rays are those of NumPy; where nothing compiles them NumPy casts."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pipeline import gpu, native, rays

from .test_gpu import _scene

compiled = pytest.mark.skipif(native.library() is None, reason="needs a C compiler")


def _alike(expected, got):
    for (face, behind), (its_face, its_behind) in zip(expected, got, strict=True):
        assert np.array_equal(face, its_face) and np.array_equal(behind, its_behind)


@compiled
def test_compiled_rays_are_those_of_numpy_one_by_one_in_their_order():
    lone = [(0.2, -0.7, 0.4), (0.0, 0.0, 2.0), (0.0, 0.0, -2.0), (0.0, 0.0, 2.0)]  # opposite ones take turns
    for V, F in _scene():
        for directions, step in ((rays.DIRECTIONS, 0.01), (rays.DIRECTIONS, 0.003), (lone, 0.02), (lone[:1], 0.1)):
            _alike(list(rays.looks(V, F, directions, step)), list(native.looks(V, F, directions, step)))


@compiled
def test_compiled_rays_on_faces_of_every_size_and_turn_are_those_of_numpy():
    rng = np.random.default_rng(0)
    for size in (0.002, 0.02, 0.2):
        V = (rng.random((900, 1, 3)) + size * rng.standard_normal((900, 3, 3))).reshape(-1, 3)
        V = np.round(V, 2) if size > 0.1 else V  # corners and edges on the lines, faces edge-on and without area
        _alike(list(rays.looks(V, np.arange(2700).reshape(-1, 3), rays.DIRECTIONS, 0.01)),
               list(native.looks(V, np.arange(2700).reshape(-1, 3), rays.DIRECTIONS, 0.01)))  # fmt: skip


@compiled
def test_threads_that_ask_first_at_once_each_get_the_compiled_rays(monkeypatch, tmp_path):
    monkeypatch.setattr(native, "CACHE", tmp_path)
    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(lambda _: native.library.__wrapped__(), range(4)))
    assert [p.suffix for p in tmp_path.iterdir()] == [".so"]


def test_without_a_compiler_numpy_casts(monkeypatch):
    monkeypatch.setattr(gpu, "_card", lambda: None)
    monkeypatch.setattr(native, "COMPILE", ("no-such-compiler",))
    monkeypatch.setattr(native, "library", native.library.__wrapped__)
    V, F = _scene()[0]
    assert native.library() is None
    _alike(list(rays.looks(V, F, rays.DIRECTIONS, 0.01)), list(gpu.looks(V, F, rays.DIRECTIONS, 0.01)))
