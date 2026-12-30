import sys
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pipeline import gpu, native, rays

from .shapes import box, sphere

on_a_card = pytest.mark.skipif(gpu.card() is None, reason="needs an NVIDIA card and Warp")


@pytest.fixture
def without_card(monkeypatch):
    monkeypatch.setattr(gpu, "_card", lambda: None)


def _scene():
    S, E = sphere(0.2)
    W, G = box((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05))
    B, H = box((0.3, -0.1, -0.1), (0.5, 0.1, 0.1))
    V = np.concatenate([S, W, B])
    F = np.concatenate([E[S[E].mean(axis=1)[:, 2] < 0.15], G + len(S), H + len(S) + len(W)])
    return [(V, F), (Rotation.from_rotvec([0.1, 0.4, 0.2]).apply(V) + [0.1, 0.9, -0.2], F)]


@on_a_card
def test_the_card_gives_the_rays_of_the_processor_one_by_one_in_their_order():
    lone = [(0.2, -0.7, 0.4), (0.0, 0.0, 2.0), (0.0, 0.0, -2.0), (0.0, 0.0, 2.0)]
    kinds = set()
    for V, F in _scene():
        for directions, step in ((rays.DIRECTIONS, 0.01), (rays.DIRECTIONS, 0.003), (lone, 0.02), (lone[:1], 0.1)):
            expected, got = list(rays.looks(V, F, directions, step)), gpu.looks(V, F, directions, step)
            assert isinstance(got, list) and len(got) == len(expected)
            for (face, behind), (its_face, its_behind) in zip(expected, got):
                assert np.array_equal(face, its_face) and np.array_equal(behind, its_behind)
                kinds.update(its_behind.tolist())
    assert kinds == {False, True}


@on_a_card
def test_faces_that_nobody_writes_to_are_laid_on_the_card_once(monkeypatch):
    monkeypatch.setattr(gpu, "_laid", [])
    V, F = _scene()[0]
    first = list(gpu.looks(V, F, rays.DIRECTIONS, 0.01))
    assert not gpu._laid
    F.flags.writeable = False
    for _ in range(3):
        for a, b in zip(first, gpu.looks(V, F, rays.DIRECTIONS, 0.01), strict=True):
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert len(gpu._laid) == 1 and gpu._laid[0][0] is F
    for _ in range(6):
        other = F[::-1].copy()
        other.flags.writeable = False
        gpu.looks(V, other, rays.DIRECTIONS[:1], 0.01)
    assert len(gpu._laid) == 4


def test_without_a_card_the_processor_casts_the_rays(without_card, monkeypatch):
    V, F = _scene()[0]
    asked, looks = [], native.looks
    monkeypatch.setattr(native, "looks", lambda *args: asked.append(1) or looks(*args))
    assert gpu.card() is None
    assert rays.see_through(V, F)[0] > 0 and rays.seen(V, F).any()
    assert len(asked) == 3


def test_warp_is_not_asked_for_where_it_is_switched_off_or_missing(monkeypatch):
    make = gpu._card.__wrapped__
    monkeypatch.setitem(sys.modules, "warp", None)
    assert make() is None
    monkeypatch.setenv("PIPELINE_GPU", "0")
    assert make() is None


def test_a_card_that_fails_leaves_the_work_to_the_processor(monkeypatch, capsys):
    def broken(*_):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(gpu, "_card", lambda: (None, type("Card", (), {"name": "a card"}), None))
    monkeypatch.setattr(gpu, "_cast", broken)
    monkeypatch.setattr(gpu, "_failed", [])
    V, F = _scene()[0]
    assert gpu.card() == "a card"
    expected = rays.first_hits(V, F, (0.0, 0.0, -1.0), 0.01)
    for _ in range(2):
        ((face, behind),) = gpu.looks(V, F, [(0.0, 0.0, -1.0)], 0.01)
        assert np.array_equal(face, expected[0]) and np.array_equal(behind, expected[1])
    assert gpu.card() is None and capsys.readouterr().err.count("out of memory") == 1


def test_a_launch_that_fails_is_to_raise_not_to_leave_its_lines_empty(monkeypatch):
    warp = types.SimpleNamespace(config=types.SimpleNamespace(), LOG_WARNING=0, is_cuda_available=lambda: False)
    monkeypatch.setitem(sys.modules, "warp", warp)
    monkeypatch.delenv("PIPELINE_GPU", raising=False)
    assert gpu._card.__wrapped__() is None and warp.config.verify_cuda
