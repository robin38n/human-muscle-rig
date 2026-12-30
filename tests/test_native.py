import ctypes
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import native, pose, rays, rust
from pipeline.checks import body
from pipeline.paths import ROOT

from .shapes import _muscles, chain_skeleton, sphere, tiny_model
from .test_gpu import _scene
from .test_verify import armed_trunk

EXPORTING = [path for path in sorted((ROOT / "pipeline").glob("*.rs")) if "no_mangle" in path.read_text()]


def _alike(expected, got):
    for (face, behind), (its_face, its_behind) in zip(expected, got, strict=True):
        assert np.array_equal(face, its_face) and np.array_equal(behind, its_behind)


@pytest.mark.parametrize("source", EXPORTING, ids=lambda source: source.stem)
def test_rust_compiles_without_a_warning(source, tmp_path):
    compiler = Path(native.RUSTC).with_name("clippy-driver")
    compiler = compiler if compiler.exists() else native.RUSTC
    asked = "--emit=metadata", "-Dwarnings", "-Aclippy::style", "-Aclippy::complexity", "-o", tmp_path / "made"
    done = subprocess.run([compiler, *native.COMPILE, *asked, source], capture_output=True, text=True)
    assert not done.returncode, done.stderr
    for function in re.findall(r'extern "C" fn (\w+)', source.read_text()):
        assert native.compiled(source.stem, function)


def test_compiled_code_refuses_an_array_of_another_kind_or_shape_or_in_pieces():
    V, F, shape = np.zeros((6, 3)), np.zeros((2, 3), np.int64), (3, 4, 5)
    fill, out = native.compiled("voxel", "voxelized"), np.ones(shape, bool)
    fill(V, F, shape, out)
    assert not out.any()
    for wrong in (V.astype(np.float32), V[:, :2], V[::2], V.T, V.reshape(3, 6), np.asfortranarray(V)):
        with pytest.raises(ctypes.ArgumentError):
            fill(wrong, F, shape, out)
    with pytest.raises(ctypes.ArgumentError):
        fill(V, F, shape[:2], out)


def test_compiled_code_has_nothing_to_do_on_empty_arrays():
    none, points, faces = np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    whole, short, field = np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros((2, 2, 2), np.float32)
    native.compiled("posed")(np.zeros(1, np.int32), short, none, np.zeros((24, 3)), points)
    assert (native.nearest(points, whole, np.ones((20, 3)), 1.0) == -1).all()
    native.compiled("shade", "meets")(np.zeros((3, 0, 4), np.uint16), (3, 0, 4), 0, np.zeros((3, 0, 4), np.float32))
    block = (4, 0, 3), whole, none, np.zeros((2, 2, 2, 3), np.float32), (2, 2, 2), 1.0, field, field.shape
    native.compiled("carried", "within")(*block, (0, 0, 0), 0.1, np.zeros((4, 0, 3), bool))
    assert native.compiled("carried", "taken")(*block, (0, 0, 0), 0.1, 1.0, whole, np.zeros(0, np.float32)) == 0
    own, face = np.tile([[0.0, 0, 0], [0, 40, 0], [40, 0, 0]], (2, 1)), np.array([[0, 1, 2], [0, 2, 1]])
    looks, late = np.zeros((2, 2, 2), np.int64)
    axes = own.reshape(2, 3, 3).transpose(0, 2, 1).copy()
    native.compiled("through")(2, axes.ravel(), face, none, faces, 1.0, looks, late)
    assert looks.sum() > 1000 and np.array_equal(looks[0], looks[1]) and not late.any()


def test_compiled_rays_are_those_of_numpy_one_by_one_in_their_order():
    lone = [(0.2, -0.7, 0.4), (0.0, 0.0, 2.0), (0.0, 0.0, -2.0), (0.0, 0.0, 2.0)]
    for V, F in _scene():
        for directions, step in ((rays.DIRECTIONS, 0.01), (rays.DIRECTIONS, 0.003), (lone, 0.02), (lone[:1], 0.1)):
            _alike(list(rays.looks(V, F, directions, step)), list(native.looks(V, F, directions, step)))


def test_compiled_rays_on_faces_of_every_size_and_turn_are_those_of_numpy():
    rng = np.random.default_rng(0)
    for size in (0.002, 0.02, 0.2):
        V = (rng.random((900, 1, 3)) + size * rng.standard_normal((900, 3, 3))).reshape(-1, 3)
        V = np.round(V, 2) if size > 0.1 else V
        _alike(list(rays.looks(V, np.arange(2700).reshape(-1, 3), rays.DIRECTIONS, 0.01)),
               list(native.looks(V, np.arange(2700).reshape(-1, 3), rays.DIRECTIONS, 0.01)))  # fmt: skip


def _nearest_by_hand(points, asked, reach):
    apart = ((asked[:, None] - points[None]) ** 2).sum(axis=2)
    return np.where(apart.min(axis=1) < reach**2, apart.argmin(axis=1), -1)


@pytest.mark.parametrize("count", [1, 16, 17, 300, 1500])
def test_the_nearest_points_are_the_nearest_by_hand_and_by_scipy_however_the_points_have_moved(count):
    rng = np.random.default_rng(count)
    points, asked = rng.random((count, 3)), 3 * rng.random((400, 3)) - 1
    order = native.beside(points)
    for moved in (points, points @ np.linalg.qr(rng.random((3, 3)))[0], rng.random((count, 3))):
        for reach in (0.02, 0.3, 9.0):
            expected = _nearest_by_hand(moved, asked, reach)
            assert np.array_equal(native.nearest(moved, order, asked, reach), expected)
            for start in (None, rng.integers(-1, count, len(asked))):
                found = native.nearest(moved, order, asked, reach, native.beside(asked), start)
                assert np.array_equal(found, expected)
            apart, number = cKDTree(moved).query(asked, distance_upper_bound=reach)
            assert np.array_equal(np.where(np.isfinite(apart), number, -1), expected)
    assert len(native.nearest(points, order, asked[:0], 1.0)) == 0
    points[count // 2, 1] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        native.nearest(points, order, asked, 1.0)


@pytest.mark.parametrize("count", [2, 17, 700])
def test_of_points_equally_near_the_lowest_is_found_whatever_the_order_and_the_start(count):
    rng = np.random.default_rng(count)
    points = rng.integers(0, 5, (count, 3)) * 0.25
    asked = rng.integers(-1, 10, (600, 3)) * 0.125
    for reach in (0.2, 0.25, 9.0):
        expected = _nearest_by_hand(points, asked, reach)
        for _ in range(3):
            order, turn = rng.permutation(count), rng.permutation(len(asked))
            start = rng.integers(-1, count, len(asked))
            assert np.array_equal(native.nearest(points, order, asked, reach, turn, start), expected)


def _turned(skeleton, frames, by=0.4):
    q = np.tile(pose.IDENTITY, (frames, len(skeleton.names), 1)) + by * np.random.default_rng(7).normal(
        size=(frames, len(skeleton.names), 4)
    )
    q /= np.linalg.norm(q, axis=2, keepdims=True)
    return pose.skin_matrices(skeleton, pose.world_matrices(skeleton, q))


@pytest.mark.parametrize("frames", [1, 3, pose.BLOCK, 2 * pose.BLOCK + 2])
def test_points_posed_in_rust_lie_where_scipy_puts_them(monkeypatch, frames):
    rng, skeleton = np.random.default_rng(8), tiny_model().skeleton
    weights = rng.random((500, 3)) * (rng.random((500, 3)) < 0.7)
    skinned = pose.Skinned(skeleton, rng.random((500, 3)), rng.integers(0, len(skeleton.names), (500, 3)), weights)
    stack = _turned(skeleton, frames)
    compiled = np.array(list(skinned.each(stack)))
    monkeypatch.setattr(native, "compiled", lambda *_: None)
    assert np.allclose(compiled, list(skinned.each(stack)), rtol=0, atol=1e-14) and len(compiled) == frames


def test_skinned_points_have_the_bits_that_numpy_gives_them(monkeypatch):
    rng, skeleton = np.random.default_rng(3), tiny_model().skeleton
    matrices = _turned(skeleton, 1)[0]
    for count in (0, 1, 700):
        V, joints = rng.normal(size=(count, 3)), rng.integers(0, len(skeleton.names), (count, 4))
        weights = rng.random((count, 4)).astype(np.float32)
        compiled = pose.skin(V, joints, weights, matrices)
        with monkeypatch.context() as patched:
            patched.setattr(native, "compiled", lambda *_: None)
            assert np.array_equal(compiled, pose.skin(V, joints, weights, matrices)) and compiled.shape == (count, 3)


def test_faces_compared_in_rust_are_distorted_and_flipped_as_numpy_finds_them():
    m = tiny_model()
    faces, stack = body.Faces(m), _turned(m.skeleton, 12)
    stack[::2, :, :3, :3] *= 1.7
    seen = np.zeros(2, int)
    for P, matrices in zip(faces.surface.each(stack), stack):
        compiled, by_numpy = faces._compared(P, matrices), faces._compared_by_numpy(P, matrices)
        assert all(np.array_equal(a, b) for a, b in zip(compiled[:2], by_numpy[:2]))
        assert np.allclose(compiled[2], by_numpy[2], rtol=1e-12, atol=1e-18)
        seen += [kind.sum() for kind in compiled[:2]]
    assert seen.all()


def test_contacts_and_limbs_are_judged_in_rust_as_in_numpy(monkeypatch):
    V, F = sphere(0.1)
    both = np.concatenate([V, V + [0.201, 0, 0]]), np.concatenate([F, F + len(V)])
    beside = _muscles(chain_skeleton(), *both, both[0], np.repeat([0, 1], len(V)))
    beside.layers["muscles"].cell[len(V) :] = 130
    for judged, by in ((body.Contacts(beside), 0.01), (body.Limbs(armed_trunk()), 0.1)):
        stack = _turned(judged.skeleton, 20, by)
        compiled = np.array(judged(stack))
        with monkeypatch.context() as patched:
            patched.setattr(native, "compiled", lambda *_: None)
            by_numpy = np.array(judged(stack))
        assert np.allclose(compiled, by_numpy, rtol=0, atol=1e-12) and (compiled > 0.001).any() and not compiled.all()


def test_the_looks_at_a_muscle_counted_in_rust_are_those_that_numpy_counts():
    rng = np.random.default_rng(6)
    for size, faces, below in ((0.004, 200, 2000), (0.03, 300, 300), (0.2, 4, 40)):
        P, U = (rng.uniform(-0.1, 0.1, (3, n, 1, 3)) + size * rng.standard_normal((3, n, 3, 3)) for n in (faces, below))
        P, U = (X.reshape(3, -1, 3) for X in (P, U))
        U[1:, ::3] = np.round(U[1:, ::3], 3)
        given = P, np.arange(3 * faces).reshape(-1, 3), U, np.arange(3 * below).reshape(-1, 3)
        counted, by_numpy = body._come_through(*given), body._come_through_by_numpy(*given)
        assert np.array_equal(counted[0], by_numpy[0]) and np.array_equal(counted[1], by_numpy[1])
        assert counted[1].any() and (counted[1] < counted[0]).any()
    nothing = np.zeros((0, 3), int)
    assert (
        body._come_through(P, given[1], U, nothing)[1].sum() == 0 == body._come_through(P, nothing, U, given[3])[0].size
    )


def test_threads_that_ask_first_at_once_each_get_the_compiled_rays(monkeypatch, tmp_path):
    monkeypatch.setattr(native, "CACHE", tmp_path)
    monkeypatch.setattr(native, "compiled", native.compiled.__wrapped__)
    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(lambda _: native.compiled("rays", "cast"), range(4)))
    assert [p.suffix for p in tmp_path.iterdir()] == [".so"]


def test_without_rust_the_pipeline_says_how_to_get_it(monkeypatch):
    monkeypatch.setattr(rust, "RUSTC", None)
    with pytest.raises(SystemExit, match="rustup.rs"):
        rust.version.__wrapped__()


def test_a_kernel_of_another_folder_compiles_with_the_modules_of_the_pipeline(tmp_path):
    (tmp_path / "doubled.rs").write_text(
        "mod handed;\n\nuse handed::{Filled, Given};\n\n#[unsafe(no_mangle)]\n"
        'pub extern "C" fn doubled(given: Given<f64>, mut out: Filled<f64>) {\n'
        "    for (out, x) in out.iter_mut().zip(given.iter()) {\n        *out = 2.0 * x;\n    }\n}\n"
    )
    out = np.zeros(3)
    native.compiled("doubled", None, tmp_path)(np.arange(3.0), out)
    assert out.tolist() == [0, 2, 4]


def test_joints_stand_where_their_parents_and_their_turns_put_them():
    skeleton, rng = chain_skeleton(), np.random.default_rng(3)
    n = len(skeleton.names)
    q, root = rng.normal(size=(5, n, 4)), rng.normal(size=(5, 3))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    world = pose.world_matrices(skeleton, q, root)
    at_rest = np.tile(np.eye(4), (n, 1, 1))
    at_rest[:, :3, 3] = -skeleton.positions
    for f in range(5):
        by_hand = []
        for j, parent in enumerate(skeleton.parents):
            own = np.eye(4)
            own[:3, :3], own[:3, 3] = pose.qmat(q[f, j]), skeleton.offsets[j] + (root[f] if j == 0 else 0)
            by_hand.append(own if parent < 0 else by_hand[parent] @ own)
        np.testing.assert_allclose(world[f], by_hand, rtol=0, atol=1e-14)
    np.testing.assert_allclose(pose.skin_matrices(skeleton, world), world @ at_rest, rtol=0, atol=1e-14)
