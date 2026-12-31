import ctypes
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import meshops, native, pose, rays, rust
from pipeline.paths import ROOT

from .shapes import chain_skeleton, crossings_by_hand, crossings_of, first_hits_by_hand, sphere, tiny_model
from .test_gpu import _scene

EXPORTING = [path for path in sorted((ROOT / "pipeline").glob("*.rs")) if "no_mangle" in path.read_text()]


def test_surface_projection_matches_numpy_for_faces_edges_and_collapsed_triangles(monkeypatch):
    project = native.projector()
    if project is None:
        pytest.skip("needs matching dot product order")
    rng = np.random.default_rng(42)
    V = rng.normal(size=(90, 3))
    F = np.arange(90).reshape(-1, 3)
    F[0] = 0
    F[1, 1] = F[1, 0]
    P = np.vstack([V, V[F].mean(1), rng.normal(size=(70, 3))])[::2]
    N = rng.normal(size=P.shape)[:, ::-1]
    cases = [(P, V, F, N, k, aside) for k in (1, 2, 28, len(F)) for aside in (0.0, 0.02)]
    monkeypatch.setattr(native, "projector", lambda: None)
    expected = [meshops.onto(*case) for case in cases]
    calls = []

    def checked(*args):
        calls.append(None)
        project(*args)

    monkeypatch.setattr(native, "projector", lambda: checked)
    for case, wanted in zip(cases, expected):
        np.testing.assert_array_equal(meshops.onto(*case), wanted)
    assert len(calls) == len(cases)


def _alike(expected, got):
    for (face, behind), (its_face, its_behind) in zip(expected, got, strict=True):
        assert np.array_equal(face, its_face) and np.array_equal(behind, its_behind)


def test_the_pipeline_does_without_scipy():
    asks = re.compile(r"^\s*(from|import) scipy", re.MULTILINE)
    assert not [path.name for path in (ROOT / "pipeline").rglob("*.py") if asks.search(path.read_text())]


@pytest.mark.parametrize("source", EXPORTING, ids=lambda source: source.stem)
def test_rust_compiles_without_a_warning(source, tmp_path):
    compiler = Path(rust.RUSTC).with_name("clippy-driver")
    compiler = compiler if compiler.exists() else rust.RUSTC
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
    none, points = np.zeros(0), np.zeros((0, 3))
    whole, short, field = np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros((2, 2, 2), np.float32)
    native.compiled("posed")(np.zeros(1, np.int32), short, none, np.zeros((24, 3)), points)
    assert (native.nearest(points, whole, np.ones((20, 3)), 1.0) == -1).all()
    native.compiled("shade", "meets")(np.zeros((3, 0, 4), np.uint16), (3, 0, 4), 0, np.zeros((3, 0, 4), np.float32))
    block = (4, 0, 3), whole, none, np.zeros((2, 2, 2, 3), np.float32), (2, 2, 2), 1.0, field, field.shape
    native.compiled("carried", "within")(*block, (0, 0, 0), 0.1, np.zeros((4, 0, 3), bool))
    assert native.compiled("carried", "taken")(*block, (0, 0, 0), 0.1, 1.0, whole, np.zeros(0, np.float32)) == 0


def _rays_by_hand(V, F, directions, step):
    waiting = set()
    for d in (tuple(float(x) for x in d) for d in directions):
        found = crossings_by_hand(V, F, d, step)
        first = first_hits_by_hand(found)
        if (opposite := tuple(-x for x in d)) in waiting:
            waiting.remove(opposite)
            first = first[np.lexsort((found.j[first], -found.i[first]))]
        else:
            waiting.add(d)
        yield found.face[first], found.behind[first]


def test_compiled_rays_are_those_of_a_search_by_hand_one_by_one_in_their_order():
    lone = [(0.2, -0.7, 0.4), (0.0, 0.0, 2.0), (0.0, 0.0, -2.0), (0.0, 0.0, 2.0)]
    for V, F in _scene():
        for directions, step in ((rays.DIRECTIONS, 0.01), (rays.DIRECTIONS, 0.003), (lone, 0.02), (lone[:1], 0.1)):
            _alike(_rays_by_hand(V, F, directions, step), native.looks(V, F, directions, step))


def test_compiled_rays_on_faces_of_every_size_and_turn_are_those_of_a_search_by_hand():
    rng = np.random.default_rng(0)
    F = np.arange(2700).reshape(-1, 3)
    for size in (0.002, 0.02, 0.2):
        V = (rng.random((900, 1, 3)) + size * rng.standard_normal((900, 3, 3))).reshape(-1, 3)
        V = np.round(V, 2) if size > 0.1 else V
        _alike(_rays_by_hand(V, F, rays.DIRECTIONS, 0.01), native.looks(V, F, rays.DIRECTIONS, 0.01))


def test_rays_at_no_faces_hit_nothing():
    V = sphere(0.2)[0]
    for face, behind in native.looks(V, np.zeros((0, 3), int), rays.DIRECTIONS[:3], 0.01):
        assert face.shape == behind.shape == (0,)


def _window_by_hand(q, F, size):
    found = crossings_of(q, F)
    face, depth, behind = np.full((size, size), -1), np.full((size, size), np.inf), np.zeros((size, size), bool)
    held = (found.i >= 0) & (found.i < size) & (found.j >= 0) & (found.j < size)
    rounded = np.round(found.depth * 1e7)
    for k in np.lexsort((found.face, found.behind, rounded))[::-1]:
        if held[k]:
            at = found.i[k], found.j[k]
            face[at], depth[at], behind[at] = found.face[k], rounded[k] * 1e-7, found.behind[k]
    return face, depth, behind


def test_a_compiled_window_is_that_of_a_search_by_hand():
    windows = []
    for V, F in _scene():
        q = (V - V.mean(axis=0)) @ rays.across((0.2, -0.7, 0.4), 0.01).T + [20, 30, 0]
        windows += [(q, F, 40), (q - [15, 0, 0], F[::3], 25), (q, F[:0], 5), (q + 900, F, 5)]
    found = [rays.window(*window) for window in windows]
    for window, got in zip(windows, found, strict=True):
        assert all(np.array_equal(a, b) for a, b in zip(_window_by_hand(*window), got, strict=True))
    assert any((face >= 0).any() for face, *_ in found)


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


def _posed_by_a_plain_sum(V, joints, weights, stack):
    homogeneous = np.column_stack([V, np.ones(len(V))])
    return np.einsum("nk,fnkij,nj->fni", weights, stack[:, joints, :3], homogeneous)


@pytest.mark.parametrize("frames", [1, 3, pose.BLOCK, 2 * pose.BLOCK + 2])
def test_points_posed_at_once_lie_where_a_plain_sum_over_their_joints_puts_them(frames):
    rng, skeleton = np.random.default_rng(8), tiny_model().skeleton
    V, joints = rng.random((500, 3)), rng.integers(0, len(skeleton.names), (500, 3))
    weights = rng.random((500, 3)) * (rng.random((500, 3)) < 0.7)
    stack = _turned(skeleton, frames)
    posed = np.array(list(pose.Skinned(skeleton, V, joints, weights).each(stack)))
    expected = _posed_by_a_plain_sum(V, joints, weights, stack)
    assert posed.shape == expected.shape and np.allclose(posed, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("count", [0, 1, 700])
def test_points_skinned_alone_lie_where_a_plain_sum_over_their_joints_puts_them(count):
    rng, skeleton = np.random.default_rng(3), tiny_model().skeleton
    stack = _turned(skeleton, 1)
    V, joints = rng.normal(size=(count, 3)), rng.integers(0, len(skeleton.names), (count, 4))
    weights = rng.random((count, 4)).astype(np.float32)
    skinned = pose.skin(V, joints, weights, stack[0])
    expected = _posed_by_a_plain_sum(V, joints, weights, stack)[0]
    assert skinned.shape == (count, 3) and np.allclose(skinned, expected, rtol=0, atol=1e-13)


def test_threads_that_ask_first_at_once_each_get_the_rays_which_are_compiled_once(monkeypatch, tmp_path):
    run, asked = subprocess.run, []
    monkeypatch.setattr(native, "CACHE", tmp_path)
    monkeypatch.setattr(native, "compiled", native.compiled.__wrapped__)
    monkeypatch.setattr(native.subprocess, "run", lambda *a, **k: asked.append(a) or run(*a, **k))
    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(lambda _: native.compiled("rays", "cast"), range(4)))
    assert len(asked) == 1 and sorted(p.suffix for p in tmp_path.iterdir()) == [".lock", ".so"]


@pytest.mark.parametrize("features", [set(), {"avx2"}, {"avx512f"}])
def test_only_the_elastic_tangent_uses_wide_lanes_on_a_processor_that_has_them(monkeypatch, features):
    flags = ("--edition=2024", "-Ctarget-cpu=x86-64-v3")
    monkeypatch.setattr(native, "COMPILE", flags)
    monkeypatch.setattr(native, "_features", lambda: features)
    assert native._options("rays") == flags
    extra = ("-Ctarget-feature=+avx512f",) if "avx512f" in features else ()
    assert native._options("elastic") == flags + extra


def test_a_non_x86_build_needs_no_query_for_extended_lanes(monkeypatch):
    monkeypatch.setattr(native, "COMPILE", ("--edition=2024",))
    monkeypatch.setattr(native, "_features", lambda: pytest.fail("unexpected host query"))
    assert native._options("elastic") == native.COMPILE


@pytest.mark.parametrize("error", [0, 1])
def test_unavailable_features_never_enable_wider_lanes(monkeypatch, error):
    def done(args, **kwargs):
        assert args == [rust.RUSTC, "--print", "cfg", "-Ctarget-cpu=native"]
        return subprocess.CompletedProcess(args, error, stdout='target_feature="avx512f"\ntarget_feature="avx2"\n')

    monkeypatch.setattr(native.subprocess, "run", done)
    assert native._features.__wrapped__() == (set() if error else {"avx512f", "avx2"})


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
