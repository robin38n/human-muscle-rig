import numpy as np
import pytest

from pipeline import native, pose

KERNEL = """mod algebra;
mod handed;

use algebra::{Singular, cholesky, inverse_where_it_holds, solve, symmetric, turn_onto};
use handed::{Filled, Given};

#[unsafe(no_mangle)]
pub extern "C" fn least(
    columns: Given<f64>,
    tall: usize,
    right: Given<f64>,
    cut: f64,
    mut out: Filled<f64>,
    mut sizes: Filled<f64>,
    mut ways: Filled<f64>,
) {
    let mut parts = Singular::default();
    for _ in 0..2 {
        parts.of(&columns, tall);
        parts.least(&right, cut, &mut out);
    }
    for (k, way) in ways.chunks_exact_mut(out.len()).enumerate() {
        sizes[k] = parts.size(k);
        way.copy_from_slice(parts.way(k));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn parted(
    a: Given<[[f64; 3]; 3]>,
    mut values: Filled<[f64; 3]>,
    mut ways: Filled<[[f64; 3]; 3]>,
    mut inverse: Filled<[[f64; 3]; 3]>,
    mut turn: Filled<[f64; 4]>,
) {
    let found = symmetric(a[0]);
    (values[0], ways[0], inverse[0]) = (found.values, found.ways, inverse_where_it_holds(a[0], 1e-9));
    turn[0] = turn_onto(&a[0]);
}

#[unsafe(no_mangle)]
pub extern "C" fn solved(mut a: Filled<f64>, mut x: Filled<f64>) -> bool {
    let many = x.len();
    let found = cholesky(&mut a, many);
    if found {
        solve(&a, &mut x);
    }
    found
}
"""


@pytest.fixture(scope="module")
def algebra(tmp_path_factory):
    home = tmp_path_factory.mktemp("algebra")
    (home / "asked.rs").write_text(KERNEL)
    return lambda name: native.compiled("asked", name, home)


@pytest.mark.parametrize("tall, wide", [(1, 5), (3, 6), (7, 8), (9, 8), (40, 36), (20, 6), (300, 40), (5, 1)])
@pytest.mark.parametrize("kind", ["any", "of half the rank", "of all sizes", "with a column twice", "nothing"])
def test_least_squares_of_least_norm_are_those_of_numpy(algebra, tall, wide, kind):
    rng = np.random.default_rng(tall)
    A, b = rng.normal(size=(tall, wide)), rng.normal(size=tall)
    if kind == "of half the rank":
        half = max(1, min(tall, wide) // 2)
        A = rng.normal(size=(tall, half)) @ rng.normal(size=(half, wide))
    A *= {"of all sizes": 10.0 ** rng.uniform(-3, 3, wide), "nothing": 0.0}.get(kind, 1.0)
    if kind == "with a column twice":
        A[:, -1] = A[:, 0]
    x, sizes, ways = np.empty(wide), np.empty(wide), np.empty((wide, wide))
    algebra("least")(A.T.copy().ravel(), tall, b, 1e-9, x, sizes, ways.reshape(-1))
    assert x == pytest.approx(np.linalg.lstsq(A, b, rcond=1e-9)[0], rel=1e-6, abs=1e-12)
    theirs = np.linalg.svd(A, compute_uv=False)
    assert sizes == pytest.approx(np.pad(theirs, (0, wide - len(theirs))), abs=1e-13 * max(theirs[0], 1e-300))
    assert np.allclose(ways @ ways.T, np.eye(wide), rtol=0, atol=1e-13)
    assert np.allclose(np.linalg.norm(A @ ways.T, axis=0), sizes, rtol=0, atol=1e-13 * max(theirs[0], 1e-300))


def test_a_symmetric_matrix_comes_apart_and_is_undone_where_it_holds(algebra):
    rng = np.random.default_rng(1)
    planes = [rng.normal(size=(n, 3)) for n in (0, 1, 2, 3, 5)] + [np.eye(3)[:2], [[0, 1, 0], [0, 1e-3, 0]]]
    for normals in planes:
        a = sum((np.outer(n, n) for n in normals), np.zeros((3, 3)))
        values, ways, inverse, turn = np.empty((1, 3)), np.empty((1, 3, 3)), np.empty((1, 3, 3)), np.empty((1, 4))
        algebra("parted")(a[None], values, ways, inverse, turn)
        assert values[0] == pytest.approx(np.linalg.eigvalsh(a), abs=1e-14)
        assert np.allclose(ways[0].T * values[0] @ ways[0], a, rtol=0, atol=1e-14)
        assert np.allclose(ways[0] @ ways[0].T, np.eye(3), rtol=0, atol=1e-14)
        assert np.allclose(inverse[0], np.linalg.pinv(a, rcond=1e-9, hermitian=True), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("flat", [1.0, 0.0])
def test_points_are_turned_onto_others(algebra, flat):
    rng = np.random.default_rng(2)
    for _ in range(20):
        P, q = rng.normal(size=(8, 3)) * (1, 1, flat), rng.normal(size=4)
        q /= np.linalg.norm(q) * np.sign(q[3])
        found = np.empty((1, 4))
        three = np.empty((1, 3)), np.empty((1, 3, 3)), np.empty((1, 3, 3))
        algebra("parted")((P.T @ (P @ pose.qmat(q).T))[None], *three, found)
        assert found[0] == pytest.approx(q, abs=1e-13)


def test_a_positive_matrix_is_solved_and_another_refused(algebra):
    rng = np.random.default_rng(3)
    for many in (1, 7, 60):
        rows, right = rng.normal(size=(2 * many, many)), rng.normal(size=many)
        a, x = rows.T @ rows, right.copy()
        assert algebra("solved")(a.copy().ravel(), x)
        assert np.allclose(a @ x, right, rtol=0, atol=1e-10)
    assert not algebra("solved")(np.array([1.0, 2.0, 2.0, 1.0]), np.zeros(2))
    assert not algebra("solved")(np.zeros(4), np.zeros(2))
