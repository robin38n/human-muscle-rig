import numpy as np
import pytest
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg

from pipeline import conjugate, native

needs_compiler = pytest.mark.skipif(conjugate._in_c() is None, reason="needs a C compiler")


def body(seed):
    rng = np.random.default_rng(seed)
    free = ndimage.gaussian_filter(rng.normal(size=(14, 25, 19)), 1.5) > -0.05
    index, n = np.full(free.shape, -1), int(free.sum())
    index[free] = np.arange(n)
    weight, rows, cols, values = np.where(rng.random(free.shape) < 0.1, 0.04, 1.0), [], [], []
    for axis in range(3):
        near, far = ([slice(None)] * axis + [part] for part in (slice(0, -1), slice(1, None)))
        a, b, w = (of[tuple(near)].ravel() for of in (index, index, np.minimum(weight, np.roll(weight, -1, axis))))
        b = index[tuple(far)].ravel()
        both = (a >= 0) & (b >= 0)
        rows += [a[both], b[both]]
        cols += [b[both], a[both]]
        values += [w[both], w[both]]
    rows, cols, values = (np.concatenate(part) for part in (rows, cols, values))
    diagonal = np.bincount(rows, values, n) + 0.3 * (rng.random(n) < 0.05) + 1e-3
    links = sparse.csr_matrix((-values, (rows, cols)), shape=(n, n))
    return links + sparse.diags(diagonal, format="csr"), 1 / diagonal, rng


@needs_compiler
@pytest.mark.parametrize("seed", range(3))
def test_the_compiled_solver_takes_the_steps_of_scipy_to_the_last_bit(seed):
    matrix, scale, rng = body(seed)
    system, n = conjugate.System(matrix, scale), len(scale)
    b, near = rng.normal(size=n) * (rng.random(n) < 0.2), rng.normal(size=n)
    for x0, rtol, most in ((None, 1e-5, 5000), (near, 1e-6, 5000), (np.zeros(n), 1e-8, 5000), (near, 1e-9, 7)):
        x, failed = system.solve(b, x0, rtol=rtol, maxiter=most)
        expected, its = cg(matrix, b, x0, rtol=rtol, maxiter=most, M=sparse.diags(scale))
        assert np.array_equal(x, expected) and failed == its == (7 if most == 7 else 0)
    assert not system.solve(np.zeros(n), rtol=1e-5, maxiter=9)[0].any()


def test_without_a_compiler_scipy_solves(monkeypatch):
    matrix, scale, rng = body(0)
    b = rng.normal(size=len(scale))
    monkeypatch.setattr(native, "compiled", lambda *_: None)
    x, failed = conjugate.System(matrix, scale).solve(b, rtol=1e-9, maxiter=5000)
    assert not failed and np.allclose(matrix @ x, b, atol=1e-6)
