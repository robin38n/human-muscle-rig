import numpy as np
import pytest
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from pipeline import conjugate, parallel

TASKS = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 0), (4, 1), (5, 0), (5, 1), (6, 0)]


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
    wall = np.zeros(free.shape)
    wall[-1] = 2.0
    right = rng.normal(size=(n, 7)) * (rng.random((n, 7)) < 0.2)
    right[:, 4] = 0
    return links + sparse.diags(diagonal, format="csr"), wall[free], right, rng


@pytest.mark.parametrize("seed", range(3))
def test_every_solution_leaves_less_than_was_asked_for_and_is_that_of_a_direct_solver(seed):
    matrix, wall, right, rng = body(seed)
    system = conjugate.System.of(matrix, wall)
    near = rng.normal(size=(len(wall), len(TASKS)))
    for start, rtol in ((None, 1e-5), (near, 1e-7), (None, 1e-9)):
        for (column, walled), x in zip(TASKS, system.solve(right, TASKS, start, rtol=rtol), strict=True):
            asked, b = matrix + sparse.diags(walled * wall, format="csr"), right[:, column]
            assert np.linalg.norm(b - asked @ x) <= rtol * np.linalg.norm(b)
            if rtol == 1e-9:
                assert np.abs(x - spsolve(asked.tocsc(), b)).max() < 1e-6


def test_a_solution_has_the_same_bytes_alone_and_beside_others_whatever_the_cores(monkeypatch):
    matrix, wall, right, rng = body(3)
    system, start = conjugate.System.of(matrix, wall), rng.normal(size=(len(wall), len(TASKS)))
    together = system.solve(right, TASKS, start, rtol=1e-6)
    alone = [system.solve(right, [task], start[:, [k]], rtol=1e-6)[0] for k, task in enumerate(TASKS)]
    turned = system.solve(right, TASKS[::-1], start[:, ::-1], rtol=1e-6)[::-1]
    monkeypatch.setattr(parallel, "cores", lambda: 3)
    for other in (alone, turned, system.solve(right, TASKS, start, rtol=1e-6)):
        assert np.array_equal(together, other)


def test_too_few_steps_are_said_and_not_passed_on():
    matrix, wall, right, _ = body(4)
    with pytest.raises(RuntimeError, match=r"no solution in 3 steps for \[\[0, 0\], \[2, 1\]\]"):
        conjugate.System.of(matrix, wall).solve(right, [(0, 0), (4, 0), (2, 1)], rtol=1e-9, most=3)


def test_a_matrix_with_a_row_wider_than_a_lattice_makes_is_refused():
    matrix = np.eye(9)
    matrix[0] = 1
    with pytest.raises(ValueError, match="more entries than a cell of a lattice"):
        conjugate.System.of(sparse.csr_matrix(matrix), np.zeros(9))


def test_cells_pull_at_their_neighbours_of_one_limb_or_of_a_joint_and_at_every_fixed_one():
    rng = np.random.default_rng(5)
    shape = 5, 6, 7
    kind, limb, joined = rng.random(shape), rng.integers(0, 2, shape), rng.random(shape) < 0.3
    fixed, number = rng.random((*shape, 3)).astype(np.float32), np.full(shape, conjugate.OUTSIDE)
    number[kind < 0.8] = conjugate.FIXED
    free = kind < 0.6
    number[free] = np.arange(free.sum())
    links, right = np.zeros((free.sum(),) * 2), np.zeros((free.sum(), 3))
    for a in np.ndindex(shape):
        for b in np.ndindex(shape):
            if number[a] >= 0 and number[b] != conjugate.OUTSIDE and np.abs(np.subtract(a, b)).sum() == 1:
                if number[b] == conjugate.FIXED:
                    links[number[a], number[a]] += 1
                    right[number[a]] += fixed[b]
                elif limb[a] == limb[b] or joined[a] and joined[b]:
                    links[number[a], number[a]] += 1
                    links[number[a], number[b]] -= 1
    alone = np.diag(links) == 0
    wall = rng.random(len(links)) + alone
    system, found = conjugate.System.of_cells(number, limb, joined, fixed, wall)
    assert np.allclose(found, right, atol=1e-12) and 0 < alone.sum() < len(alone)
    tasks = [(0, 1), (1, 1), (2, 1)]
    expected = conjugate.System.of(sparse.csr_matrix(links), wall).solve(found, tasks, rtol=1e-8)
    assert np.array_equal(system.solve(found, tasks, rtol=1e-8), expected)
