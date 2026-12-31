import numpy as np
import pytest
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix, identity, random
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull

from pipeline import graph, parallel, solvers

CASES = [(5, 3, False, 8e-3), (400, 3, False, 8e-3), (90, 3, True, 0.0), (250, 2, True, 1e-9), (4, 3, True, 0.0)]


@pytest.mark.parametrize(("many", "axes", "thin", "smoothing"), CASES)
def test_a_radial_basis_function_is_that_of_scipy(many, axes, thin, smoothing):
    rng = np.random.default_rng(many)
    centres, values, points = rng.random((many, axes)) * 0.3, rng.normal(size=(many, 3)) * 0.01, rng.random((300, axes))
    kernel = "thin_plate_spline" if thin else "linear"
    expected = RBFInterpolator(centres, values, kernel=kernel, degree=1, smoothing=smoothing)
    found = solvers.Radial(centres, values, thin, smoothing)
    assert np.allclose(found(points), expected(points), rtol=0, atol=1e-10)
    assert np.allclose(found(centres), expected(centres), rtol=0, atol=1e-10)
    assert np.array_equal(solvers.Radial(centres, values[:, 0], thin, smoothing)(points), found(points)[:, 0])


@pytest.mark.parametrize("thin", [False, True])
def test_a_field_without_a_bend_is_taken_over_whole(thin):
    rng = np.random.default_rng(1)
    centres, points = rng.random((120, 3)), rng.random((50, 3)) * 2 - 0.5
    turn, shift = rng.normal(size=(3, 3)), rng.normal(size=3)
    found = solvers.Radial(centres, centres @ turn + shift, thin, 0.0 if thin else 0.01)
    assert np.allclose(found(points), points @ turn + shift, rtol=0, atol=1e-11)


def test_a_radial_basis_function_has_the_same_bytes_whatever_the_cores(monkeypatch):
    rng = np.random.default_rng(2)
    centres, values, points = rng.random((500, 3)), rng.random((500, 3)), rng.random((5000, 3))
    monkeypatch.setattr(solvers, "AT_ONCE", 100)
    expected = solvers.Radial(centres, values)(points)
    for cores in (1, 3):
        monkeypatch.setattr(parallel, "cores", lambda cores=cores: cores)
        assert np.array_equal(solvers.Radial(centres, values)(points), expected)


def test_centres_in_one_plane_settle_nothing_in_space():
    rng = np.random.default_rng(3)
    centres = rng.random((30, 3)) * [1.0, 1.0, 0.0]
    with pytest.raises(np.linalg.LinAlgError):
        solvers.Radial(centres, rng.random(30), thin=True)


@pytest.mark.parametrize("many", [1, 40, 900])
def test_a_sparse_system_is_solved_as_scipy_solves_it(many):
    rng = np.random.default_rng(many)
    loose = random(many, many, min(1.0, 4 / many), random_state=4)
    matrix = (loose @ loose.T + identity(many)).tocoo()
    right = rng.normal(size=(many, 5))
    expected = spsolve(matrix.tocsc(), right).reshape(many, 5)
    found = solvers.sparse_solved(matrix.row, matrix.col, matrix.data, right)
    assert np.allclose(found, expected, rtol=0, atol=1e-10)
    assert np.array_equal(solvers.sparse_solved(matrix.row, matrix.col, matrix.data, right[:, 0]), found[:, 0])


def test_entries_given_twice_are_added_and_those_above_the_diagonal_left():
    rows, columns = np.array([0, 1, 1, 1, 0]), np.array([0, 0, 0, 1, 1])
    found = solvers.sparse_solved(rows, columns, np.array([4.0, 0.5, 0.5, 3.0, 99.0]), np.array([1.0, 2.0]))
    assert np.allclose(found, np.linalg.solve([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0]), rtol=0, atol=1e-15)


def test_a_matrix_that_is_not_positive_definite_is_refused():
    matrix = coo_matrix(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(np.linalg.LinAlgError):
        solvers.sparse_solved(matrix.row, matrix.col, matrix.data, np.ones(2))


@pytest.mark.parametrize("seed", range(3))
def test_the_fits_in_three_dimensions_are_those_of_lapack(seed):
    rng = np.random.default_rng(seed)
    cloud = rng.random((60, 3)) * [1.0, 0.3, 0.05] @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + 5
    ways = solvers.principal_ways(cloud)
    expected = np.linalg.svd(cloud - cloud.mean(axis=0), full_matrices=False)[2]
    assert np.allclose(np.abs(np.sum(ways * expected, axis=1)), 1, rtol=0, atol=1e-12)
    matrix, right = np.c_[2 * cloud, np.ones(len(cloud))], (cloud**2).sum(axis=1)
    fit = np.linalg.lstsq(matrix, right, rcond=None)[0]
    assert np.allclose(solvers.least_squares(matrix, right), fit, rtol=1e-10, atol=0)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.linalg.det(turn)
    other = cloud @ turn.T + rng.normal(size=cloud.shape) * 0.01
    pairs = (cloud - cloud.mean(axis=0)).T @ (other - other.mean(axis=0))
    found = solvers.turn_between(pairs)
    u, _, vt = np.linalg.svd(pairs)
    assert np.allclose(found, vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T, rtol=0, atol=1e-12)
    assert np.linalg.det(found) == pytest.approx(1, abs=1e-12)


def test_the_ways_of_symmetric_matrices_are_those_of_numpy_the_least_first():
    some = np.random.default_rng(9).normal(size=(500, 3, 3))
    matrices = some @ some.transpose(0, 2, 1)
    values, ways = solvers.symmetric_ways(matrices)
    expected, found = np.linalg.eigh(matrices)
    assert np.allclose(values, expected, rtol=0, atol=1e-12) and (np.diff(values, axis=1) >= 0).all()
    assert np.allclose(np.abs((ways * found.transpose(0, 2, 1)).sum(axis=2)), 1, rtol=0, atol=1e-9)


@pytest.mark.parametrize("many, rows, each", [(300, 300, 9), (200, 40, 60), (50, 120, 1), (1, 1, 1)])
def test_the_least_of_weighed_rows_and_a_pull_is_that_of_the_whole_matrix(many, rows, each):
    rng = np.random.default_rng(10)
    row, column = np.repeat(np.arange(rows), each), rng.integers(0, many, rows * each)
    value, weight, diagonal = rng.normal(size=rows * each), rng.random(rows), 0.1 + rng.random(many)
    right = rng.normal(size=(many, 3))
    whole = np.zeros((rows, many))
    np.add.at(whole, (row, column), value)
    expected = np.linalg.solve(np.diag(diagonal) + whole.T @ (weight[:, None] * whole), right)
    given = graph.Rows.listed(row, column, value, rows, many)
    assert np.allclose(solvers.normal_solved(given, weight, diagonal, right), expected, rtol=0, atol=1e-9)
    assert np.allclose(solvers.normal_solved(given, weight, diagonal, right[:, 0]), expected[:, 0], rtol=0, atol=1e-9)


def test_a_pull_that_holds_nothing_has_no_least():
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        solvers.normal_solved(graph.Rows.listed([0], [0], 1.0, 1, 2), [1.0], [0.0, 0.0], [1.0, 1.0])


def test_a_plane_of_points_has_the_normal_of_the_plane():
    rng = np.random.default_rng(6)
    flat = rng.random((40, 2)) @ np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    assert np.allclose(np.abs(solvers.principal_ways(flat)[2] @ [1, 1, -1]), np.sqrt(3), rtol=0, atol=1e-12)


def _clouds():
    rng = np.random.default_rng(7)
    ball = rng.normal(size=(300, 3))
    lattice = np.argwhere(np.ones((6, 7, 8), bool)) * 0.0013
    carved = lattice[np.linalg.norm(lattice - lattice.mean(axis=0), axis=1) < 0.004]
    return [rng.random((300, 3)), ball / np.linalg.norm(ball, axis=1)[:, None], lattice, carved, lattice[:, ::-1]]


@pytest.mark.parametrize("cloud", _clouds(), ids=["box", "ball", "lattice", "carved", "turned"])
def test_a_hull_holds_what_that_of_qhull_holds(cloud):
    low, high = cloud.min(axis=0), cloud.max(axis=0)
    asked = np.random.default_rng(8).uniform(low - 0.1 * (high - low), high + 0.1 * (high - low), (4000, 3))
    planes, expected = solvers.hull_planes(cloud), ConvexHull(cloud).equations
    assert np.allclose(np.linalg.norm(planes[:, :3], axis=1), 1, rtol=0, atol=1e-12)
    assert (cloud @ planes[:, :3].T + planes[:, 3]).max() < 1e-12
    off = [(asked @ own[:, :3].T + own[:, 3]).max(axis=1) for own in (planes, expected)]
    assert np.allclose(*off, rtol=0, atol=1e-10)


def test_each_column_of_a_grid_is_held_between_the_planes():
    cloud = np.concatenate([np.random.default_rng(11).normal(size=(40, 3)), [[0.0, 0.0, 3.0], [0.0, 3.0, 0.0]]])
    planes = np.concatenate([solvers.hull_planes(cloud), [[1.0, 0.0, 0.0, -0.8], [0.0, 0.0, -1.0, -1.5]]])
    x, y = np.linspace(-2, 2, 41), np.linspace(-2, 2, 33)
    low, high = solvers.columns_between(planes, x, y, 1e-9)
    least, most = np.full((41, 33), -np.inf), np.full((41, 33), np.inf)
    for a, b, c, d in planes:
        over = a * x[:, None] + b * y[None, :] + d
        if abs(c) < 1e-9:
            most[over > 0] = -np.inf
        elif c > 0:
            most = np.minimum(most, -over / c)
        else:
            least = np.maximum(least, -over / c)
    assert np.array_equal(low, least) and np.array_equal(high, most) and (low <= high).any() and (low > high).any()


@pytest.mark.parametrize("cloud", [np.zeros((5, 3)), np.arange(30.0).reshape(10, 3), np.eye(3)])
def test_points_that_span_no_volume_have_no_hull(cloud):
    with pytest.raises(ValueError, match="span a volume"):
        solvers.hull_planes(cloud)


def test_circles_of_different_radii_have_one_axis_even_with_a_stray_point():
    t = np.linspace(-np.pi, np.pi, 48, endpoint=False)
    centre = np.array([0.002, -0.003])
    ring = np.stack([np.cos(t), np.sin(t)], axis=1)
    points = np.vstack([centre + r * ring for r in (0.008, 0.012, 0.017)])
    sections = np.arange(len(points)) // len(t)
    axis = solvers.circle_axis(points, sections, 3, 0.012, 0.0005)
    assert np.linalg.norm(axis - centre) < 1e-10
    points[13] += 0.02
    axis = solvers.circle_axis(points, sections, 3, 0.012, 0.0005)
    assert np.linalg.norm(axis - centre) < 1e-5


def test_a_straight_line_has_no_axis_of_roll():
    points = np.stack([np.arange(1, 13), np.zeros(12)], axis=1)
    with pytest.raises(ValueError, match="could not fit"):
        solvers.circle_axis(points, [0] * len(points), 1, 0.012, 0.0005)
    with pytest.raises(ValueError, match="invalid sections"):
        solvers.circle_axis(points, [1] * len(points), 1, 0.012, 0.0005)


@pytest.mark.parametrize("size", [0, 1, 23, 147])
def test_the_same_sparse_factor_can_solve_many_loads_without_changing_it(size):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(size, size))
    a[rng.uniform(size=a.shape) > 0.05] = 0
    matrix = a.T @ a + np.eye(size)
    i, j = np.nonzero(matrix)
    values = matrix[i, j]
    rows = graph.Rows.summed(np.tile(i, 2), np.tile(j, 2), np.tile(values / 2, 2), size)
    factor = solvers.Factored(rows)
    before = factor.packed.copy()
    for shape in [(size,), (size, 1), (size, 4), (size, 0)]:
        load = rng.normal(size=shape)
        answer = factor.solve(load)
        assert answer.shape == load.shape
        np.testing.assert_allclose(matrix @ answer, load, rtol=2e-12, atol=2e-12)
    assert np.array_equal(before, factor.packed)


def test_the_sparse_factor_refuses_an_unrestrained_direction_or_a_wrong_load():
    rows = graph.Rows.listed([0, 1], [0, 1], [1, 0], 2)
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        solvers.Factored(rows)
    with pytest.raises(ValueError, match="square"):
        solvers.Factored(rows[:1])
    factor = solvers.Factored(graph.Rows.listed([0], [0], [2], 1))
    with pytest.raises(ValueError, match="per row"):
        factor.solve([1, 3])
