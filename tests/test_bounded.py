from itertools import product

import numpy as np
import pytest

from pipeline import native

KERNEL = """mod algebra;
mod bounded;
mod handed;

use algebra::{add, dot};
use bounded::{Ends, Problem, least};
use handed::{Filled, Given};

struct Waves<'a> {
    rows: &'a [f64],
    right: &'a [f64],
    ends: Ends<'a>,
    bent: f64,
    x: Vec<f64>,
    off: Vec<f64>,
    outside: bool,
}

impl Problem for Waves<'_> {
    fn cost(&mut self, x: &[f64]) -> f64 {
        self.x.copy_from_slice(x);
        let ends = self.ends.low.iter().zip(self.ends.high);
        self.outside |= x.iter().zip(ends).any(|(x, (low, high))| x < low || x > high);
        for (off, (row, right)) in self.off.iter_mut().zip(self.rows.chunks_exact(x.len()).zip(self.right)) {
            let t = dot(row, x);
            *off = t + self.bent * (2.0 * t).sin() - right;
        }
        0.5 * dot(&self.off, &self.off)
    }

    fn slopes_there(&mut self, gram: &mut [f64], pull: &mut [f64]) {
        gram.fill(0.0);
        pull.fill(0.0);
        for (row, off) in self.rows.chunks_exact(self.x.len()).zip(&self.off) {
            let much = 1.0 + 2.0 * self.bent * (2.0 * dot(row, &self.x)).cos();
            let own: Vec<f64> = row.iter().map(|r| r * much).collect();
            add(pull, *off, &own);
            for (much, column) in own.iter().zip(gram.chunks_exact_mut(own.len())) {
                add(column, *much, &own);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn waves(
    rows: Given<f64>,
    right: Given<f64>,
    low: Given<f64>,
    high: Given<f64>,
    bent: f64,
    most: usize,
    mut x: Filled<f64>,
    mut found: Filled<f64>,
) -> bool {
    let (many, off) = (x.len(), vec![0.0; right.len()]);
    let ends = || Ends { low: &low, high: &high };
    let mut problem = Waves { rows: &rows, right: &right, ends: ends(), bent, x: vec![0.0; many], off, outside: false };
    let ended = least(&mut problem, &ends(), &mut x, most);
    found.copy_from_slice(&[ended.cost, ended.asked as f64]);
    problem.outside
}
"""
STRAIGHT, WAVY = 0.0, 0.25


@pytest.fixture(scope="module")
def least(tmp_path_factory):
    home = tmp_path_factory.mktemp("bounded")
    (home / "waves.rs").write_text(KERNEL)
    kernel = native.compiled("waves", "waves", home)

    def run(A, b, low, high, bent=STRAIGHT, most=100, start=0.0):
        x, found = np.full(A.shape[1], start), np.empty(2)
        assert not kernel(A, b, low, high, bent, most, x, found), "asked beyond the ends"
        return x, found[0], int(found[1])

    return run


def problem(seed, wide=4):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(wide + 3, wide)) * 10.0 ** rng.uniform(-1, 1, wide)
    return A, 3 * rng.normal(size=wide + 3), -rng.uniform(0.01, 1, wide), rng.uniform(0.01, 1, wide)


def cost_at(A, b, x):
    return 0.5 * np.sum((A @ x - b) ** 2)


def lowest(A, b, low, high):
    best = np.inf
    for sides in product((None, low, high), repeat=A.shape[1]):
        x = np.array([0.0 if side is None else side[k] for k, side in enumerate(sides)])
        free = [side is None for side in sides]
        x[free] = np.linalg.lstsq(A[:, free], b - A @ x, rcond=None)[0]
        if (x >= low).all() and (x <= high).all():
            best = min(best, cost_at(A, b, x))
    return best


@pytest.mark.parametrize("seed", range(12))
def test_no_place_within_the_ends_is_lower(least, seed):
    A, b, low, high = problem(seed)
    x, cost, _ = least(A, b, low, high)
    assert (x > low).all() and (x < high).all()
    assert cost == pytest.approx(cost_at(A, b, x), rel=1e-12)
    assert cost <= lowest(A, b, low, high) * (1 + 1e-3)


def test_without_ends_it_is_the_least_squares_of_numpy(least):
    A, b, low, _ = problem(3)
    nowhere = np.full(len(low), np.inf)
    x, *_ = least(A, b, -nowhere, nowhere)
    assert cost_at(A, b, x) == pytest.approx(cost_at(A, b, np.linalg.lstsq(A, b, rcond=None)[0]), rel=1e-6)


def test_a_wavy_problem_ends_where_no_small_step_leads_lower(least):
    A, b, low, high = problem(5)
    x, cost, _ = least(A, b, low, high, WAVY)
    rng = np.random.default_rng(0)
    for _ in range(300):
        there = np.clip(x + 1e-3 * rng.normal(size=len(x)), low, high)
        t = A @ there
        assert 0.5 * np.sum((t + WAVY * np.sin(2 * t) - b) ** 2) > cost * (1 - 1e-3)


def test_numbers_that_a_problem_leaves_open_keep_it_from_nothing(least):
    A, b, low, _ = problem(4)
    A[:, 1], A[:, 2] = A[:, 0], 0.0
    nowhere = np.full(len(low), np.inf)
    x, cost, _ = least(A, b, -nowhere, nowhere)
    assert np.isfinite(x).all() and x[2] == 0.0
    assert cost == pytest.approx(cost_at(A, b, np.linalg.lstsq(A, b, rcond=None)[0]), rel=1e-6)


@pytest.mark.parametrize("most", [1, 2, 5])
def test_it_asks_no_more_often_than_it_may(least, most):
    A, b, low, high = problem(7)
    assert least(A, b, low, high, WAVY, most)[2] <= most


def test_a_start_beyond_the_ends_is_brought_within(least):
    A, b, low, high = problem(9)
    x, cost, _ = least(A, b, low, high, start=50.0)
    assert (x < high).all() and cost <= lowest(A, b, low, high) * (1 + 1e-3)


def test_the_same_problem_ends_on_the_same_bytes(least):
    given = *problem(11), WAVY
    assert least(*given)[0].tobytes() == least(*given)[0].tobytes()
