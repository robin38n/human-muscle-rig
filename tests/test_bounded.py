from itertools import product

import numpy as np
import pytest

from pipeline import native

KERNEL = """mod algebra;
mod bounded;
mod handed;

use algebra::{add, dot};
use bounded::{Ends, Model, Problem, least};
use handed::{Filled, Given, higher};

struct Waves<'a> {
    rows: &'a [f64],
    right: &'a [f64],
    sides: &'a [f64],
    reach: &'a [f64],
    ends: Ends<'a>,
    bent: f64,
    deepest_only: bool,
    x: Vec<f64>,
    outside: bool,
}

impl Waves<'_> {
    fn off(&self) -> Vec<f64> {
        let along = self.rows.chunks_exact(self.x.len()).map(|row| dot(row, &self.x));
        along.zip(self.right).map(|(t, right)| t + self.bent * (2.0 * t).sin() - right).collect()
    }

    fn past(&self) -> Vec<f64> {
        self.sides.chunks_exact(self.x.len()).zip(self.reach).map(|(row, reach)| dot(row, &self.x) - reach).collect()
    }
}

impl Problem for Waves<'_> {
    fn cost(&mut self, x: &[f64]) -> f64 {
        self.x.copy_from_slice(x);
        let ends = self.ends.low.iter().zip(self.ends.high);
        self.outside |= x.iter().zip(ends).any(|(x, (low, high))| x < low || x > high);
        let past = self.past().into_iter().map(|past| higher(past, 0.0));
        let both = |a: f64, b: f64| if self.deepest_only { higher(a, b * b) } else { a + b * b };
        0.5 * (dot(&self.off(), &self.off()) + past.fold(0.0, both))
    }

    fn slopes_there(&mut self, model: &mut Model) {
        let many = self.x.len();
        for (row, off) in self.rows.chunks_exact(many).zip(self.off()) {
            let t = 2.0 * dot(row, &self.x);
            let own: Vec<f64> = row.iter().map(|r| r * (1.0 + 2.0 * self.bent * t.cos())).collect();
            add(&mut model.pull, off, &own);
            for k in 0..many {
                add(&mut model.gram[k * many..][..many], own[k], &own);
                add(&mut model.curve[k * many..][..many], -4.0 * off * self.bent * t.sin() * row[k], row);
            }
        }
        for (k, (row, past)) in self.sides.chunks_exact(many).zip(self.past()).enumerate() {
            let beside = self.deepest_only && k > 0;
            if beside { model.or_deeper(past) } else { model.side(past) }.copy_from_slice(row);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn waves(
    rows: Given<f64>,
    right: Given<f64>,
    sides: Given<f64>,
    reach: Given<f64>,
    low: Given<f64>,
    high: Given<f64>,
    bent: f64,
    deepest_only: bool,
    most: usize,
    mut x: Filled<f64>,
    mut found: Filled<f64>,
) -> bool {
    let many = x.len();
    let ends = || Ends { low: &low, high: &high };
    let mut problem = Waves {
        rows: &rows,
        right: &right,
        sides: &sides,
        reach: &reach,
        ends: ends(),
        bent,
        deepest_only,
        x: vec![0.0; many],
        outside: false,
    };
    let ended = least(&mut problem, &ends(), &mut x, most);
    found.copy_from_slice(&[ended.cost, ended.asked as f64]);
    problem.outside
}
"""
STRAIGHT, WAVY = 0.0, 0.25
NONE = np.zeros((0, 4)), np.zeros(0)


@pytest.fixture(scope="module")
def least(tmp_path_factory):
    home = tmp_path_factory.mktemp("bounded")
    (home / "waves.rs").write_text(KERNEL)
    kernel = native.compiled("waves", "waves", home)

    def run(A, b, low, high, bent=STRAIGHT, sides=NONE, deepest_only=False, most=100, start=0.0):
        x, found = np.full(A.shape[1], start), np.zeros(2)
        outside = kernel(A, b, *sides, low, high, bent, deepest_only, most, x, found)
        assert not outside, "asked beyond the ends"
        return x, found[0], int(found[1])

    return run


def problem(seed, wide=4):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(wide + 3, wide)) * 10.0 ** rng.uniform(-1, 1, wide)
    return A, 3 * rng.normal(size=wide + 3), -rng.uniform(0.01, 1, wide), rng.uniform(0.01, 1, wide)


def cost_at(A, b, x, sides=NONE):
    return 0.5 * (np.sum((A @ x - b) ** 2) + np.sum(np.maximum(sides[0] @ x - sides[1], 0) ** 2))


def lowest(A, b, low, high, sides=NONE):
    best = np.inf
    for ends in product((None, low, high), repeat=A.shape[1]):
        for broken in product((False, True), repeat=len(sides[1])):
            rows, right = np.r_[A, sides[0][list(broken)]], np.r_[b, sides[1][list(broken)]]
            x = np.array([0.0 if end is None else end[k] for k, end in enumerate(ends)])
            free = [end is None for end in ends]
            x[free] = np.linalg.lstsq(rows[:, free], right - rows @ x, rcond=None)[0]
            if (x >= low).all() and (x <= high).all():
                best = min(best, cost_at(A, b, x, sides))
    return best


def far_ends(wide=4):
    return np.full(wide, -np.inf), np.full(wide, np.inf)


@pytest.mark.parametrize("seed", range(12))
def test_no_place_within_the_ends_is_lower(least, seed):
    A, b, low, high = problem(seed)
    x, cost, _ = least(A, b, low, high)
    assert (x >= low).all() and (x <= high).all()
    assert cost == pytest.approx(cost_at(A, b, x), rel=1e-12)
    assert cost <= lowest(A, b, low, high) * (1 + 1e-9)


@pytest.mark.parametrize("seed", range(12))
def test_a_side_counts_only_where_it_is_broken(least, seed):
    (A, b, low, high), rng = problem(seed), np.random.default_rng(seed)
    sides = 5 * rng.normal(size=(4, 4)), rng.normal(size=4)
    _, cost, asked = least(A, b, low, high, sides=sides)
    assert cost == pytest.approx(lowest(A, b, low, high, sides), rel=1e-9) and asked <= 3


@pytest.mark.parametrize("seed", range(6))
def test_of_sides_that_belong_together_only_the_deepest_counts(least, seed):
    (A, b, low, high), rng = problem(seed), np.random.default_rng(seed)
    G, h = 5 * rng.normal(size=(6, 4)), -np.abs(rng.normal(size=6))
    x, cost, asked = least(A, b, low, high, sides=(G, h), deepest_only=True)

    def at(x):
        return 0.5 * (np.sum((A @ x - b) ** 2) + max(0, (G @ x - h).max()) ** 2)

    assert cost == pytest.approx(at(x), rel=1e-12) and asked <= 4
    for size in (1e-1, 1e-2, 1e-3, 1e-4):
        for way in rng.normal(size=(200, 4)):
            assert at(np.clip(x + size * way, low, high)) > cost * (1 - 1e-6)


def test_without_ends_it_is_the_least_squares_of_numpy(least):
    A, b, *_ = problem(3)
    x, *_ = least(A, b, *far_ends())
    assert x == pytest.approx(np.linalg.lstsq(A, b, rcond=None)[0], rel=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_a_wavy_problem_ends_where_no_small_step_leads_lower(least, seed):
    A, b, low, high = problem(seed)
    x, cost, asked = least(A, b, low, high, WAVY)
    assert asked < 30
    rng = np.random.default_rng(0)
    for size in (1e-3, 1e-5):
        for way in rng.normal(size=(300, 4)):
            t = A @ np.clip(x + size * way, low, high)
            assert 0.5 * np.sum((t + WAVY * np.sin(2 * t) - b) ** 2) > cost * (1 - 1e-9)


def test_numbers_that_a_problem_leaves_open_keep_it_from_nothing(least):
    A, b, *_ = problem(4)
    A[:, 1], A[:, 2] = A[:, 0], 0.0
    x, cost, _ = least(A, b, *far_ends())
    assert np.isfinite(x).all() and x[2] == 0.0
    assert cost == pytest.approx(cost_at(A, b, np.linalg.lstsq(A, b, rcond=None)[0]), rel=1e-6)


@pytest.mark.parametrize("most", [1, 2, 5])
def test_it_asks_no_more_often_than_it_may(least, most):
    A, b, low, high = problem(7)
    assert least(A, b, low, high, WAVY, most=most)[2] <= most


def test_a_start_beyond_the_ends_is_brought_within(least):
    A, b, low, high = problem(9)
    x, cost, _ = least(A, b, low, high, start=50.0)
    assert (x <= high).all() and cost <= lowest(A, b, low, high) * (1 + 1e-9)


def test_the_same_problem_ends_on_the_same_bytes(least):
    given = *problem(11), WAVY
    assert least(*given)[0].tobytes() == least(*given)[0].tobytes()
