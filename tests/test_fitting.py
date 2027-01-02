import pickle

import numpy as np
import pytest

from pipeline import anchors, bodies, carry, motionfile, native, pose, refit
from pipeline.paths import BODIES, build_of

made = pytest.mark.skipif(
    not all((build_of(body) / f"{name}.pkl").exists() for body in BODIES for name in ("model", "lite")),
    reason="build both bodies first",
)

KERNEL = """mod algebra;
mod bounded;
mod figure;
mod fitting;
mod handed;
mod morphs;
mod shapes;
mod tiles;
mod touching;

use bounded::{Model, Problem};
use figure::{Figure, Masses, Rules};
use fitting::{Fit, Task};
use handed::{Filled, Given, higher, lower};
use tiles::Skin;

#[unsafe(no_mangle)]
pub extern "C" fn around(
    figure: &Figure,
    rules: &Rules,
    masses: &Masses,
    skin: &Skin,
    light: &Skin,
    task: &Task,
    ways: Given<f64>,
    mut costs: Filled<f64>,
) {
    let mut fit = Fit::of(figure, rules, masses, (skin, light), task);
    fit.solve();
    let (x, roots) = (fit.x.clone(), fit.roots());
    for (cost, way) in costs.iter_mut().zip(ways.chunks_exact(x.len())) {
        let mut there: Vec<f64> = x.iter().zip(way).map(|(x, way)| x + way).collect();
        for (x, [low, high]) in there[roots..].iter_mut().zip(task.ends.iter()) {
            *x = lower(higher(*x, *low), *high);
        }
        *cost = fit.cost(&there);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn leaning(
    figure: &Figure,
    rules: &Rules,
    masses: &Masses,
    skin: &Skin,
    light: &Skin,
    task: &Task,
    x: Given<f64>,
    mut exact: Filled<f64>,
    mut measured: Filled<f64>,
) {
    let mut fit = Fit::of(figure, rules, masses, (skin, light), task);
    let mut model = Model::of(x.len());
    fit.cost(&x);
    fit.slopes_there(&mut model);
    exact.iter_mut().zip(model.here().0).for_each(|(exact, way)| *exact = -way);
    for (k, measured) in measured.iter_mut().enumerate() {
        let mut beside = |step: f64| {
            let mut there = x.to_vec();
            there[k] += step;
            fit.cost(&there)
        };
        let step = if k < fit_roots(task) { 1e-7 } else { 1e-5 };
        *measured = (beside(step) - beside(-step)) / (2.0 * step);
    }
}

fn fit_roots(task: &Task) -> usize {
    6 * task.turns.len()
}
"""


@pytest.fixture(scope="module")
def figures():
    def figure(body, data):
        m, light = (pickle.loads((build_of(body) / f"{name}.pkl").read_bytes()) for name in ("model", "lite"))
        motion = pose.Motion(m.skeleton, [data], pose.Body(m), anchors.load(m.skeleton))
        return refit.Figure(m, light, motion)

    his = motionfile.load(motionfile.examples(BODIES[0]))
    return figure(BODIES[0], his), figure(
        "female", {**carry.sized(his, bodies.load("female")["stature"]), "body": "female"}
    )


@pytest.fixture(scope="module")
def around(tmp_path_factory):
    home = tmp_path_factory.mktemp("fitting")
    (home / "around.rs").write_text(KERNEL)
    return lambda function, *given: native.compiled("around", function, home)(*given)


def fit_of(name, him, her):
    seen = refit.touches(him, [name], [], keyed=set())
    return refit.Fit(her, seen, [name], bodies.load("female")["stature"], him.sk.offsets[0])


def laid(figure):
    return pose.figure(figure.sk), figure.rules.laid, figure.mass.laid, *figure.tiles


@made
@pytest.mark.parametrize("name", ["deep_lunge", "chin_up_mid", "handstand", "wall_sit"])
def test_the_slopes_of_a_fit_are_those_of_its_cost(figures, around, name):
    fit, rng = fit_of(name, *figures), np.random.default_rng(2)
    x = np.r_[1e-3 * rng.normal(size=6 * len(fit.seen)), 0.5 * rng.normal(size=len(fit.free))]
    exact, measured = np.empty(len(x)), np.empty(len(x))
    around("leaning", *laid(figures[1]), fit._task(), x, exact, measured)
    assert np.abs(exact).max() > 1
    assert exact == pytest.approx(measured, rel=1e-3, abs=1e-4 * np.abs(measured).max())


@made
@pytest.mark.parametrize("name", ["deep_lunge", "side_split", "glute_bridge", "wall_sit", "pancake"])
def test_no_small_change_brings_a_fitted_pose_closer(figures, around, name):
    fit = fit_of(name, *figures)
    rng, many = np.random.default_rng(0), len(fit.x)
    unit = np.r_[np.tile([np.radians(1)] * 3 + [0.01] * 3, len(fit.seen)), np.ones(len(fit.free))]
    sizes = np.repeat([1.0, 0.1, 0.01, 0.001], 100)
    ways = np.r_[np.zeros((1, many)), sizes[:, None] * unit * rng.normal(size=(len(sizes), many))]
    costs = np.empty(len(ways))
    around("around", *laid(figures[1]), fit._task(), ways, costs)
    assert 0 < costs[0] < costs[1:].min() * (1 + 1e-9), name


def shaken(motion, by):
    rng = np.random.default_rng(1)

    def moved(own):
        return {r: v + by * rng.uniform(-1, 1) if isinstance(v, (int, float)) else v for r, v in own.items()}

    return motion.replaced({
        name: {k: own if k in motionfile.NOT_ANGLES else moved(own) for k, own in spec.items()}
        for name, spec in motion.poses.items()
    })  # fmt: skip


@made
@pytest.mark.parametrize("name", ["side_split", "wall_sit", "handstand", "front_split", "chin_up_mid"])
def test_a_shake_far_below_the_last_digit_changes_no_angle(figures, name):
    fits = []
    for by in (0.0, 1e-9):
        fit = fit_of(name, *(figure.playing(shaken(figure.motion, by)) for figure in figures))
        fits.append((fit.solve()[0], fit.x))
    assert fits[1][1] == pytest.approx(fits[0][1], abs=1e-5)
    assert {j: set(own) for j, own in fits[0][0].items()} == {j: set(own) for j, own in fits[1][0].items()}
