import pickle

import numpy as np
import pytest

from pipeline import anchors, bodies, carry, motionfile, native, pose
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
mod shapes;
mod tiles;
mod touching;

use bounded::Problem;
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
"""


@pytest.fixture(scope="module")
def figures():
    def figure(body, data):
        m, light = (pickle.loads((build_of(body) / f"{name}.pkl").read_bytes()) for name in ("model", "lite"))
        motion = pose.Motion(m.skeleton, [data], pose.Body(m), anchors.load(m.skeleton))
        return carry.Figure(m, light, motion)

    his = motionfile.load(motionfile.examples(BODIES[0]))
    return figure(BODIES[0], his), figure(
        "female", {**carry.sized(his, bodies.load("female")["stature"]), "body": "female"}
    )


@pytest.fixture(scope="module")
def around(tmp_path_factory):
    home = tmp_path_factory.mktemp("fitting")
    (home / "around.rs").write_text(KERNEL)
    return native.compiled("around", "around", home)


@made
@pytest.mark.parametrize("name", ["deep_lunge", "side_split", "glute_bridge", "wall_sit", "pancake"])
def test_no_small_change_brings_a_fitted_pose_closer(figures, around, name):
    him, her = figures
    seen = carry.touches(him, [name], [], keyed=set())
    fit = carry.Fit(her, seen, [name], bodies.load("female")["stature"], him.sk.offsets[0])
    rng, many = np.random.default_rng(0), len(fit.x)
    unit = np.r_[np.tile([np.radians(1)] * 3 + [0.01] * 3, len(seen)), np.ones(len(fit.free))]
    sizes = np.repeat([1.0, 0.1, 0.01, 0.001], 100)
    ways = np.r_[np.zeros((1, many)), sizes[:, None] * unit * rng.normal(size=(len(sizes), many))]
    costs = np.empty(len(ways))
    laid = pose.figure(her.sk), her.rules.laid, her.mass.laid, *her.tiles
    around(*laid, fit._task(), ways, costs)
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
    him, her = figures
    size, fits = bodies.load("female")["stature"], []
    for by in (0.0, 1e-9):
        own, other = (figure.playing(shaken(figure.motion, by)) for figure in figures)
        seen = carry.touches(own, [name], [], keyed=set())
        fit = carry.Fit(other, seen, [name], size, him.sk.offsets[0])
        fits.append((fit.solve()[0], fit.x))
    assert fits[1][1] == pytest.approx(fits[0][1], abs=1e-5)
    assert {j: set(own) for j, own in fits[0][0].items()} == {j: set(own) for j, own in fits[1][0].items()}
