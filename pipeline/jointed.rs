mod figure;
mod handed;

use figure::{Figure, Rules, Space, Turn, dot};
use handed::{Filled, Given};

#[unsafe(no_mangle)]
pub extern "C" fn worlds(
    figure: &Figure,
    turns: Given<[f64; 4]>,
    roots: Given<[f64; 3]>,
    mut out: Filled<[[f64; 4]; 4]>,
) {
    let joints = figure.joints();
    for ((world, turns), root) in out.chunks_exact_mut(joints).zip(turns.chunks_exact(joints)).zip(roots.iter()) {
        figure.world(turns, root, world);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn moved(figure: &Figure, joint: usize, turns: Given<[f64; 4]>, mut world: Filled<[[f64; 4]; 4]>) {
    figure.moved(figure.below(joint), &turns, &mut world);
}

#[unsafe(no_mangle)]
pub extern "C" fn unbound(figure: &Figure, worlds: Given<[[f64; 4]; 4]>, mut out: Filled<[[f64; 4]; 4]>) {
    let joints = figure.joints();
    for (worlds, out) in worlds.chunks_exact(joints).zip(out.chunks_exact_mut(joints)) {
        for ((world, position), out) in worlds.iter().zip(figure.positions.iter()).zip(out) {
            *out = *world;
            for row in &mut out[..3] {
                row[3] -= dot(&[row[0], row[1], row[2]], position);
            }
        }
    }
}

fn each<'a>(
    figure: &Figure,
    rows: &'a mut [f64],
    wide: usize,
    q: &'a mut [Turn],
) -> impl Iterator<Item = (&'a mut [f64], &'a mut [Turn])> {
    rows.chunks_exact_mut(wide).zip(q.chunks_exact_mut(figure.joints()))
}

#[unsafe(no_mangle)]
pub extern "C" fn composed(figure: &Figure, mut angles: Filled<f64>, mut q: Filled<[f64; 4]>) {
    for (angles, q) in each(figure, &mut angles, figure.columns(), &mut q) {
        for (joint, q) in q.iter_mut().enumerate() {
            *q = figure.composed(joint, angles);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn driven(figure: &Figure, mut angles: Filled<f64>, mut q: Filled<[f64; 4]>) {
    for (angles, q) in each(figure, &mut angles, figure.columns(), &mut q) {
        figure.driven(angles, q);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn eased(figure: &Figure, joints: Given<usize>, mut q: Filled<[f64; 4]>) {
    for q in q.chunks_exact_mut(figure.joints()) {
        figure.eased_of(q, |joint| joints.contains(&joint));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn measured(figure: &Figure, rules: &Rules, mut rows: Filled<f64>) {
    for row in rows.chunks_exact_mut(rules.columns(figure)) {
        rules.measure(figure, row);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn excess(figure: &Figure, rules: &Rules, level: usize, mut rows: Filled<f64>, mut out: Filled<f64>) {
    let mut space = Space::of(figure);
    for (row, out) in rows.chunks_exact_mut(rules.columns(figure)).zip(out.chunks_exact_mut(rules.terms())) {
        rules.excess(figure, row, level, &mut space, out);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn named(figure: &Figure, rules: &Rules, q: Given<[f64; 4]>, mut rows: Filled<f64>) {
    let readings = rules.readings(figure);
    for (row, q) in rows.chunks_exact_mut(rules.columns(figure)).zip(q.chunks_exact(figure.joints())) {
        rules.named(figure, &readings, q, row);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn excess_of(
    figure: &Figure,
    rules: &Rules,
    rows: Given<f64>,
    q: Given<[f64; 4]>,
    mut out: Filled<f64>,
) {
    let mut space = Space::of(figure);
    let given = rows.chunks_exact(rules.columns(figure)).zip(q.chunks_exact(figure.joints()));
    for ((row, q), out) in given.zip(out.chunks_exact_mut(rules.terms())) {
        rules.excess_of(figure, row, q, &mut space, out);
    }
}
