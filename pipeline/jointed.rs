mod algebra;
mod figure;
mod handed;

use figure::{Figure, LIMIT, Rules, Space, Turn, dot, read_back};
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
pub extern "C" fn decomposed(
    axes: Given<[f64; 3]>,
    ends: Given<[f64; 2]>,
    turns: Given<[f64; 4]>,
    mut out: Filled<f64>,
) {
    for (turn, out) in turns.iter().zip(out.chunks_exact_mut(axes.len())) {
        read_back(&axes, *turn, &ends, out);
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

struct Judge<'a> {
    figure: &'a Figure<'a>,
    rules: &'a Rules<'a>,
    space: Space,
    row: Vec<f64>,
    past: Vec<f64>,
}

impl<'a> Judge<'a> {
    fn of(figure: &'a Figure, rules: &'a Rules) -> Self {
        let (row, past) = (vec![0.0; rules.columns(figure)], vec![0.0; rules.terms()]);
        Self { figure, rules, space: Space::of(figure), row, past }
    }

    fn past(&mut self, row: &[f64], level: usize) -> &[f64] {
        self.row.copy_from_slice(row);
        self.rules.excess(self.figure, &mut self.row, level, &mut self.space, &mut self.past);
        &self.past
    }
}

const SLACK: f64 = 1e-6;
const STEP: f64 = 1.5;
const CLOSE: f64 = 1e-3;
const FINER: usize = 16;

#[unsafe(no_mangle)]
pub extern "C" fn room(
    figure: &Figure,
    rules: &Rules,
    column: usize,
    level: usize,
    ends: &[f64; 2],
    mut row: Filled<f64>,
    mut out: Filled<f64>,
) {
    let (mut judge, now) = (Judge::of(figure, rules), row[column]);
    let most: Vec<f64> = judge.past(&row, level).iter().map(|past| past.max(0.0) + SLACK).collect();
    let mut free = |value: f64| {
        row[column] = value;
        judge.past(&row, level).iter().zip(&most).all(|(past, most)| past <= most)
    };
    for (out, end) in out.iter_mut().zip([ends[0].min(now), ends[1].max(now)]) {
        let (mut from, mut to, mut steps) = (now, end, ((end - now).abs() / STEP).ceil() as usize);
        *out = loop {
            let at = |k: usize| if k == steps { to } else { from + (to - from) * k as f64 / steps as f64 };
            let Some(stop) = (1..=steps).find(|k| !free(at(*k))) else { break to };
            (from, to, steps) = (at(stop - 1), at(stop), FINER);
            if (to - from).abs() < CLOSE {
                break from;
            }
        };
    }
}

const ROUNDS: usize = 60;
const NUDGE: f64 = 0.25;
const NOTHING: f64 = 1e-12;
const METRES: f64 = 1000.0;
const INSIDE: f64 = 0.05;
const RIDGE: f64 = 1e-6;
const FURTHEST: f64 = 10.0;

#[unsafe(no_mangle)]
pub extern "C" fn settled(figure: &Figure, rules: &Rules, kept: Given<bool>, mut row: Filled<f64>) -> bool {
    let mut judge = Judge::of(figure, rules);
    let moving = rules.ranged.iter().zip(rules.ends.iter()).filter(|(column, _)| !kept[**column]);
    let moving: Vec<(usize, [f64; 2])> = moving.map(|(column, ends)| (*column, ends[LIMIT])).collect();
    for (column, [low, high]) in &moving {
        row[*column] = row[*column].clamp(*low, *high);
    }
    let contacts = rules.terms() - rules.pairs.len();
    for _ in 0..ROUNDS {
        let past = judge.past(&row, LIMIT).to_vec();
        let bad: Vec<usize> = (0..past.len()).filter(|term| past[*term] > SLACK).collect();
        if bad.is_empty() {
            return true;
        }
        let sizes: Vec<f64> = bad.iter().map(|term| if *term < contacts { 1.0 } else { METRES }).collect();
        let mut slopes = Vec::with_capacity(moving.len() * bad.len());
        for (column, _) in &moving {
            let now = row[*column];
            row[*column] = now + NUDGE;
            let nudged = judge.past(&row, LIMIT);
            slopes.extend(bad.iter().zip(&sizes).map(|(term, size)| {
                let change = nudged[*term] - past[*term];
                if change.abs() > NOTHING && change.is_finite() { change / NUDGE * size } else { 0.0 }
            }));
            row[*column] = now;
        }
        let many = bad.len();
        let mut grip = vec![0.0; many * many];
        for ((_, [low, high]), slopes) in moving.iter().zip(slopes.chunks_exact(many)) {
            let give = (high - low) * (high - low);
            for (grip, a) in grip.chunks_exact_mut(many).zip(slopes).filter(|(_, a)| **a != 0.0) {
                grip.iter_mut().zip(slopes).for_each(|(grip, b)| *grip += give * a * b);
            }
        }
        let trace: f64 = (0..many).map(|k| grip[k * many + k]).sum();
        if trace == 0.0 {
            return false;
        }
        (0..many).for_each(|k| grip[k * many + k] += RIDGE * trace);
        let mut pull: Vec<f64> = bad.iter().zip(&sizes).map(|(term, size)| past[*term] * size + INSIDE).collect();
        if !algebra::cholesky(&mut grip, many) {
            return false;
        }
        algebra::solve(&grip, &mut pull);
        for ((column, [low, high]), slopes) in moving.iter().zip(slopes.chunks_exact(many)) {
            let step: f64 = slopes.iter().zip(&pull).map(|(slope, pull)| slope * pull).sum();
            let step = (step * (high - low) * (high - low)).clamp(-FURTHEST, FURTHEST);
            row[*column] = (row[*column] - step).clamp(*low, *high);
        }
    }
    false
}
