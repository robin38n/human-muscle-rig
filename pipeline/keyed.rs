mod handed;

use handed::{Filled, Given};
use std::array::from_fn;

const FLAT: f64 = 1e-9;

fn summed<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (a, b)| sum + a * b)
}

fn worst(errors: impl Iterator<Item = f64>) -> (usize, f64) {
    errors.enumerate().fold((0, f64::NEG_INFINITY), |most, (i, error)| if error > most.1 { (i, error) } else { most })
}

fn turned(values: &[[f64; 4]], a: usize, b: usize) -> (usize, f64) {
    let (from, mut to) = (values[a], values[b]);
    let dot = summed(&from, &to);
    if dot < 0.0 {
        to = to.map(|x| -x);
    }
    let theta = dot.abs().clamp(0.0, 1.0).acos();
    let sine = theta.sin();
    worst((a + 1..b).map(|i| {
        let t = (i - a) as f64 / (b - a) as f64;
        let (left, right) =
            if sine < FLAT { (1.0 - t, t) } else { (((1.0 - t) * theta).sin() / sine, (t * theta).sin() / sine) };
        let between: [f64; 4] = from_fn(|k| left * from[k] + right * to[k]);
        let length = summed(&between, &between).sqrt();
        let near = summed(&between.map(|x| x / length), &values[i]).abs().clamp(0.0, 1.0);
        (2.0 * near.acos()).to_degrees()
    }))
}

fn moved(values: &[[f64; 3]], a: usize, b: usize) -> (usize, f64) {
    let (from, to) = (values[a], values[b]);
    worst((a + 1..b).map(|i| {
        let t = (i - a) as f64 / (b - a) as f64;
        let off: [f64; 3] = from_fn(|k| from[k] + (to[k] - from[k]) * t - values[i][k]);
        summed(&off, &off).sqrt()
    }))
}

fn halved(bound: f64, kept: &mut [bool], error: impl Fn(usize, usize) -> (usize, f64)) {
    let last = kept.len() - 1;
    (kept[0], kept[last]) = (true, true);
    let mut todo = vec![(0, last)];
    while let Some((a, b)) = todo.pop() {
        if b - a < 2 {
            continue;
        }
        let (i, most) = error(a, b);
        if most > bound {
            let middle = a + 1 + i;
            kept[middle] = true;
            todo.extend([(a, middle), (middle, b)]);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn aligned(mut values: Filled<[f64; 4]>) {
    for i in 1..values.len() {
        if summed(&values[i], &values[i - 1]) < 0.0 {
            values[i] = values[i].map(|x| -x);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rotations(values: Given<[f64; 4]>, bound: f64, mut kept: Filled<bool>) {
    halved(bound, &mut kept, |a, b| turned(&values, a, b));
}

#[unsafe(no_mangle)]
pub extern "C" fn places(values: Given<[f64; 3]>, bound: f64, mut kept: Filled<bool>) {
    halved(bound, &mut kept, |a, b| moved(&values, a, b));
}

#[unsafe(no_mangle)]
pub extern "C" fn shares(values: Given<f64>, bound: f64, mut kept: Filled<bool>) {
    let columns = values.len() / kept.len();
    let row = |i: usize| &values[i * columns..][..columns];
    halved(bound, &mut kept, |a, b| {
        let (from, to) = (row(a), row(b));
        worst((a + 1..b).map(|i| {
            let t = (i - a) as f64 / (b - a) as f64;
            from.iter().zip(to).zip(row(i)).fold(0.0_f64, |most, ((x, y), z)| most.max((x + (y - x) * t - z).abs()))
        }))
    });
}
