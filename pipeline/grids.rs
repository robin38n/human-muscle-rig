mod alike;
mod between;
mod handed;

use alike::run;
use between::{Between, Place, corners, mean};
use handed::{Filled, Given, Real, higher, lower};
use std::array::from_fn;

fn sampled<T: Real>(
    field: &[T],
    shape: &[usize; 3],
    wide: usize,
    at: &[Place],
    edge: bool,
    outside: f64,
    out: &mut [T],
) {
    for (at, out) in at.iter().zip(out.chunks_exact_mut(wide)) {
        if !edge && (0..3).any(|k| !(at[k] >= 0.0 && at[k] <= (shape[k] - 1) as f64)) {
            out.fill(T::rounded(outside));
            continue;
        }
        let cell = from_fn(|k| Between::cells(at[k], shape[k]));
        for (c, out) in out.iter_mut().enumerate() {
            *out = T::rounded(mean(&corners(&field[c..], shape, wide, &cell), &cell));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn singles(
    field: Given<f32>,
    shape: &[usize; 3],
    wide: usize,
    at: Given<[f64; 3]>,
    edge: bool,
    outside: f64,
    mut out: Filled<f32>,
) {
    sampled(&field, shape, wide, &at, edge, outside, &mut out);
}

#[unsafe(no_mangle)]
pub extern "C" fn reals(
    field: Given<f64>,
    shape: &[usize; 3],
    wide: usize,
    at: Given<[f64; 3]>,
    edge: bool,
    outside: f64,
    mut out: Filled<f64>,
) {
    sampled(&field, shape, wide, &at, edge, outside, &mut out);
}

#[unsafe(no_mangle)]
pub extern "C" fn zoomed(
    field: Given<f32>,
    shape: &[usize; 3],
    wanted: Given<bool>,
    fine: &[usize; 3],
    by: usize,
    ahead: &[usize; 3],
    mut out: Filled<f32>,
) {
    let [_, wide, tall] = *fine;
    let centre = |k: usize, cell: usize| ((cell + ahead[k]) as f64 + 0.5) / by as f64 - 0.5;
    let mut out = out.iter_mut();
    for (n, line) in wanted.chunks_exact(tall.max(1)).enumerate() {
        let across = [(0, n / wide), (1, n % wide)].map(|(k, cell)| Between::cells(centre(k, cell), shape[k]));
        for (z, _) in line.iter().enumerate().filter(|(_, wanted)| **wanted) {
            let cell = [across[0], across[1], Between::cells(centre(2, z), shape[2])];
            let value = f32::rounded(mean(&corners(&field, shape, 1, &cell), &cell));
            *out.next().expect("a place for every cell wanted") = value;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn enclosed(
    points: Given<[f64; 3]>,
    planes: Given<[f64; 4]>,
    low: &[f64; 3],
    high: &[f64; 3],
    most: f64,
    mut out: Filled<bool>,
) {
    let fours: Vec<[[f64; 4]; 4]> =
        planes.chunks(4).map(|four| from_fn(|part| from_fn(|k| four.get(k).unwrap_or(&four[0])[part]))).collect();
    for (point, out) in points.iter().zip(out.iter_mut()) {
        let [x, y, z] = *point;
        *out = (0..3).all(|k| point[k] >= low[k] && point[k] <= high[k])
            && fours.iter().all(|[a, b, c, d]| {
                let off: [f64; 4] = from_fn(|k| x * a[k] + y * b[k] + z * c[k] + d[k]);
                off.iter().fold(true, |all, off| all & (*off <= most))
            });
    }
}

fn spread<T: Copy>(field: &mut [T], shape: &[usize; 3], reach: usize, pick: impl Fn(T, T) -> T) {
    for axis in 0..3 {
        let (many, run) = (shape[axis], shape[axis + 1..].iter().product::<usize>());
        if many == 0 || run == 0 {
            return;
        }
        let mut line = Vec::with_capacity(many * run);
        for block in field.chunks_exact_mut(many * run) {
            line.clear();
            line.extend_from_slice(block);
            for shift in (1..reach.min(many - 1) + 1).map(|apart| apart * run) {
                let length = block.len() - shift;
                for (out, other) in block[shift..].iter_mut().zip(&line[..length]) {
                    *out = pick(*out, *other);
                }
                for (out, other) in block[..length].iter_mut().zip(&line[shift..]) {
                    *out = pick(*out, *other);
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn extreme_bytes(shape: &[usize; 3], reach: usize, largest: bool, mut out: Filled<u8>) {
    if largest { spread(&mut out, shape, reach, higher) } else { spread(&mut out, shape, reach, lower) }
}

#[unsafe(no_mangle)]
pub extern "C" fn extreme_reals(shape: &[usize; 3], reach: usize, largest: bool, mut out: Filled<f64>) {
    if largest { spread(&mut out, shape, reach, higher) } else { spread(&mut out, shape, reach, lower) }
}

#[unsafe(no_mangle)]
pub extern "C" fn boxed(label: Given<u16>, shape: &[usize; 3], mut out: Filled<[usize; 6]>) {
    out.fill([usize::MAX, usize::MAX, usize::MAX, 0, 0, 0]);
    let [_, wide, tall] = *shape;
    for (n, line) in label.chunks_exact(tall.max(1)).enumerate() {
        let (x, y) = (n / wide, n % wide);
        let mut z = 0;
        while z < line.len() {
            let end = z + run(line[z], &line[z..]);
            if let Some(held) = (line[z] as usize).checked_sub(1).and_then(|k| out.get_mut(k)) {
                for (k, (low, high)) in [(x, x + 1), (y, y + 1), (z, end)].into_iter().enumerate() {
                    held[k] = held[k].min(low);
                    held[k + 3] = held[k + 3].max(high);
                }
            }
            z = end;
        }
    }
}
