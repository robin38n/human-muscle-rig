mod between;
mod handed;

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
        for part in line.chunk_by(|a, b| a == b) {
            let end = z + part.len();
            if let Some(held) = (part[0] as usize).checked_sub(1).and_then(|k| out.get_mut(k)) {
                for (k, (low, high)) in [(x, x + 1), (y, y + 1), (z, end)].into_iter().enumerate() {
                    held[k] = held[k].min(low);
                    held[k + 3] = held[k + 3].max(high);
                }
            }
            z = end;
        }
    }
}
