mod handed;

use handed::{Filled, Given, added_as_scipy_rounds};
use std::array::from_fn;

fn product<const NUMBERS: usize>(
    first: &[i32],
    column: &[i32],
    value: &[f64],
    matrices: &[[f64; 3]],
    out: &mut [[f64; 3]],
) {
    let (points, (matrices, _)) = (first.len() - 1, matrices.as_flattened().as_chunks::<NUMBERS>());
    for (n, span) in first.windows(2).enumerate() {
        let (mut sum, span) = ([0.0; NUMBERS], span[0] as usize..span[1] as usize);
        for (column, value) in column[span.clone()].iter().zip(&value[span]) {
            let row = &matrices[*column as usize];
            sum = from_fn(|k| added_as_scipy_rounds(sum[k], *value, row[k]));
        }
        for (out, sum) in out.chunks_exact_mut(points).zip(sum.as_chunks().0) {
            out[n] = *sum;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn posed(
    first: Given<i32>,
    column: Given<i32>,
    value: Given<f64>,
    matrices: Given<[f64; 3]>,
    mut out: Filled<[f64; 3]>,
) {
    match out.len().checked_div(first.len() - 1) {
        None => {}
        Some(1) => product::<3>(&first, &column, &value, &matrices, &mut out),
        Some(8) => product::<24>(&first, &column, &value, &matrices, &mut out),
        Some(frames) => panic!("{frames} frames at once"),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn skinned(
    points: Given<[f64; 3]>,
    joints: Given<usize>,
    weights: Given<f64>,
    matrices: Given<[[f64; 4]; 3]>,
    mut out: Filled<[f64; 3]>,
) {
    let held = joints.len() / points.len().max(1);
    let carried = joints.chunks_exact(held.max(1)).zip(weights.chunks_exact(held.max(1)));
    for ((out, [x, y, z]), (joints, weights)) in out.iter_mut().zip(points.iter()).zip(carried) {
        *out = joints.iter().zip(weights).fold([0.0; 3], |sum, (joint, weight)| {
            let rows = &matrices[*joint];
            let moved = rows.map(|[a, b, c, d]| added_as_scipy_rounds(a * x, c, *z) + (b * y + d));
            from_fn(|k| sum[k] + weight * moved[k])
        });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn shifted(
    points: Given<usize>,
    moves: Given<[f64; 3]>,
    shares: Given<f64>,
    joints: Given<i32>,
    weights: Given<f64>,
    matrices: Given<[[f64; 4]; 3]>,
    mut out: Filled<[f64; 3]>,
) {
    if points.is_empty() || shares.is_empty() {
        return;
    }
    let n = out.len() / shares.len();
    let width = joints.len() / n;
    let bones = matrices.len() / shares.len();
    for (&point, d) in points.iter().zip(moves.iter()) {
        for (frame, &share) in shares.iter().enumerate() {
            if share == 0.0 {
                continue;
            }
            let mut add = [0.; 3];
            for index in point * width..(point + 1) * width {
                let m = &matrices[frame * bones + joints[index] as usize];
                for h in 0..3 {
                    let step = weights[index] * d[h];
                    for j in 0..3 {
                        add[j] = added_as_scipy_rounds(add[j], step, m[j][h]);
                    }
                }
            }
            for j in 0..3 {
                out[frame * n + point][j] += share * add[j];
            }
        }
    }
}
