mod between;
mod handed;

use between::{Between, Place, corners, mean};
use handed::{Filled, Given, added_as_scipy_rounds};
use std::array::from_fn;

fn crossed(a: &Place, b: &Place) -> Place {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: &Place, b: &Place) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn read(field: &[f64], shape: &[usize; 3], at: Place) -> f64 {
    if (0..3).any(|k| at[k] < 0.0 || at[k] > (shape[k] - 1) as f64) {
        return 0.0;
    }
    let cells = from_fn(|k| Between::cells(at[k], shape[k]));
    mean(&corners(field, shape, 1, &cells), &cells)
}

#[unsafe(no_mangle)]
pub extern "C" fn limbs(
    trunk: Given<[f64; 3]>,
    rest: Given<[f64; 3]>,
    first: Given<i32>,
    joint: Given<i32>,
    share: Given<f64>,
    matrices: Given<[[f64; 4]; 4]>,
    points: Given<[f64; 3]>,
    nearest: Given<i64>,
    field: Given<f64>,
    shape: &[usize; 3],
    low: &[f64; 3],
    corner: &[f64; 3],
    spacing: f64,
    turning: f64,
    tie: f64,
    mut depth: Filled<f64>,
    mut turned: Filled<bool>,
) {
    for (n, near) in nearest.iter().enumerate().filter(|(_, near)| **near >= 0) {
        let near = *near as usize;
        let held = first[near] as usize..first[near + 1] as usize;
        let turn = joint[held.clone()].iter().zip(&share[held]).fold([[0.0; 3]; 3], |turn, (joint, share)| {
            let matrix = &matrices[*joint as usize];
            from_fn(|r| from_fn(|c| added_as_scipy_rounds(turn[r][c], *share, matrix[r][c])))
        });
        let [x, y, z]: [Place; 3] = from_fn(|c| from_fn(|r| turn[r][c]));
        let off = from_fn(|k| points[n][k] - trunk[near][k]);
        let across = [crossed(&y, &z), crossed(&z, &x), crossed(&x, &y)];
        let whole = dot(&x, &across[0]);
        let back = across.map(|row| dot(&row, &off) / whole);
        let distance = dot(&off, &off).sqrt();
        turned[n] = (dot(&back, &back).sqrt() - distance).abs() < turning * distance + tie;
        if turned[n] {
            let at = from_fn(|k| (rest[near][k] + back[k]) / spacing - low[k] - 0.5 - corner[k]);
            depth[n] = read(&field, shape, at);
        }
    }
}
