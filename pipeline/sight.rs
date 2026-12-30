mod handed;

use handed::{Filled, Given};
use std::array::from_fn;

fn place(cell: [i64; 3], shape: &[usize; 3]) -> Option<usize> {
    let [x, y, z] = cell.map(|side| side as usize);
    (x < shape[0] && y < shape[1] && z < shape[2]).then_some((x * shape[1] + y) * shape[2] + z)
}

#[unsafe(no_mangle)]
pub extern "C" fn sight(
    at: Given<[f64; 3]>,
    way: &[f64; 3],
    steps: usize,
    shape: &[usize; 3],
    tissue: Given<bool>,
    inside: Given<bool>,
    mut seen: Filled<f64>,
) {
    let deep = shape[0] as i64;
    let blocked = |at: &[f64; 3]| {
        let mut at = *at;
        for _ in 0..steps {
            at = from_fn(|k| at[k] + way[k]);
            let [x, y, z] = at.map(|side| side.round_ties_even() as i64);
            match place([if x >= deep { 2 * deep - 1 - x } else { x }, y, z], shape) {
                Some(here) if inside[here] && tissue[here] => return true,
                Some(here) if inside[here] => (),
                _ => return false,
            }
        }
        false
    };
    for (at, seen) in at.iter().zip(seen.iter_mut()) {
        *seen = f64::from(!blocked(at));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn beside(
    points: Given<[f64; 3]>,
    ways: Given<[f64; 3]>,
    volume: Given<bool>,
    shape: &[usize; 3],
    lo: &[i64; 3],
    h: f64,
    mut found: Filled<bool>,
) {
    for (point, found) in points.iter().zip(found.iter_mut()) {
        *found = ways.iter().any(|way| {
            let at = [-(point[0] + way[0]).abs(), point[1] + way[1], point[2] + way[2]];
            let cell = from_fn(|k| (at[k] / h - lo[k] as f64).floor() as i64);
            place(cell, shape).is_some_and(|here| volume[here])
        });
    }
}
