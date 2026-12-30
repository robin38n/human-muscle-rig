mod between;
mod handed;

use between::{Between, Place, corners, mean};
use handed::{Given, Shared};
use std::array::from_fn;

const GOES_ON: f64 = 0.7;

#[unsafe(no_mangle)]
pub extern "C" fn along(
    field: Given<f32>,
    shape: &[usize; 3],
    index: Given<i64>,
    cells: &[usize; 3],
    wide: usize,
    ways: Given<[f64; 3]>,
    at: Given<[i64; 3]>,
    weight: Given<f64>,
    total: Shared<f64>,
    from: usize,
    to: usize,
) {
    let total = unsafe { total.part_of_this_thread_alone(from, to - from) };
    let cell = |at: [usize; 3]| index[(at[0] / wide * cells[1] + at[1] / wide) * cells[2] + at[2] / wide];
    for (at, total) in at[from..to].iter().zip(total) {
        let first = ways[cell(at.map(|k| k as usize)) as usize];
        for sign in [1.0, -1.0] {
            let (mut place, mut way): (Place, Place) = (at.map(|k| k as f64), first.map(|w| sign * w));
            for weight in &weight[1..] {
                place = from_fn(|k| place[k] + way[k]);
                let between = from_fn(|k| Between::cells(place[k], shape[k]));
                let read = mean(&corners(&field, shape, 1, &between), &between) as f32;
                *total += weight * f64::from(read);
                let rounded = |k: usize| place[k].round_ties_even().clamp(0.0, (shape[k] - 1) as f64) as usize;
                let there = cell(from_fn(rounded));
                if there >= 0 {
                    let on = ways[there as usize];
                    let turn = on[0] * way[0] + on[1] * way[1] + on[2] * way[2];
                    if turn.abs() > GOES_ON {
                        way = on.map(|w| w * turn.signum());
                    }
                }
            }
        }
    }
}
