mod handed;

use handed::{Filled, Given};
use std::array::from_fn;

const AIR: u8 = 0;
const TISSUE: u8 = 1;
const OUTSIDE: u8 = 2;
const WAYS: [(usize, bool); 5] = [(0, false), (1, true), (1, false), (2, true), (2, false)];

fn looks_out(state: &[u8], shape: &[usize; 3], (axis, forward): (usize, bool), seen: &mut [bool]) {
    let after: usize = shape[axis + 1..].iter().product();
    let (long, before) = (shape[axis], state.len() / after / shape[axis]);
    let mut next = vec![OUTSIDE; after];
    for slab in 0..before {
        next.fill(OUTSIDE);
        for step in 0..long {
            let along = if forward { long - 1 - step } else { step };
            let from = (slab * long + along) * after;
            for ((next, state), seen) in next.iter_mut().zip(&state[from..]).zip(&mut seen[from..from + after]) {
                *seen |= *next == OUTSIDE;
                *next = if *state == AIR { *next } else { *state };
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn probed(
    start: Given<[f64; 3]>,
    way: Given<[f64; 3]>,
    depth: Given<f64>,
    within: Given<i64>,
    label: Given<u16>,
    shape: &[usize; 3],
    lo: &[i64; 3],
    h: f64,
    wall: Given<bool>,
    under: Given<i64>,
    mut met: Filled<i64>,
) {
    for ((start, way), met) in start.iter().zip(way.iter()).zip(met.iter_mut()) {
        *met = 0;
        for (depth, within) in depth.iter().zip(within.iter()) {
            let mut at: [f64; 3] = from_fn(|k| start[k] + way[k] * depth);
            at[0] = -at[0].abs();
            let cell: [usize; 3] = from_fn(|k| (at[k] / h - lo[k] as f64).floor() as i64 as usize);
            let held = (0..3).all(|k| cell[k] < shape[k]);
            let here = if held { usize::from(label[(cell[0] * shape[1] + cell[1]) * shape[2] + cell[2]]) } else { 0 };
            if wall[here] {
                break;
            }
            *met |= under[here] & within;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn enclosed(
    state: Given<u8>,
    shape: &[usize; 3],
    deep: Given<bool>,
    nearest: Given<usize>,
    mut out: Filled<bool>,
) {
    let mut seen = vec![false; state.len()];
    for way in WAYS {
        looks_out(&state, shape, way, &mut seen);
    }
    let [_, wide, tall] = *shape;
    let cell = |flat: usize| [flat / (wide * tall), flat / tall % wide, flat % tall];
    for (from, out) in out.iter_mut().enumerate() {
        *out = false;
        if !deep[from] || seen[from] {
            continue;
        }
        let (start, end) = (cell(from).map(|at| at as f64), cell(nearest[from]).map(|at| at as f64));
        let way: [f64; 3] = from_fn(|k| end[k] - start[k]);
        let long = (way[0] * way[0] + way[1] * way[1] + way[2] * way[2]).sqrt();
        let way = way.map(|way| way / long);
        *out = (1..).map(f64::from).take_while(|step| *step < long).any(|step| {
            let [x, y, z]: [usize; 3] = from_fn(|k| (start[k] + way[k] * step).round_ties_even() as usize);
            state[(x * wide + y) * tall + z] == TISSUE
        });
    }
}
