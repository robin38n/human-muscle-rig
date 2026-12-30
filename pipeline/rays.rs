mod crossings;
mod handed;

use crossings::{EVERYWHERE, Points};
use handed::{Filled, Given};
use std::cmp::Reverse;

#[unsafe(no_mangle)]
pub extern "C" fn cast(
    across: Given<f64>,
    faces: Given<[usize; 3]>,
    first: &[i64; 2],
    wide: usize,
    bits: u32,
    mut there: Filled<i64>,
    mut back: Filled<i64>,
) {
    let (there, back) = (&mut *there, &mut *back);
    let every = |_, _| true;
    Points::of(&across).each(&faces, EVERYWHERE, true, every, |crossing| {
        let (n, depth, behind) = (crossing.face as i64, crossing.depth * 2, i64::from(crossing.behind));
        let line = (i64::from(crossing.i) - first[0]) * wide as i64 + i64::from(crossing.j) - first[1];
        let (there, back) = (&mut there[line as usize], &mut back[line as usize]);
        *there = (((depth + behind) << bits) + n).min(*there);
        *back = (((1 - depth - behind) << bits) + n).min(*back);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn pictured(
    across: Given<f64>,
    faces: Given<[usize; 3]>,
    first: &[i64; 2],
    wide: usize,
    mut out: Filled<i64>,
) {
    let mut nearest = vec![(i64::MAX, Reverse(0)); out.len()];
    let every = |_, _| true;
    Points::of(&across).each(&faces, EVERYWHERE, true, every, |crossing| {
        let line = (i64::from(crossing.i) - first[0]) * wide as i64 + i64::from(crossing.j) - first[1];
        let (nearest, out) = (&mut nearest[line as usize], &mut out[line as usize]);
        let here = (crossing.depth, Reverse(crossing.face + if crossing.first { 0 } else { faces.len() }));
        if here < *nearest {
            (*nearest, *out) = (here, crossing.face as i64);
        }
    });
}
