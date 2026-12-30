mod crossings;
mod handed;

use crossings::{EVERYWHERE, Points};
use handed::{Filled, Given};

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
    let (mut nearest, points) = (vec![i64::MAX; out.len()], across.len() / 3);
    let begins = |face: usize, axis: usize| {
        faces[face].map(|corner| across[axis * points + corner].ceil() as i32).into_iter().min()
    };
    let every = |_, _| true;
    Points::of(&across).each(&faces, EVERYWHERE, true, every, |crossing| {
        let line = (i64::from(crossing.i) - first[0]) * wide as i64 + i64::from(crossing.j) - first[1];
        let (nearest, out) = (&mut nearest[line as usize], &mut out[line as usize]);
        let later = |face: usize| ((begins(face, 0), begins(face, 1)) != (Some(crossing.i), Some(crossing.j)), face);
        if crossing.depth < *nearest || crossing.depth == *nearest && later(crossing.face) > later(*out as usize) {
            (*nearest, *out) = (crossing.depth, crossing.face as i64);
        }
    });
}
