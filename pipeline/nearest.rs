mod handed;

use handed::{Filled, Given, higher, lower};
use std::array::from_fn;

const GROUP: usize = 16;
const ROUNDING: f64 = 1e-6;

type Place = [f64; 3];
type Lanes = [[f32; GROUP]; 3];

#[derive(Clone, Copy)]
struct Boxes {
    lo: Lanes,
    hi: Lanes,
}

const NOWHERE: Boxes = Boxes { lo: [[f32::INFINITY; GROUP]; 3], hi: [[f32::NEG_INFINITY; GROUP]; 3] };

fn fold(lanes: &[f32; GROUP], one: fn(f32, f32) -> f32) -> f32 {
    let four: [f32; 4] = from_fn(|n| one(one(lanes[n], lanes[n + 4]), one(lanes[n + 8], lanes[n + 12])));
    one(one(four[0], four[1]), one(four[2], four[3]))
}

fn bits(is: impl Fn(usize) -> bool) -> u32 {
    (0..GROUP).fold(0, |bits, n| bits | u32::from(is(n)) << n)
}

fn each(mut bits: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let n = bits.trailing_zeros() as usize;
        bits &= bits.wrapping_sub(1);
        (n < 32).then_some(n)
    })
}

impl Boxes {
    fn of_points(at: &[Place], order: &[usize]) -> Self {
        let mut out = NOWHERE;
        for (n, point) in order.iter().enumerate() {
            for (k, at) in at[*point].iter().enumerate() {
                (out.lo[k][n], out.hi[k][n]) = (*at as f32, *at as f32);
            }
        }
        out
    }

    fn around(within: &[Self]) -> Self {
        let mut out = NOWHERE;
        for (n, within) in within.iter().enumerate() {
            for k in 0..3 {
                (out.lo[k][n], out.hi[k][n]) = (fold(&within.lo[k], lower), fold(&within.hi[k], higher));
            }
        }
        out
    }

    fn hold(&mut self, at: usize, other: &Self, of: usize) {
        for k in 0..3 {
            (self.lo[k][at], self.hi[k][at]) = (other.lo[k][of], other.hi[k][of]);
        }
    }

    fn nearer(&self, from: &[f32; 3], to: &[f32; 3], than: f32) -> u32 {
        let mut off = [0.0; GROUP];
        for k in 0..3 {
            for (off, (lo, hi)) in off.iter_mut().zip(self.lo[k].iter().zip(&self.hi[k])) {
                let far = (lo - to[k]).max(from[k] - hi).max(0.0);
                *off += far * far;
            }
        }
        bits(|n| off[n] < than)
    }

    fn points_nearer(&self, to: &[f32; 3], than: f32) -> u32 {
        let mut off = [0.0; GROUP];
        for k in 0..3 {
            off.iter_mut().zip(&self.lo[k]).for_each(|(off, at)| *off += (at - to[k]) * (at - to[k]));
        }
        bits(|n| off[n] < than)
    }
}

fn apart(p: &Place, q: &Place) -> f64 {
    let (x, y, z) = (p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    x * x + y * y + z * z
}

#[unsafe(no_mangle)]
pub extern "C" fn nearest(
    at: Given<[f64; 3]>,
    order: Given<usize>,
    asked: Given<[f64; 3]>,
    turn: Given<usize>,
    reach: f64,
    mut found: Filled<i64>,
) {
    let Some(first) = order.first() else { return found.fill(-1) };
    let mut tree: Vec<Vec<Boxes>> = vec![order.chunks(GROUP).map(|order| Boxes::of_points(&at, order)).collect()];
    while tree.len() < 2 || tree[tree.len() - 1].len() > 1 {
        tree.push(tree[tree.len() - 1].chunks(GROUP).map(Boxes::around).collect());
    }
    let all = Boxes::around(&tree[tree.len() - 1]);
    let widest = all.lo.iter().chain(&all.hi).map(|side| f64::from(side[0].abs())).fold(0.0, higher);
    let (mut guess, mut open, mut close) = (*first as i64, Vec::new(), Vec::new());
    let mut boxes = vec![NOWHERE; tree[0].len() / GROUP + 1];
    for turn in turn.chunks(GROUP) {
        let (mut here, mut best, mut least) = ([[0.0; 3]; GROUP], [-1; GROUP], [0.0; GROUP]);
        for (q, turn) in turn.iter().enumerate() {
            (here[q], best[q]) = (asked[*turn], std::mem::replace(&mut found[*turn], -1));
        }
        let here = &here[..turn.len()];
        let from: Place = from_fn(|k| here.iter().fold(f64::MAX, |least, here| lower(here[k], least)));
        let to: Place = from_fn(|k| here.iter().fold(f64::MIN, |most, here| higher(here[k], most)));
        let margin = ROUNDING * from.iter().chain(&to).fold(widest, |most, k| higher(k.abs(), most));
        let bound = |least: f64| (least.sqrt() * (1.0 + ROUNDING) + margin).powi(2) as f32;
        let single = |at: &Place| at.map(|k| k as f32);
        if all.nearer(&single(&from), &single(&to), bound(reach * reach)) == 0 {
            continue;
        }
        let middle = here.len() / 2;
        let some = if best[middle] >= 0 { 1 } else { 0 };
        for own in [middle..middle + 1, 0..here.len()].into_iter().skip(some) {
            let (from, to) = if own.len() < here.len() { (&here[middle], &here[middle]) } else { (&from, &to) };
            let mut most = 0.0;
            for q in own.clone() {
                if best[q] < 0 {
                    best[q] = guess;
                }
                let off = apart(&here[q], &at[best[q] as usize]);
                (least[q], best[q]) = if off < reach * reach { (off, best[q]) } else { (reach * reach, -1) };
                most = higher(least[q], most);
            }
            let (from, to, most) = (single(from), single(to), bound(most));
            close.clear();
            close.push(0);
            for boxes in tree[1..].iter().rev() {
                std::mem::swap(&mut open, &mut close);
                close.clear();
                for n in &open {
                    close.extend(each(boxes[*n].nearer(&from, &to, most)).map(|under| n * GROUP + under));
                }
            }
            for (at, group) in close.iter().enumerate() {
                boxes[at / GROUP].hold(at % GROUP, &tree[1][group / GROUP], group % GROUP);
            }
            for q in own.clone() {
                let (to, mut than) = (single(&here[q]), bound(least[q]));
                for (close, boxes) in close.chunks(GROUP).zip(&boxes) {
                    for g in each(boxes.nearer(&to, &to, than) & (u32::MAX >> (32 - close.len()))) {
                        for n in each(tree[0][close[g]].points_nearer(&to, than)) {
                            let point = order[close[g] * GROUP + n];
                            let near = apart(&here[q], &at[point]);
                            if near < least[q] || (near == least[q] && (point as i64) < best[q]) {
                                (least[q], best[q], than) = (near, point as i64, bound(near));
                            }
                        }
                    }
                }
            }
            if best[own.end - 1] >= 0 {
                guess = best[own.end - 1];
            }
        }
        for (turn, best) in turn.iter().zip(best) {
            found[*turn] = best;
        }
    }
}
