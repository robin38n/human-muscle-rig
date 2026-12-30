mod handed;

use handed::{Filled, Given};
use std::array::from_fn;

const GROUP: usize = 16;
const NOWHERE: Boxes = Boxes { lo: [[f64::MAX; GROUP]; 3], hi: [[f64::MIN; GROUP]; 3] };

type Lanes = [[f64; GROUP]; 3];

#[derive(Clone, Copy)]
struct Boxes {
    lo: Lanes,
    hi: Lanes,
}

impl Boxes {
    fn around(within: &[Self]) -> Vec<Self> {
        let around = |within: &[Self]| {
            let mut out = NOWHERE;
            for (g, within) in within.iter().enumerate() {
                for k in 0..3 {
                    out.lo[k][g] =
                        within.lo[k].iter().fold(f64::MAX, |least, lo| if *lo < least { *lo } else { least });
                    out.hi[k][g] = within.hi[k].iter().fold(f64::MIN, |most, hi| if *hi > most { *hi } else { most });
                }
            }
            out
        };
        within.chunks(GROUP).map(around).collect()
    }

    fn off(&self, p: &[f64; 3], q: &[f64; 3]) -> [f64; GROUP] {
        let mut off = [0.0; GROUP];
        for k in 0..3 {
            for (off, (lo, hi)) in off.iter_mut().zip(self.lo[k].iter().zip(&self.hi[k])) {
                let (below, above) = (lo - q[k], p[k] - hi);
                let far = if below > above { below } else { above };
                *off += if far > 0.0 { far * far } else { 0.0 };
            }
        }
        off
    }

    fn hold(&mut self, at: usize, other: &Self, of: usize) {
        for k in 0..3 {
            self.lo[k][at] = other.lo[k][of];
            self.hi[k][at] = other.hi[k][of];
        }
    }
}

fn from_points(lying: &Lanes, p: &[f64; 3]) -> [f64; GROUP] {
    from_fn(|n| {
        let (x, y, z) = (p[0] - lying[0][n], p[1] - lying[1][n], p[2] - lying[2][n]);
        x * x + y * y + z * z
    })
}

fn apart(p: &[f64; 3], q: &[f64; 3]) -> f64 {
    let (x, y, z) = (p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    x * x + y * y + z * z
}

fn widest(points: &[[f64; 3]]) -> [[f64; 3]; 2] {
    points.iter().fold([[f64::MAX; 3], [f64::MIN; 3]], |[from, to], p| {
        [from_fn(|k| if p[k] < from[k] { p[k] } else { from[k] }), from_fn(|k| if p[k] > to[k] { p[k] } else { to[k] })]
    })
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
    let lying = |order: &[usize]| -> Lanes { from_fn(|k| from_fn(|n| at[order[n.min(order.len() - 1)]][k])) };
    let lying: Vec<Lanes> = order.chunks(GROUP).map(lying).collect();
    let points: Vec<Boxes> = lying.iter().map(|lanes| Boxes { lo: *lanes, hi: *lanes }).collect();
    let groups = Boxes::around(&points);
    let bundles = Boxes::around(&groups);
    let all = widest(&at);
    let (mut guess, mut close) = (order[0] as i64, vec![(0, 0); lying.len() + 1]);
    let mut boxes = vec![NOWHERE; groups.len() + 1];
    for turn in turn.chunks(GROUP) {
        let (mut here, mut best, mut least) = ([[0.0; 3]; GROUP], [-1; GROUP], [0.0; GROUP]);
        for (q, turn) in turn.iter().enumerate() {
            (here[q], best[q]) = (asked[*turn], std::mem::replace(&mut found[*turn], -1));
        }
        let here = &here[..turn.len()];
        let [from, to] = widest(here);
        let off = (0..3).fold(0.0, |sum, k| {
            let (below, above) = (all[0][k] - to[k], from[k] - all[1][k]);
            let far = if below > above { below } else { above };
            sum + if far > 0.0 { far * far } else { 0.0 }
        });
        if off >= reach * reach {
            continue;
        }
        let middle = here.len() / 2;
        let some = if best[middle] >= 0 { 1 } else { 0 };
        for own in [middle..middle + 1, 0..here.len()].into_iter().skip(some) {
            let [from, to] = if own.len() < here.len() { [here[middle]; 2] } else { [from, to] };
            let mut most = 0.0;
            for q in own.clone() {
                if best[q] < 0 {
                    best[q] = guess;
                }
                let off = apart(&here[q], &at[best[q] as usize]);
                (least[q], best[q]) = if off < reach * reach { (off, best[q]) } else { (reach * reach, -1) };
                most = if least[q] > most { least[q] } else { most };
            }
            let mut held = 0;
            for (b, bundle) in bundles.iter().enumerate() {
                for (n, off) in bundle.off(&from, &to).into_iter().enumerate() {
                    if off >= most {
                        continue;
                    }
                    let near = groups[b * GROUP + n].off(&from, &to);
                    for (g, near) in near.into_iter().enumerate() {
                        close[held] = (b * GROUP + n, g);
                        held += usize::from(near < most);
                    }
                }
            }
            for (at, (n, g)) in close[..held].iter().enumerate() {
                boxes[at / GROUP].hold(at % GROUP, &groups[*n], *g);
            }
            for q in own.clone() {
                for (close, boxes) in close[..held].chunks(GROUP).zip(&boxes) {
                    for ((n, g), far) in close.iter().zip(boxes.off(&here[q], &here[q])) {
                        if far >= least[q] {
                            continue;
                        }
                        let group = n * GROUP + g;
                        let near = from_points(&lying[group], &here[q]);
                        if near.iter().fold(false, |nearer, near| nearer | (*near < least[q])) {
                            for (n, near) in near.into_iter().enumerate() {
                                if near < least[q] {
                                    (least[q], best[q]) = (near, order[group * GROUP + n] as i64);
                                }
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
