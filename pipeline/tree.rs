mod handed;

use handed::{Filled, Given};
use std::array::from_fn;

const LEAF: usize = 8;
const DEEPEST: usize = 64;
const SAMPLED: usize = 64;

type Place = [f64; 3];
type Box3 = [Place; 2];
type Lanes = [[f64; LEAF]; 3];

#[inline(always)]
fn apart(p: &Place, q: &Place) -> f64 {
    let (x, y, z) = (p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    x * x + y * y + z * z
}

#[inline(always)]
fn outside([low, high]: &Box3, to: &Place) -> f64 {
    let off: Place = from_fn(|k| (low[k] - to[k]).max(to[k] - high[k]).max(0.0));
    off[0] * off[0] + off[1] * off[1] + off[2] * off[2]
}

struct Split<'a> {
    boxes: &'a mut [Box3],
    places: &'a mut [Lanes],
    ids: &'a mut [[usize; LEAF]],
    points: usize,
}

fn around(places: impl Iterator<Item = Box3>) -> Box3 {
    places.fold([[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]], |[low, high], [from, to]| {
        [
            from_fn(|k| if from[k] < low[k] { from[k] } else { low[k] }),
            from_fn(|k| if to[k] > high[k] { to[k] } else { high[k] }),
        ]
    })
}

impl Split<'_> {
    fn under(&mut self, node: usize, held: &mut [(Place, usize)]) {
        let leaves = self.places.len();
        if node >= leaves {
            self.boxes[node] = around(held.iter().map(|(at, _)| [*at, *at]));
            let (places, ids) = (&mut self.places[node - leaves], &mut self.ids[node - leaves]);
            (*places, *ids) = ([[f64::INFINITY; LEAF]; 3], [self.points; LEAF]);
            for (n, (at, id)) in held.iter().enumerate() {
                for k in 0..3 {
                    places[k][n] = at[k];
                }
                ids[n] = *id;
            }
            return;
        }
        let level = node.ilog2();
        let position = node - (1 << level);
        let from = position * self.points >> level;
        let middle = ((2 * position + 1) * self.points >> (level + 1)) - from;
        let [low, high] = around(held.iter().step_by((held.len() / SAMPLED).max(1)).map(|(at, _)| [*at, *at]));
        let wide: Place = from_fn(|k| high[k] - low[k]);
        let axis = if wide[0] >= wide[1] && wide[0] >= wide[2] {
            0
        } else if wide[1] >= wide[2] {
            1
        } else {
            2
        };
        if middle < held.len() {
            held.select_nth_unstable_by(middle, |a, b| a.0[axis].total_cmp(&b.0[axis]));
        }
        let (first, second) = held.split_at_mut(middle);
        self.under(2 * node, first);
        self.under(2 * node + 1, second);
        self.boxes[node] = around([self.boxes[2 * node], self.boxes[2 * node + 1]].into_iter());
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn split(
    at: Given<[f64; 3]>,
    mut boxes: Filled<[[f64; 3]; 2]>,
    mut places: Filled<[[f64; 8]; 3]>,
    mut ids: Filled<[usize; 8]>,
) {
    let mut held: Vec<(Place, usize)> = at.iter().copied().zip(0..).collect();
    Split { boxes: &mut boxes, places: &mut places, ids: &mut ids, points: at.len() }.under(1, &mut held);
}

struct Tree<'a> {
    boxes: &'a [Box3],
    places: &'a [Lanes],
    ids: &'a [[usize; LEAF]],
}

impl Tree<'_> {
    #[inline(always)]
    fn walk(&self, to: &Place, mut within: f64, mut met: impl FnMut(&[f64; LEAF], usize) -> f64) {
        let leaves = self.places.len();
        let mut open = [(0, 0.0); DEEPEST];
        let (mut many, mut node, mut off) = (0, 1, outside(&self.boxes[1], to));
        loop {
            if off <= within {
                if node < leaves {
                    let (left, right) = (2 * node, 2 * node + 1);
                    let (a, b) = (outside(&self.boxes[left], to), outside(&self.boxes[right], to));
                    let ((near, first), far) = if b < a { ((right, b), (left, a)) } else { ((left, a), (right, b)) };
                    open[many] = far;
                    many += usize::from(far.1 <= within);
                    (node, off) = (near, first);
                    continue;
                }
                let lanes = &self.places[node - leaves];
                let mut squared = [0.0; LEAF];
                for k in 0..3 {
                    for (squared, at) in squared.iter_mut().zip(&lanes[k]) {
                        *squared += (at - to[k]) * (at - to[k]);
                    }
                }
                if squared.iter().fold(false, |any, squared| any | (*squared <= within)) {
                    within = met(&squared, node - leaves);
                }
            }
            if many == 0 {
                return;
            }
            many -= 1;
            (node, off) = open[many];
        }
    }

    fn place(&self, leaf: usize, lane: usize) -> Place {
        from_fn(|k| self.places[leaf][k][lane])
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nearest(
    boxes: Given<[[f64; 3]; 2]>,
    places: Given<[[f64; 8]; 3]>,
    ids: Given<[usize; 8]>,
    points: usize,
    asked: Given<[f64; 3]>,
    many: usize,
    reach: f64,
    mut found: Filled<usize>,
    mut squared: Filled<f64>,
) {
    let tree = Tree { boxes: &boxes, places: &places, ids: &ids };
    let beyond = reach * reach;
    let mut last: Option<(Place, usize)> = None;
    for ((to, found), squared) in asked.iter().zip(found.chunks_exact_mut(many)).zip(squared.chunks_exact_mut(many)) {
        found.fill(points);
        squared.fill(beyond);
        if let Some((at, id)) = last
            && apart(&at, to) < beyond
        {
            (found[0], squared[0]) = (id, apart(&at, to));
        }
        let mut best = None;
        tree.walk(to, squared[many - 1], |near, leaf| {
            for (lane, (near, id)) in near.iter().zip(&tree.ids[leaf]).enumerate() {
                let mut n = many - 1;
                if *near < beyond && (*near < squared[n] || (*near == squared[n] && *id < found[n])) {
                    while n > 0 && (*near < squared[n - 1] || (*near == squared[n - 1] && *id < found[n - 1])) {
                        (squared[n], found[n]) = (squared[n - 1], found[n - 1]);
                        n -= 1;
                    }
                    (squared[n], found[n]) = (*near, *id);
                    if many == 1 {
                        best = Some((leaf, lane));
                    }
                }
            }
            squared[many - 1]
        });
        if let Some((leaf, lane)) = best {
            last = Some((tree.place(leaf, lane), found[0]));
        }
        for (squared, found) in squared.iter_mut().zip(found) {
            if *found == points {
                *squared = f64::INFINITY;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn within(
    boxes: Given<[[f64; 3]; 2]>,
    places: Given<[[f64; 8]; 3]>,
    ids: Given<[usize; 8]>,
    points: usize,
    asked: Given<[f64; 3]>,
    reach: f64,
    later: bool,
    mut first: Filled<usize>,
    mut found: Filled<usize>,
) -> usize {
    let tree = Tree { boxes: &boxes, places: &places, ids: &ids };
    let beyond = reach * reach;
    let (mut many, mut here) = (0, Vec::new());
    first[0] = 0;
    for (n, to) in asked.iter().enumerate() {
        here.clear();
        let from = if later { n + 1 } else { 0 };
        tree.walk(to, beyond, |near, leaf| {
            for (near, id) in near.iter().zip(&tree.ids[leaf]) {
                if *near <= beyond && *id >= from && *id < points {
                    here.push(*id);
                }
            }
            beyond
        });
        here.sort_unstable();
        if let Some(room) = found.get_mut(many..many + here.len()) {
            room.copy_from_slice(&here);
        }
        many += here.len();
        first[n + 1] = many;
    }
    many
}
