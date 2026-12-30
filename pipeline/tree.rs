mod handed;

use handed::{Filled, Given, higher, lower};
use std::array::from_fn;

const LEAF: usize = 8;
const DEEPEST: usize = 64;
const SAMPLED: usize = 64;
const SLACK: f64 = 1e-9;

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

type Corners = [[[f64; LEAF]; 3]; 3];

#[unsafe(no_mangle)]
pub extern "C" fn enclose(
    ids: Given<[usize; 8]>,
    corner: Given<[[f64; 3]; 3]>,
    mut boxes: Filled<[[f64; 3]; 2]>,
    mut lanes: Filled<[[[f64; 8]; 3]; 3]>,
) {
    for (leaf, (held, lanes)) in ids.iter().zip(lanes.iter_mut()).enumerate() {
        *lanes = [[[0.0; LEAF]; 3]; 3];
        for (lane, face) in held.iter().enumerate() {
            if let Some(corner) = corner.get(*face) {
                for (c, at) in corner.iter().enumerate() {
                    for k in 0..3 {
                        lanes[c][k][lane] = at[k];
                    }
                }
            }
        }
        let corners = held.iter().filter_map(|face| corner.get(*face)).flatten();
        let [low, high] = around(corners.map(|at| [*at, *at]));
        boxes[ids.len() + leaf] = [low.map(|low| low - SLACK), high.map(|high| high + SLACK)];
    }
    for node in (1..ids.len()).rev() {
        boxes[node] = around([boxes[2 * node], boxes[2 * node + 1]].into_iter());
    }
}

struct Ray {
    from: Place,
    inverse: Place,
    axes: [usize; 3],
    shear: [f64; 3],
}

impl Ray {
    fn along(from: Place, way: Place) -> Self {
        let long = (way[0] * way[0] + way[1] * way[1] + way[2] * way[2]).sqrt();
        let way = way.map(|way| way / long);
        let deep = (1..3).fold(0, |deep, k| if way[k].abs() > way[deep].abs() { k } else { deep });
        let axes = [(deep + 1) % 3, (deep + 2) % 3, deep];
        let shear = [way[axes[0]] / way[deep], way[axes[1]] / way[deep], 1.0 / way[deep]];
        Self { from, inverse: way.map(|way| 1.0 / way), axes, shear }
    }

    #[inline(always)]
    fn enters(&self, [low, high]: &Box3, until: f64) -> f64 {
        let (mut enters, mut leaves) = (0.0, until);
        for k in 0..3 {
            let (a, b) = ((low[k] - self.from[k]) * self.inverse[k], (high[k] - self.from[k]) * self.inverse[k]);
            (enters, leaves) = (higher(enters, lower(a, b)), lower(leaves, higher(a, b)));
        }
        if enters <= leaves { enters } else { f64::INFINITY }
    }

    #[inline(always)]
    fn strikes(&self, corners: &Corners, best: f64) -> f64 {
        let [x, y, z] = self.axes;
        let mut along = [f64::INFINITY; LEAF];
        let sheared: [[[f64; LEAF]; 3]; 3] = from_fn(|c| {
            let up: [f64; LEAF] = from_fn(|n| corners[c][z][n] - self.from[z]);
            [
                from_fn(|n| corners[c][x][n] - self.from[x] - self.shear[0] * up[n]),
                from_fn(|n| corners[c][y][n] - self.from[y] - self.shear[1] * up[n]),
                from_fn(|n| self.shear[2] * up[n]),
            ]
        });
        let [a, b, c] = &sheared;
        for (n, along) in along.iter_mut().enumerate() {
            let u = c[0][n] * b[1][n] - c[1][n] * b[0][n];
            let v = a[0][n] * c[1][n] - a[1][n] * c[0][n];
            let w = b[0][n] * a[1][n] - b[1][n] * a[0][n];
            let whole = u + v + w;
            let met = (u * a[2][n] + v * b[2][n] + w * c[2][n]) / whole;
            let inside = ((u >= 0.0) & (v >= 0.0) & (w >= 0.0)) | ((u <= 0.0) & (v <= 0.0) & (w <= 0.0));
            if inside & (whole != 0.0) & (met >= 0.0) {
                *along = met;
            }
        }
        along.iter().fold(best, |best, along| lower(*along, best))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn struck(
    boxes: Given<[[f64; 3]; 2]>,
    lanes: Given<[[[f64; 8]; 3]; 3]>,
    from: Given<[f64; 3]>,
    way: Given<[f64; 3]>,
    reach: f64,
    mut along: Filled<f64>,
) {
    let leaves = lanes.len();
    let mut open = [(0, 0.0); DEEPEST];
    for ((from, way), along) in from.iter().zip(way.iter()).zip(along.iter_mut()) {
        let ray = Ray::along(*from, *way);
        let (mut many, mut best) = (0, reach);
        let (mut node, mut off) = (1, ray.enters(&boxes[1], best));
        loop {
            if off < best {
                if node < leaves {
                    let (left, right) = (2 * node, 2 * node + 1);
                    let (a, b) = (ray.enters(&boxes[left], best), ray.enters(&boxes[right], best));
                    let ((near, first), far) = if b < a { ((right, b), (left, a)) } else { ((left, a), (right, b)) };
                    open[many] = far;
                    many += usize::from(far.1 < best);
                    (node, off) = (near, first);
                    continue;
                }
                best = ray.strikes(&lanes[node - leaves], best);
            }
            if many == 0 {
                break;
            }
            many -= 1;
            (node, off) = open[many];
        }
        *along = if best < reach { best } else { f64::INFINITY };
    }
}
