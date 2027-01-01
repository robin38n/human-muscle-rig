mod handed;

use handed::{Filled, Given, higher, lower};
use std::array::from_fn;

const LEAF: usize = 8;
const DEEPEST: usize = 64;
const SAMPLED: usize = 64;
const SLACK: f64 = 1e-9;
const EQUAL: f64 = 1e-12;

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

    #[inline(always)]
    fn one(&self, to: &Place, beyond: f64, points: usize, last: &mut Option<(Place, usize)>) -> (usize, f64) {
        let (mut found, mut squared) = (points, beyond);
        if let Some((at, id)) = *last {
            let distance = apart(&at, to);
            if distance < beyond {
                (found, squared) = (id, distance);
            }
        }
        let mut best = None;
        self.walk(to, squared, |near, leaf| {
            for (lane, (&d, &id)) in near.iter().zip(&self.ids[leaf]).enumerate() {
                if d < squared || (d == squared && id < found && d < beyond) {
                    (found, squared) = (id, d);
                    best = Some((leaf, lane));
                }
            }
            squared
        });
        if let Some((leaf, lane)) = best {
            *last = Some((self.place(leaf, lane), found));
        }
        (found, if found == points { f64::INFINITY } else { squared })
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
    if many == 1 {
        let mut last = None;
        for ((to, id), distance) in asked.iter().zip(found.iter_mut()).zip(squared.iter_mut()) {
            (*id, *distance) = tree.one(to, beyond, points, &mut last);
        }
        return;
    }
    for ((to, found), squared) in asked.iter().zip(found.chunks_exact_mut(many)).zip(squared.chunks_exact_mut(many)) {
        found.fill(points);
        squared.fill(beyond);
        tree.walk(to, squared[many - 1], |near, leaf| {
            for (near, id) in near.iter().zip(&tree.ids[leaf]) {
                let mut n = many - 1;
                if *near < beyond && (*near < squared[n] || (*near == squared[n] && *id < found[n])) {
                    while n > 0 && (*near < squared[n - 1] || (*near == squared[n - 1] && *id < found[n - 1])) {
                        (squared[n], found[n]) = (squared[n - 1], found[n - 1]);
                        n -= 1;
                    }
                    (squared[n], found[n]) = (*near, *id);
                }
            }
            squared[many - 1]
        });
        for (squared, found) in squared.iter_mut().zip(found) {
            if *found == points {
                *squared = f64::INFINITY;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sampled(
    boxes: Given<[[f64; 3]; 2]>,
    places: Given<[[f64; 8]; 3]>,
    ids: Given<[usize; 8]>,
    points: usize,
    asked: Given<[f64; 3]>,
    reach: f64,
    mut at: Filled<[f64; 3]>,
    mut squared: Filled<f64>,
) {
    let tree = Tree { boxes: &boxes, places: &places, ids: &ids };
    let mut last = None;
    for ((to, site), distance) in asked.iter().zip(at.iter_mut()).zip(squared.iter_mut()) {
        let (id, d) = tree.one(to, reach * reach, points, &mut last);
        *distance = d;
        *site = if id < points { last.unwrap().0 } else { [f64::NAN; 3] };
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
    points: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    mut ids: Filled<[usize; 8]>,
    mut boxes: Filled<[[f64; 3]; 2]>,
    mut lanes: Filled<[[[f64; 8]; 3]; 3]>,
) {
    let corners = |face: usize| faces[face].map(|corner| points[corner]);
    let mut held: Vec<(Place, usize)> = (0..faces.len())
        .map(|face| {
            let [a, b, c] = corners(face);
            (from_fn(|k| (a[k] + b[k] + c[k]) / 3.0), face)
        })
        .collect();
    let mut places = vec![[[0.0; LEAF]; 3]; ids.len()];
    Split { boxes: &mut boxes, places: &mut places, ids: &mut ids, points: faces.len() }.under(1, &mut held);
    for (leaf, (held, lanes)) in ids.iter().zip(lanes.iter_mut()).enumerate() {
        *lanes = [[[0.0; LEAF]; 3]; 3];
        let [mut low, mut high] = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
        for (lane, face) in held.iter().enumerate().filter(|(_, face)| **face < faces.len()) {
            for (c, at) in corners(*face).iter().enumerate() {
                for k in 0..3 {
                    lanes[c][k][lane] = at[k];
                    (low[k], high[k]) = (lower(low[k], at[k]), higher(high[k], at[k]));
                }
            }
        }
        boxes[ids.len() + leaf] = [low.map(|low| low - SLACK), high.map(|high| high + SLACK)];
    }
    for node in (1..ids.len()).rev() {
        boxes[node] = around([boxes[2 * node], boxes[2 * node + 1]].into_iter());
    }
}

#[inline(always)]
fn dot(a: &Place, b: &Place) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn between(a: &Place, b: &Place, share: f64) -> Place {
    from_fn(|k| a[k] + (b[k] - a[k]) * share)
}

#[inline(always)]
fn on_face([a, b, c]: [Place; 3], to: &Place) -> Place {
    let off = |from: &Place| -> Place { from_fn(|k| to[k] - from[k]) };
    let (ab, ac): (Place, Place) = (from_fn(|k| b[k] - a[k]), from_fn(|k| c[k] - a[k]));
    let from_a = off(&a);
    let (d1, d2) = (dot(&ab, &from_a), dot(&ac, &from_a));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let from_b = off(&b);
    let (d3, d4) = (dot(&ab, &from_b), dot(&ac, &from_b));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let beyond_c = d1 * d4 - d3 * d2;
    if beyond_c <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return between(&a, &b, d1 / (d1 - d3));
    }
    let from_c = off(&c);
    let (d5, d6) = (dot(&ab, &from_c), dot(&ac, &from_c));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let beyond_b = d5 * d2 - d1 * d6;
    if beyond_b <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return between(&a, &c, d2 / (d2 - d6));
    }
    let beyond_a = d3 * d6 - d5 * d4;
    if beyond_a <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return between(&b, &c, (d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let whole = beyond_a + beyond_b + beyond_c;
    let (v, w) = (beyond_b / whole, beyond_c / whole);
    from_fn(|k| a[k] + ab[k] * v + ac[k] * w)
}

struct Met {
    squared: f64,
    face: usize,
    place: Place,
    height: f64,
}

#[unsafe(no_mangle)]
pub extern "C" fn closest(
    boxes: Given<[[f64; 3]; 2]>,
    lanes: Given<[[[f64; 8]; 3]; 3]>,
    ids: Given<[usize; 8]>,
    faces: usize,
    asked: Given<[f64; 3]>,
    mut place: Filled<[f64; 3]>,
    mut face: Filled<usize>,
    mut distance: Filled<f64>,
    mut height: Filled<f64>,
) {
    let leaves = lanes.len();
    let mut open = [(0, 0.0); DEEPEST];
    let mut equal: Vec<Met> = Vec::new();
    let mut last = None;
    let met = |to: &Place, leaf: usize, lane: usize| {
        let corner = |c: usize| from_fn(|k| lanes[leaf][c][k][lane]);
        let [a, b, c]: [Place; 3] = [corner(0), corner(1), corner(2)];
        let at = on_face([a, b, c], to);
        let (ab, ac): (Place, Place) = (from_fn(|k| b[k] - a[k]), from_fn(|k| c[k] - a[k]));
        let normal: Place = from_fn(|k| ab[(k + 1) % 3] * ac[(k + 2) % 3] - ab[(k + 2) % 3] * ac[(k + 1) % 3]);
        let off: Place = from_fn(|k| to[k] - at[k]);
        let height = dot(&off, &normal) / dot(&normal, &normal).sqrt();
        Met { squared: apart(&at, to), face: ids[leaf][lane], place: at, height }
    };
    for (n, to) in asked.iter().enumerate() {
        equal.clear();
        let mut best = last.map_or(f64::INFINITY, |(leaf, lane)| met(to, leaf, lane).squared);
        let mut limit = (best.sqrt() + EQUAL) * (best.sqrt() + EQUAL);
        let (mut many, mut node, mut off) = (0, 1, outside(&boxes[1], to));
        loop {
            if off <= limit {
                if node < leaves {
                    let (left, right) = (2 * node, 2 * node + 1);
                    let (a, b) = (outside(&boxes[left], to), outside(&boxes[right], to));
                    let ((near, first), far) = if b < a { ((right, b), (left, a)) } else { ((left, a), (right, b)) };
                    open[many] = far;
                    many += usize::from(far.1 <= limit);
                    (node, off) = (near, first);
                    continue;
                }
                let leaf = node - leaves;
                for lane in 0..LEAF {
                    if ids[leaf][lane] >= faces {
                        continue;
                    }
                    let found = met(to, leaf, lane);
                    if found.squared <= limit {
                        if found.squared <= best {
                            best = found.squared;
                            limit = (best.sqrt() + EQUAL) * (best.sqrt() + EQUAL);
                            last = Some((leaf, lane));
                        }
                        equal.push(found);
                    }
                }
            }
            if many == 0 {
                break;
            }
            many -= 1;
            (node, off) = open[many];
        }
        let near = || equal.iter().filter(|met| met.squared <= limit);
        let furthest = |height: f64, met: &Met| if met.height.abs() > height.abs() { met.height } else { height };
        height[n] = near().fold(0.0, furthest);
        (place[n], face[n], distance[n]) = near()
            .min_by_key(|met| met.face)
            .map_or(([f64::NAN; 3], faces, f64::INFINITY), |met| (met.place, met.face, met.squared.sqrt()));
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
    fn strikes(&self, corners: &Corners) -> [f64; LEAF] {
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
        along
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn cast<const NAMED: bool>(
    boxes: &[Box3],
    lanes: &[Corners],
    ids: &[[usize; LEAF]],
    from: &[Place],
    way: &[Place],
    reach: f64,
    along: &mut [f64],
    face: &mut [usize],
) {
    let leaves = lanes.len();
    let mut open = [(0, 0.0); DEEPEST];
    let mut equal: Vec<(f64, usize)> = Vec::new();
    for (n, ((from, way), along)) in from.iter().zip(way).zip(along).enumerate() {
        let ray = Ray::along(*from, *way);
        equal.clear();
        let (mut many, mut best) = (0, reach);
        let (mut node, mut off) = (1, ray.enters(&boxes[1], best));
        loop {
            if off < best || (NAMED && off <= best + EQUAL) {
                if node < leaves {
                    let (left, right) = (2 * node, 2 * node + 1);
                    let until = if NAMED { best + EQUAL } else { best };
                    let (a, b) = (ray.enters(&boxes[left], until), ray.enters(&boxes[right], until));
                    let ((near, first), far) = if b < a { ((right, b), (left, a)) } else { ((left, a), (right, b)) };
                    open[many] = far;
                    many += usize::from(far.1 < best || (NAMED && far.1 <= best + EQUAL));
                    (node, off) = (near, first);
                    continue;
                }
                let found = ray.strikes(&lanes[node - leaves]);
                best = found.iter().fold(best, |best, along| lower(*along, best));
                if NAMED {
                    for (along, id) in found.iter().zip(&ids[node - leaves]) {
                        if *along < reach && *along <= best + EQUAL {
                            equal.push((*along, *id));
                        }
                    }
                }
            }
            if many == 0 {
                break;
            }
            many -= 1;
            (node, off) = open[many];
        }
        *along = if best < reach { best } else { f64::INFINITY };
        if NAMED {
            let lowest = equal.iter().filter(|(along, _)| *along <= best + EQUAL).map(|(_, id)| *id).min();
            face[n] = lowest.unwrap_or(usize::MAX);
        }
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
    cast::<false>(&boxes, &lanes, &[], &from, &way, reach, &mut along, &mut []);
}

#[unsafe(no_mangle)]
pub extern "C" fn struck_which(
    boxes: Given<[[f64; 3]; 2]>,
    lanes: Given<[[[f64; 8]; 3]; 3]>,
    ids: Given<[usize; 8]>,
    from: Given<[f64; 3]>,
    way: Given<[f64; 3]>,
    reach: f64,
    mut along: Filled<f64>,
    mut face: Filled<usize>,
) {
    cast::<true>(&boxes, &lanes, &ids, &from, &way, reach, &mut along, &mut face);
}
