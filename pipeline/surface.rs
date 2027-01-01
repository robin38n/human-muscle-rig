pub use crate::between::Place;
use crate::handed::{higher, lower};
use crate::lanes::{Doubles, Singles};
use crate::morphs::{Forms, Owned};
use std::array::from_fn;
use std::ops::Range;

pub type Matrix = [[f64; 4]; 4];

pub const SIDE: usize = 16;
pub const MOST: usize = 64;
const LANES: usize = 4;
const CLUSTER: usize = 16;
const GROUP: usize = 16;
const BLENDED: f64 = 0.1;
const WIDEST: f64 = 0.03;
const PATCH: usize = 48;
const FLATNESS: f64 = 0.003;
const ROUNDING: f32 = 2e-6;

type Weighted = [[[f64; 2]; 4]; 2];

pub fn apart(a: &Place, b: &Place) -> Place {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: &Place, b: &Place) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn crossed(a: &Place, b: &Place) -> Place {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn split<const AXES: usize>(
    items: &mut [u32],
    most: usize,
    widest: f64,
    at: &impl Fn(u32) -> [f64; AXES],
    done: &mut impl FnMut(&mut [u32]),
) {
    let (mut low, mut high) = ([f64::INFINITY; AXES], [f64::NEG_INFINITY; AXES]);
    for item in items.iter() {
        for (axis, at) in at(*item).into_iter().enumerate() {
            (low[axis], high[axis]) = (lower(at, low[axis]), higher(at, high[axis]));
        }
    }
    let wide = |axis: &usize| high[*axis] - low[*axis];
    let axis = (0..AXES).rev().max_by(|a, b| wide(a).total_cmp(&wide(b))).unwrap();
    if items.len() <= most && (items.len() < 2 || wide(&axis) <= widest) {
        items.sort_unstable();
        return done(items);
    }
    let middle = if items.len() > most { items.len().div_ceil(2 * most) * most } else { items.len() / 2 };
    items.select_nth_unstable_by(middle, |a, b| at(*a)[axis].total_cmp(&at(*b)[axis]).then(a.cmp(b)));
    let (under, over) = items.split_at_mut(middle);
    split(under, most, widest, at, done);
    split(over, most, widest, at, done);
}

#[derive(Clone, Copy)]
pub struct Reach {
    pub low: Singles,
    pub high: Singles,
}

impl Reach {
    fn wider(self, by: f32) -> Self {
        let more = Singles::all(by);
        Self { low: self.low.less(more), high: self.high.plus(more) }
    }

    pub fn nothing() -> Self {
        Self { low: Singles::all(f32::INFINITY), high: Singles::all(f32::NEG_INFINITY) }
    }

    #[inline(always)]
    pub fn at(place: &Place) -> Self {
        let at = Singles::of(&[place[0] as f32, place[1] as f32, place[2] as f32, 0.0]);
        Self { low: at, high: at }
    }

    #[inline(always)]
    pub fn and(self, other: Self) -> Self {
        Self { low: self.low.lower(other.low), high: self.high.higher(other.high) }
    }

    #[inline(always)]
    pub fn off(self, other: Self) -> f32 {
        let gap = self.low.less(other.high).higher(other.low.less(self.high)).higher(Singles::all(0.0));
        gap.times_all(gap).sum_of_three()
    }

    pub fn ball(self) -> (Place, f64) {
        let mut half = [0.0; 4];
        self.high.less(self.low).times(0.5).put(&mut half);
        let [x, y, z] = [0, 1, 2].map(|k| f64::from(half[k]) + f64::from(ROUNDING));
        (self.middle(), (x * x + y * y + z * z).sqrt())
    }

    pub fn top(self) -> f32 {
        let mut high = [0.0; 4];
        self.high.put(&mut high);
        high[1]
    }

    pub fn middle(self) -> Place {
        let mut middle = [0.0; 4];
        self.low.plus(self.high).times(0.5).put(&mut middle);
        from_fn(|k| f64::from(middle[k]))
    }

    #[inline(always)]
    pub fn spread(self) -> Spread {
        let (mut low, mut high) = ([0.0; 4], [0.0; 4]);
        self.low.put(&mut low);
        self.high.put(&mut high);
        Spread { low: from_fn(|k| Singles::all(low[k])), high: from_fn(|k| Singles::all(high[k])) }
    }

    #[inline(always)]
    pub fn furthest(self, other: Self) -> f32 {
        let far = self.high.less(other.low).higher(other.high.less(self.low));
        far.times_all(far).sum_of_three()
    }
}

pub struct Spread {
    low: [Singles; 3],
    high: [Singles; 3],
}

pub struct Boxes {
    low: [[f32; LANES]; 3],
    high: [[f32; LANES]; 3],
}

impl Boxes {
    #[inline(always)]
    pub fn furthest(&self, from: &Spread) -> Singles {
        let far = |k: usize| {
            Singles::of(&self.high[k]).less(from.low[k]).higher(from.high[k].less(Singles::of(&self.low[k])))
        };
        let [x, y, z] = [far(0), far(1), far(2)];
        x.times_all(x).plus_product(y, y).plus_product(z, z)
    }

    pub fn of(four: &[Reach; LANES]) -> Self {
        let rows = |end: fn(&Reach) -> Singles| {
            let ends = four.each_ref().map(|reach| {
                let mut row = [0.0; 4];
                end(reach).put(&mut row);
                row
            });
            from_fn(|axis| ends.map(|end| end[axis]))
        };
        Self { low: rows(|reach| reach.low), high: rows(|reach| reach.high) }
    }

    #[inline(always)]
    pub fn off(&self, from: &Spread) -> Singles {
        let gap = |k: usize| {
            let gap = Singles::of(&self.low[k]).less(from.high[k]).higher(from.low[k].less(Singles::of(&self.high[k])));
            gap.higher(Singles::all(0.0))
        };
        let [x, y, z] = [gap(0), gap(1), gap(2)];
        x.times_all(x).plus_product(y, y).plus_product(z, z)
    }
}

struct Turn {
    axes: [Singles; 3],
    wide: [Singles; 3],
    at: Singles,
}

impl Turn {
    fn of(matrix: &Matrix) -> Self {
        let axis = |c: usize| [matrix[0][c] as f32, matrix[1][c] as f32, matrix[2][c] as f32, 0.0];
        let wide = |c: usize| axis(c).map(f32::abs);
        Self {
            axes: [0, 1, 2].map(|c| Singles::of(&axis(c))),
            wide: [0, 1, 2].map(|c| Singles::of(&wide(c))),
            at: Singles::of(&axis(3)),
        }
    }
}

struct Hull {
    joints: Vec<usize>,
    share: Vec<[f32; 2]>,
    middle: [f32; 3],
    half: [f32; 3],
}

struct Cluster {
    hull: Hull,
    blocks: Range<usize>,
    slots: Range<usize>,
}

struct Group {
    hull: Hull,
    clusters: Range<usize>,
}

impl Hull {
    fn around(rest: &Rest, joints: &[usize], points: &[u32]) -> Self {
        let rows = || points.iter().map(|point| rest.points[*point as usize]);
        let [low, high] = [lower, higher].map(|end| rows().reduce(|a, b| from_fn(|k| end(a[k], b[k]))).unwrap());
        let ends: Vec<[f64; 2]> = joints
            .iter()
            .map(|joint| {
                let of = |point: &u32| rest.carriers(*point as usize).filter(|(of, _)| of == joint);
                let held = |point: &u32| of(point).map(|(_, weight)| weight).sum::<f64>();
                [lower, higher].map(|end| points.iter().map(held).reduce(end).unwrap_or(0.0))
            })
            .collect();
        let whole = ends.iter().flatten().sum::<f64>() / 2.0;
        let share = ends.iter().map(|[low, high]| {
            let share = (low + high) / 2.0 / whole;
            [share as f32, higher(high - share, share - low) as f32 + f32::EPSILON]
        });
        Self {
            share: share.collect(),
            middle: from_fn(|k| ((low[k] + high[k]) / 2.0) as f32),
            half: from_fn(|k| ((high[k] - low[k]) / 2.0) as f32 + ROUNDING),
            joints: joints.to_vec(),
        }
    }

    fn leading(&self) -> usize {
        let most = self.share.iter().map(|[share, _]| *share).fold(0.0, higher);
        self.joints[self.share.iter().position(|[share, _]| *share == most).unwrap()]
    }

    #[inline(always)]
    fn reach(&self, turns: &[Turn]) -> Reach {
        let Self { joints, share, middle: [x, y, z], half: [h, v, d] } = self;
        let mut placed = [Singles::all(0.0); 4];
        let (mut middle, mut half) = (Singles::all(0.0), Singles::all(ROUNDING));
        for ((joint, [share, off]), placed) in joints.iter().zip(share).zip(&mut placed) {
            let Turn { axes, wide, at } = &turns[*joint];
            *placed = at.plus_times(axes[0], *x).plus_times(axes[1], *y).plus_times(axes[2], *z);
            middle = middle.plus_times(*placed, *share);
            half = half.plus_times(wide[0].times(*h).plus_times(wide[1], *v).plus_times(wide[2], *d), share + off);
        }
        for ([_, off], placed) in share.iter().zip(placed) {
            half = half.plus_times(placed.less(middle).size(), *off);
        }
        Reach { low: middle.less(half), high: middle.plus(half) }
    }
}

pub struct Patch {
    pub points: Range<usize>,
    pub faces: Range<usize>,
    pub many: usize,
}

impl Patch {
    pub fn corners<'a>(&'a self, shell: &'a Shell) -> impl Iterator<Item = [u32; 3]> + 'a {
        (0..self.many).map(|n| {
            let corners = &shell.faces[self.faces.start + n / SIDE];
            [0, 1, 2].map(|k| shell.points[self.points.start + corners[k][n % SIDE] as usize])
        })
    }

    pub fn blocks(&self) -> Range<usize> {
        self.points.start / LANES..self.points.end / LANES
    }
}

#[derive(Default)]
pub struct Shell {
    pub patches: Vec<Patch>,
    pub points: Vec<u32>,
    pub faces: Vec<[[u8; SIDE]; 3]>,
    pub owner: Vec<u32>,
}

struct Binding {
    cluster: usize,
    slot: usize,
    joints: [usize; 4],
    weights: [f64; 4],
}

struct Changes {
    forms: Owned,
    active: Vec<bool>,
    bindings: Vec<Binding>,
    joints: usize,
}

pub struct Surface {
    changes: Option<Changes>,
    clusters: Vec<Cluster>,
    weighted: Vec<Weighted>,
    groups: Vec<Group>,
    slots: usize,
    pub slot: Vec<u32>,
    pub point: Vec<u32>,
    pub shell: Shell,
}

pub struct Rest<'a> {
    pub points: &'a [Place],
    pub joints: &'a [[usize; 4]],
    pub weights: &'a [[f64; 4]],
    pub cell: &'a [usize],
}

impl Rest<'_> {
    fn carriers(&self, point: usize) -> impl Iterator<Item = (usize, f64)> {
        self.joints[point].into_iter().zip(self.weights[point]).filter(|(_, weight)| *weight > 0.0)
    }

    pub fn alone(&self, point: usize) -> Option<usize> {
        let mut carriers = self.carriers(point);
        let first = carriers.next().filter(|(_, weight)| *weight == 1.0);
        first.filter(|_| carriers.next().is_none()).map(|(joint, _)| joint)
    }

    fn joints_of(&self, point: usize) -> [usize; 4] {
        let mut out = [usize::MAX; 4];
        self.carriers(point).enumerate().for_each(|(k, (joint, _))| out[k] = joint);
        out.sort_unstable();
        out
    }
}

impl Surface {
    pub fn new(rest: &Rest, faces: &[[usize; 3]], forms: &Forms) -> Self {
        let mut own = Self {
            changes: None,
            clusters: Vec::new(),
            weighted: Vec::new(),
            groups: Vec::new(),
            slots: 0,
            slot: vec![0; rest.points.len()],
            point: Vec::new(),
            shell: Shell::default(),
        };
        own.gather(rest);
        if !forms.spans.is_empty() {
            let mut active = vec![false; rest.points.len()];
            let bindings = forms
                .spans
                .iter()
                .map(|&[point, ..]| {
                    let slot = own.slot[point];
                    active[point] = true;
                    Binding {
                        cluster: own.cluster_of(slot) as usize,
                        slot: slot as usize,
                        joints: rest.joints[point],
                        weights: rest.weights[point],
                    }
                })
                .collect();
            let joints = forms.joints.iter().flatten().max().map_or(0, |j| (j + 1) as usize);
            own.changes = Some(Changes { forms: Owned::from(forms), bindings, active, joints });
        }
        own.shell = Shell::new(rest, &own.slot, faces);
        own
    }

    pub fn alone(&self, rest: &Rest, point: usize) -> Option<usize> {
        if self.changes.as_ref().is_some_and(|changes| changes.active[point]) {
            return None;
        }
        rest.alone(point)
    }

    pub fn leading(&self, cluster: u32) -> usize {
        self.clusters[cluster as usize].hull.leading()
    }

    pub fn groups(&self) -> impl Iterator<Item = Range<usize>> {
        self.groups.iter().map(|group| group.clusters.clone())
    }

    pub fn slots_of(&self, cluster: usize) -> Range<usize> {
        self.clusters[cluster].slots.clone()
    }

    pub fn joints(&self) -> usize {
        let last = self.clusters.iter().flat_map(|cluster| &cluster.hull.joints).max().map_or(0, |joint| joint + 1);
        last.max(self.changes.as_ref().map_or(0, |changes| changes.joints))
    }

    pub fn count(&self) -> usize {
        self.clusters.len()
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn cluster_of(&self, slot: u32) -> u32 {
        self.clusters.partition_point(|cluster| cluster.slots.start <= slot as usize) as u32 - 1
    }

    pub fn clusters_of(&self, slots: impl Iterator<Item = u32>) -> Vec<u32> {
        let mut found: Vec<u32> = slots.collect();
        found.sort_unstable();
        found.dedup();
        found.iter_mut().for_each(|slot| *slot = self.cluster_of(*slot));
        found.dedup();
        found
    }

    fn gather(&mut self, rest: &Rest) {
        let sets: Vec<[usize; 4]> = (0..rest.points.len()).map(|point| rest.joints_of(point)).collect();
        let mut points: Vec<u32> = (0..rest.points.len() as u32).collect();
        points.sort_unstable_by_key(|point| (sets[*point as usize], *point));
        for same in points.chunk_by_mut(|a, b| sets[*a as usize] == sets[*b as usize]) {
            let mut joints: Vec<usize> = rest.carriers(same[0] as usize).map(|(joint, _)| joint).collect();
            joints.sort_unstable();
            joints.dedup();
            let begun = self.clusters.len();
            let shape = |point: u32| {
                let [x, y, z] = rest.points[point as usize];
                let mut shape = [x, y, z, 0.0, 0.0, 0.0, 0.0];
                rest.carriers(point as usize).for_each(|(joint, weight)| {
                    shape[3 + joints.iter().position(|of| *of == joint).unwrap()] += weight * BLENDED;
                });
                shape
            };
            split(same, CLUSTER, WIDEST, &shape, &mut |points| {
                let first = self.weighted.len();
                for four in points.chunks(LANES) {
                    for joint in &joints {
                        let mut block = [[[0.0; 2]; 4]; 2];
                        for (lane, point) in four.iter().enumerate() {
                            let ([x, y, z], held) = (rest.points[*point as usize], rest.carriers(*point as usize));
                            let weight = held.filter(|(of, _)| of == joint).map(|(_, weight)| weight).sum::<f64>();
                            [x, y, z, 1.0]
                                .into_iter()
                                .enumerate()
                                .for_each(|(k, at)| block[lane / 2][k][lane % 2] = weight * at);
                        }
                        self.weighted.push(block);
                    }
                }
                points.iter().enumerate().for_each(|(k, point)| self.slot[*point as usize] = (self.slots + k) as u32);
                self.point.extend(points.iter());
                self.point.resize(self.point.len().next_multiple_of(LANES), points[points.len() - 1]);
                self.clusters.push(Cluster {
                    hull: Hull::around(rest, &joints, points),
                    blocks: first..self.weighted.len(),
                    slots: self.slots..self.slots + points.len(),
                });
                self.slots += points.len().next_multiple_of(LANES);
            });
            for from in (begun..self.clusters.len()).step_by(GROUP) {
                let clusters = from..self.clusters.len().min(from + GROUP);
                let slots = self.clusters[clusters.clone()].iter().flat_map(|cluster| cluster.slots.clone());
                let points: Vec<u32> = slots.map(|slot| self.point[slot]).collect();
                self.groups.push(Group { hull: Hull::around(rest, &joints, &points), clusters });
            }
        }
    }
}

impl Shell {
    pub fn new(rest: &Rest, slot: &[u32], faces: &[[usize; 3]]) -> Self {
        let mut own = Self::default();
        let shape = |face: &[usize; 3]| {
            let [a, b, c] = face.map(|corner| rest.points[corner]);
            let normal = crossed(&apart(&b, &a), &apart(&c, &a));
            let long = higher(dot(&normal, &normal).sqrt(), 1e-300);
            let middle: Place = from_fn(|k| (a[k] + b[k] + c[k]) / 3.0);
            from_fn(|k| if k < 3 { middle[k] } else { normal[k - 3] / long * FLATNESS })
        };
        let shapes: Vec<[f64; 6]> = faces.iter().map(shape).collect();
        let mut order: Vec<u32> = (0..faces.len() as u32).collect();
        let cell = |face: u32| rest.cell[faces[face as usize][0]];
        order.sort_by_key(|face| cell(*face));
        for same in order.chunk_by_mut(|a, b| cell(*a) == cell(*b)) {
            let shape = |face: u32| shapes[face as usize];
            split(same, PATCH, f64::INFINITY, &shape, &mut |of| {
                split(of, SIDE, f64::INFINITY, &shape, &mut |_| {});
                own.add(of, slot, faces);
            });
        }
        own
    }

    fn add(&mut self, of: &[u32], slot: &[u32], faces: &[[usize; 3]]) {
        let slots_of = |face: &u32| faces[*face as usize].map(|corner| slot[corner]);
        let mut slots: Vec<u32> = of.iter().flat_map(slots_of).collect();
        slots.sort_unstable();
        slots.dedup();
        if slots.len() > MOST {
            let (some, others) = of.split_at(of.len() / 2);
            self.add(some, slot, faces);
            return self.add(others, slot, faces);
        }
        let local = |slot: u32| slots.binary_search(&slot).unwrap() as u8;
        let blocks = of.chunks(SIDE).map(|of| {
            let corners: [[u8; 3]; SIDE] = from_fn(|n| slots_of(&of[n.min(of.len() - 1)]).map(local));
            from_fn(|k| corners.map(|corners| corners[k]))
        });
        let (point, face) = (self.points.len(), self.faces.len());
        self.faces.extend(blocks);
        self.points.extend(&slots);
        self.points.resize(self.points.len().next_multiple_of(LANES), slots[slots.len() - 1]);
        self.owner.resize(self.faces.len(), self.patches.len() as u32);
        self.patches.push(Patch { points: point..self.points.len(), faces: face..self.faces.len(), many: of.len() });
    }
}

pub struct Posed<'a> {
    extra: Vec<f32>,
    surface: &'a Surface,
    pub matrices: &'a [Matrix],
    turns: Vec<Turn>,
    pub at: Vec<Place>,
    done: Vec<bool>,
}

impl<'a> Posed<'a> {
    pub fn new(surface: &'a Surface) -> Self {
        let (at, done) = (vec![[0.0; 3]; surface.slots], vec![false; surface.clusters.len()]);
        let extra = if surface.changes.is_some() { vec![0.0; done.len()] } else { Vec::new() };
        Self { surface, matrices: &[], turns: Vec::new(), at, done, extra }
    }

    pub fn turn(&mut self, matrices: &'a [Matrix]) {
        self.matrices = matrices;
        self.turns.clear();
        self.turns.extend(matrices.iter().map(Turn::of));
        self.done.fill(false);
        if let Some(changes) = &self.surface.changes {
            self.extra.fill(0.0);
            let forms = changes.forms.view();
            let shares = forms.shares(matrices);
            for (bind, (_, delta)) in changes.bindings.iter().zip(forms.shifts(&shares)) {
                if delta == [0.0; 3] {
                    continue;
                }
                self.pose(bind.cluster);
                let mut moved = [0.0; 3];
                for (joint, weight) in bind.joints.into_iter().zip(bind.weights).filter(|(_, w)| *w != 0.0) {
                    for (to, row) in moved.iter_mut().zip(&matrices[joint]) {
                        *to += weight * (row[0] * delta[0] + row[1] * delta[1] + row[2] * delta[2]);
                    }
                }
                for (to, change) in self.at[bind.slot].iter_mut().zip(moved) {
                    *to += change;
                }
                let distance = (dot(&moved, &moved).sqrt() as f32).next_up();
                self.extra[bind.cluster] = self.extra[bind.cluster].max(distance);
            }
        }
    }

    pub fn reach(&self, cluster: usize) -> Reach {
        let reach = self.surface.clusters[cluster].hull.reach(&self.turns);
        if self.extra.is_empty() { reach } else { reach.wider(self.extra[cluster]) }
    }

    pub fn reaches(&self) -> impl Iterator<Item = Reach> {
        self.surface.groups.iter().map(|group| {
            let reach = group.hull.reach(&self.turns);
            if self.extra.is_empty() {
                reach
            } else {
                reach.wider(self.extra[group.clusters.clone()].iter().copied().fold(0.0, f32::max))
            }
        })
    }

    #[inline(always)]
    pub fn pose(&mut self, cluster: usize) {
        if std::mem::replace(&mut self.done[cluster], true) {
            return;
        }
        let Cluster { hull: Hull { joints, .. }, blocks, slots } = &self.surface.clusters[cluster];
        let rows: [&[[f64; 4]; 3]; 4] =
            from_fn(|k| self.matrices[joints[k.min(joints.len() - 1)]].first_chunk().unwrap());
        let (weighted, out) =
            (&self.surface.weighted[blocks.clone()], self.at[slots.start..].as_chunks_mut::<LANES>().0);
        match joints.len() {
            1 => blend::<1>(weighted, &from_fn(|k| rows[k]), out),
            2 => blend::<2>(weighted, &from_fn(|k| rows[k]), out),
            3 => blend::<3>(weighted, &from_fn(|k| rows[k]), out),
            _ => blend::<4>(weighted, &rows, out),
        }
    }

    pub fn back(&self, joint: usize, place: &Place) -> Place {
        let matrix = &self.matrices[joint];
        let way: Place = from_fn(|r| place[r] - matrix[r][3]);
        from_fn(|c| matrix[0][c] * way[0] + matrix[1][c] * way[1] + matrix[2][c] * way[2])
    }

    pub fn slack(&self, cluster: usize, joint: usize) -> [f32; 2] {
        let Hull { joints, share, middle, half } = &self.surface.clusters[cluster].hull;
        let (radius, mut slack) = (half.iter().map(|k| k * k).sum::<f32>().sqrt(), [0.0; 2]);
        for (other, [share, off]) in joints.iter().zip(share).filter(|(other, _)| **other != joint) {
            let [apart, turned] = self.moved_against(*other, joint, middle);
            slack[0] += (share + off) * (apart + turned * radius);
            slack[1] += (share + off) * turned;
        }
        if !self.extra.is_empty() {
            slack[0] += self.extra[cluster];
        }
        slack
    }

    fn moved_against(&self, one: usize, other: usize, middle: &[f32; 3]) -> [f32; 2] {
        let (mut apart, mut turned) = (0.0, 0.0);
        for (one, other) in self.matrices[one].iter().zip(&self.matrices[other]).take(3) {
            let off: [f64; 4] = from_fn(|c| one[c] - other[c]);
            let moved = (0..3).fold(off[3], |sum, c| sum + off[c] * f64::from(middle[c]));
            (apart, turned) = (apart + moved * moved, turned + off[0] * off[0] + off[1] * off[1] + off[2] * off[2]);
        }
        [apart.sqrt() as f32, turned.sqrt() as f32]
    }

    pub fn pose_all(&mut self, clusters: &[u32]) {
        clusters.iter().for_each(|cluster| self.pose(*cluster as usize));
    }

    pub fn whole(&mut self) {
        (0..self.done.len()).for_each(|cluster| self.pose(cluster));
    }
}

fn blend<const JOINTS: usize>(weighted: &[Weighted], rows: &[&[[f64; 4]; 3]; JOINTS], out: &mut [[Place; LANES]]) {
    for (weighted, out) in weighted.as_chunks::<JOINTS>().0.iter().zip(out) {
        for (half, out) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let mut sum = [Doubles::all(0.0); 3];
            for (weighted, rows) in weighted.iter().zip(rows) {
                let [x, y, z, w] = weighted[half].each_ref().map(Doubles::of);
                sum = [0, 1, 2].map(|k| {
                    let [a, b, c, d] = rows[k];
                    sum[k].plus_times(x, a).plus_times(y, b).plus_times(z, c).plus_times(w, d)
                });
            }
            Doubles::put_zipped(sum, out);
        }
    }
}
