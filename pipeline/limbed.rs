use crate::between::{Between, corners, mean};
use crate::lanes::{Any, Singles};
use crate::surface::{Boxes, Place, Posed, Reach, Rest, Surface, apart, crossed, dot, split};
use std::array::from_fn;
use std::ops::Range;

const FOUR: usize = 4;
const GROUP: usize = 16;
const COARSE: usize = 2;
const MARGIN: f32 = 1e-5;
const FINEST: f32 = 1e-9;
const ALIKE: f64 = 1e-9;
const NEARLY: f64 = 1e-10;
pub const PARTS: usize = 3;

pub struct Field<'a> {
    pub depth: &'a [f64],
    pub shape: &'a [usize; 3],
    pub low: &'a [f64; 3],
    pub corner: &'a [f64; 3],
    pub spacing: f64,
    pub reach: f64,
    pub turned: f64,
}

struct Leaf {
    cluster: u32,
    blocks: Range<usize>,
}

struct Carried {
    rest: Place,
    joints: [usize; 4],
    weights: [f64; 4],
}

struct Limb {
    cluster: u32,
    points: Range<usize>,
}

struct Outside {
    shape: [usize; 3],
    low: Place,
    step: f64,
    off: Vec<f32>,
}

impl Outside {
    fn of(field: &Field) -> Self {
        let (shape, step) = (field.shape.map(|cells| cells.div_ceil(COARSE)), field.spacing * COARSE as f64);
        let mut square = vec![i32::MAX / 2; shape.iter().product()];
        for (n, _) in field.depth.iter().enumerate().filter(|(_, depth)| **depth > 0.0) {
            let (plane, k) = (n / field.shape[2], n % field.shape[2]);
            let (i, j) = (plane / field.shape[1] / COARSE, plane % field.shape[1] / COARSE);
            square[(i * shape[1] + j) * shape[2] + k / COARSE] = 0;
        }
        for (many, stride) in [(shape[2], 1), (shape[1], shape[2]), (shape[0], shape[1] * shape[2])] {
            for first in (0..square.len()).filter(|first| first / stride % many == 0) {
                let line: Vec<i32> = (0..many).map(|n| square[first + n * stride]).collect();
                for n in 0..many {
                    let along = line.iter().enumerate().map(|(m, held)| held + (n.abs_diff(m) as i32).pow(2));
                    square[first + n * stride] = along.min().unwrap();
                }
            }
        }
        let within = (0.5 * COARSE as f64 + 0.5) * field.spacing * 3f64.sqrt();
        Self {
            shape,
            low: from_fn(|k| (field.low[k] + field.corner[k]) * field.spacing),
            step,
            off: square.iter().map(|square| (f64::from(*square).sqrt() * step - within) as f32).collect(),
        }
    }

    #[inline(always)]
    fn clear(&self, place: &Place) -> f32 {
        let at: Place = from_fn(|k| (place[k] - self.low[k]) / self.step);
        let cell: [usize; 3] = from_fn(|k| (at[k].max(0.0) as usize).min(self.shape[k] - 1));
        let beyond: Place = from_fn(|k| (-at[k]).max(at[k] - self.shape[k] as f64).max(0.0) * self.step);
        let within: Place = from_fn(|k| (at[k].clamp(0.0, self.shape[k] as f64) - cell[k] as f64 - 0.5) * self.step);
        let off = self.off[(cell[0] * self.shape[1] + cell[1]) * self.shape[2] + cell[2]];
        let off = (off - dot(&within, &within).sqrt() as f32).max(0.0);
        (off * off + dot(&beyond, &beyond) as f32).sqrt()
    }
}

pub struct Limbs {
    outside: Outside,
    leaves: Vec<Leaf>,
    joints: Vec<usize>,
    slots: Vec<[u32; FOUR]>,
    carried: Vec<Carried>,
    of_slot: Vec<[u32; 2]>,
    home: Vec<u32>,
    limbs: Vec<Limb>,
    points: Vec<[u32; 3]>,
    depth: Vec<f64>,
    shape: [usize; 3],
    low: [f64; 3],
    spacing: f64,
    reach: f64,
    turned: f64,
}

#[derive(Default)]
pub struct Space {
    boxes: Vec<Boxes>,
    groups: Vec<Reach>,
    fours: Vec<Boxes>,
    slack: Vec<[[f32; FOUR]; 2]>,
    loosest: Vec<[f32; 2]>,
    known: Vec<bool>,
    limbs: Vec<Reach>,
    near: Vec<usize>,
    close: Vec<Boxes>,
    met: Vec<(usize, Any)>,
    at: Vec<[[f32; FOUR]; 3]>,
    placed: Vec<bool>,
    last: Vec<u32>,
    offs: Vec<f64>,
    doubted: Vec<(usize, usize)>,
    groups_near: Vec<usize>,
}

type Nearest = (u32, f64);

#[inline(always)]
fn widened(square: f64) -> f32 {
    square as f32 * (1.0 + MARGIN) + FINEST
}

#[inline(always)]
fn slacker([still, more]: &[[f32; FOUR]; 2], far: f32) -> Singles {
    Singles::of(still).plus_times(Singles::of(more), far)
}

fn off(posed: &Posed, from: u32, to: u32) -> f64 {
    let way = apart(&posed.at[from as usize], &posed.at[to as usize]);
    dot(&way, &way)
}

impl Limbs {
    pub fn new(rest: &Rest, surface: &Surface, trunk: &[usize], points: &[usize], part: &[u8], field: &Field) -> Self {
        let in_clusters = |own: &[usize], each: &mut dyn FnMut(u32, &[u32])| {
            let mut order: Vec<u32> = (0..own.len() as u32).collect();
            order.sort_by_key(|n| surface.slot[own[*n as usize]]);
            let cluster = |n: u32| surface.cluster_of(surface.slot[own[n as usize]]);
            order.chunk_by(|a, b| cluster(*a) == cluster(*b)).for_each(|same| each(cluster(same[0]), same));
        };
        let (mut leaves, mut joints, mut slots, mut of_slot) =
            (Vec::<Leaf>::new(), Vec::new(), Vec::new(), vec![[u32::MAX; 2]; surface.slots()]);
        let mut of_trunk: Vec<(u32, Vec<u32>)> = Vec::new();
        in_clusters(trunk, &mut |cluster, same| of_trunk.push((cluster, same.to_vec())));
        let mut order: Vec<u32> = (0..of_trunk.len() as u32).collect();
        let joint = |n: u32| surface.leading(of_trunk[n as usize].0);
        order.sort_by_key(|n| joint(*n));
        let middle = |n: u32| rest.points[trunk[of_trunk[n as usize].1[0] as usize]];
        for same in order.chunk_by_mut(|a, b| joint(*a) == joint(*b)) {
            split(same, GROUP, f64::INFINITY, &middle, &mut |some| {
                joints.push(joint(some[0]));
                for (cluster, same) in some.iter().map(|n| &of_trunk[*n as usize]) {
                    let from = slots.len();
                    for four in same.chunks(FOUR) {
                        slots.push(from_fn(|n| surface.slot[trunk[four[n.min(four.len() - 1)] as usize]]));
                    }
                    for n in same {
                        of_slot[surface.slot[trunk[*n as usize]] as usize] = [*n, leaves.len() as u32];
                    }
                    leaves.push(Leaf { cluster: *cluster, blocks: from..slots.len() });
                }
                leaves.resize_with(joints.len() * GROUP, || Leaf { cluster: u32::MAX, blocks: 0..0 });
            });
        }
        let (mut limbs, mut listed) = (Vec::new(), Vec::new());
        in_clusters(points, &mut |cluster, same| {
            let from = listed.len();
            listed.extend(same.iter().map(|n| [*n, surface.slot[points[*n as usize]], u32::from(part[*n as usize])]));
            limbs.push(Limb { cluster, points: from..listed.len() });
        });
        let carried = trunk.iter().map(|point| Carried {
            rest: rest.points[*point],
            joints: rest.joints[*point],
            weights: rest.weights[*point],
        });
        let mut own = Self {
            outside: Outside::of(field),
            home: vec![slots[0][0]; listed.len()],
            leaves,
            joints,
            slots,
            carried: carried.collect(),
            of_slot,
            limbs,
            points: listed,
            depth: field.depth.to_vec(),
            shape: *field.shape,
            low: from_fn(|k| field.low[k] + 0.5 + field.corner[k]),
            spacing: field.spacing,
            reach: field.reach,
            turned: field.turned,
        };
        let still = from_fn(|r| from_fn(|c| f64::from(u8::from(r == c))));
        let (matrices, mut posed) = (vec![still; surface.joints()], Posed::new(surface));
        let mut space = own.space();
        posed.turn(&matrices);
        own.judge(&mut posed, &mut space, None);
        own.home = space.last;
        own
    }

    pub fn points(&self) -> usize {
        self.points.len()
    }

    pub fn space(&self) -> Space {
        Space { last: self.home.clone(), ..Space::default() }
    }

    pub fn judge(&self, posed: &mut Posed, space: &mut Space, mut depths: Option<&mut [f64]>) -> [(u32, f64); PARTS] {
        let Space {
            boxes,
            groups,
            fours,
            limbs,
            near,
            met,
            at,
            placed,
            last,
            offs,
            doubted,
            slack,
            loosest,
            close,
            groups_near,
            known,
        } = space;
        slack.resize(self.leaves.len() / FOUR, [[0.0; FOUR]; 2]);
        loosest.resize(self.joints.len(), [0.0; 2]);
        known.clear();
        known.resize(self.joints.len(), false);
        let reach_of = |leaf: &Leaf| {
            if leaf.blocks.is_empty() { Reach::nothing() } else { posed.reach(leaf.cluster as usize) }
        };
        boxes.clear();
        groups.clear();
        for leaves in self.leaves.as_chunks::<GROUP>().0 {
            let reaches = leaves.each_ref().map(reach_of);
            boxes.extend(reaches.as_chunks::<FOUR>().0.iter().map(Boxes::of));
            groups.push(reaches.into_iter().fold(Reach::nothing(), Reach::and));
        }
        let together =
            |some: &[usize]| Boxes::of(&from_fn(|n| some.get(n).map_or(Reach::nothing(), |group| groups[*group])));
        fours.clear();
        fours.extend(
            (0..groups.len())
                .step_by(FOUR)
                .map(|n| together(&from_fn::<_, FOUR, _>(|k| n + k)[..FOUR.min(groups.len() - n)])),
        );
        limbs.clear();
        limbs.extend(self.limbs.iter().map(|limb| posed.reach(limb.cluster as usize)));
        let around = |some: &[Reach]| some.iter().copied().fold(Reach::nothing(), Reach::and);
        placed.clear();
        placed.resize(self.leaves.len(), false);
        at.resize(self.slots.len(), [[0.0; FOUR]; 3]);
        let (most, mut found) = (self.reach * self.reach, [(0, 0.0f64); PARTS]);
        let reach = most as f32 + MARGIN;
        for (own, limbs) in self.limbs.chunks(GROUP).zip(limbs.chunks(GROUP)) {
            let all = around(limbs);
            near.clear();
            let spread = all.spread();
            for (n, four) in fours.iter().enumerate() {
                near.extend(four.off(&spread).below(Singles::all(reach)).which().map(|lane| n * FOUR + lane));
            }
            close.clear();
            close.extend(near.chunks(FOUR).map(together));
            for (limb, around) in own.iter().zip(limbs) {
                let spread = around.spread();
                if !close.iter().any(|four| four.off(&spread).below(Singles::all(reach)).any()) {
                    continue;
                }
                posed.pose(limb.cluster as usize);
                let (mut limit, mut before) = (0.0, last[limb.points.start]);
                offs.clear();
                for ([_, slot, _], last) in self.points[limb.points.clone()].iter().zip(&mut last[limb.points.clone()])
                {
                    self.place(posed, at, placed, self.of_slot[*last as usize][1] as usize);
                    let two = [*last, before].map(|vertex| (vertex, off(posed, *slot, vertex)));
                    let nearest = if two[1].1 < two[0].1 { two[1] } else { two[0] };
                    offs.push(nearest.1);
                    (*last, before, limit) = (nearest.0, nearest.0, nearest.1.max(limit));
                }
                let limit = limit.min(most) as f32 * (1.0 + MARGIN) + MARGIN;
                met.clear();
                doubted.clear();
                let far = 1.5 * limit.sqrt();
                let own = self.points[limb.points.clone()].iter().map(|[_, slot, _]| posed.at[*slot as usize]);
                let around = own.clone().fold(Reach::nothing(), |all, place| all.and(Reach::at(&place)));
                let (spread, under, middle) = (around.spread(), Singles::all(limit), around.middle());
                let radius = own.fold(0.0, |most, place| {
                    let way = apart(&place, &middle);
                    dot(&way, &way).max(most)
                });
                let (mut clear, mut of) = (0.0, usize::MAX);
                groups_near.clear();
                for (four, close) in close.iter().enumerate() {
                    groups_near.extend(close.off(&spread).below(under).which().map(|lane| near[four * FOUR + lane]));
                }
                for group in groups_near.iter().copied() {
                    let joint = self.joints[group];
                    if joint != of {
                        (clear, of) =
                            (self.outside.clear(&posed.back(joint, &middle)) - radius.sqrt() as f32 - MARGIN, joint);
                    }
                    let first = group * GROUP / FOUR;
                    if !std::mem::replace(&mut known[group], true) {
                        for (four, leaves) in
                            self.leaves[group * GROUP..][..GROUP].as_chunks::<FOUR>().0.iter().enumerate()
                        {
                            let off = leaves.each_ref().map(|leaf| match leaf.blocks.is_empty() {
                                true => [f32::NEG_INFINITY, 0.0],
                                false => posed.slack(leaf.cluster as usize, joint),
                            });
                            slack[first + four] = [0, 1].map(|k| off.map(|off| off[k]));
                        }
                        let own = &slack[first..first + GROUP / FOUR];
                        loosest[group] = from_fn(|k| {
                            own.iter().flat_map(|four| four[k]).fold(f32::NEG_INFINITY, |most, off| most.max(off))
                        });
                    }
                    let [still, more] = loosest[group];
                    let maybe = more.mul_add(far, still) >= clear;
                    for four in first..first + GROUP / FOUR {
                        let own = boxes[four].off(&spread).below(under);
                        if own.any() {
                            met.push((four, own));
                            if maybe && own.and(slacker(&slack[four], far).at_least(Singles::all(clear))).any() {
                                doubted.push((four, joint));
                            }
                        }
                    }
                }
                if doubted.is_empty() {
                    continue;
                }
                for ((point, last), off) in limb.points.clone().zip(&mut last[limb.points.clone()]).zip(offs.iter()) {
                    let [n, slot, part] = self.points[point];
                    let (place, least) = (posed.at[slot as usize], off.min(most));
                    let (here, far) = (Reach::at(&place).spread(), 1.5 * least.sqrt() as f32 + MARGIN);
                    let (under, mut clear, mut of) = (Singles::all(widened(least)), 0.0, usize::MAX);
                    if !doubted.iter().any(|(four, joint)| {
                        if *joint != of {
                            (clear, of) = (self.outside.clear(&posed.back(*joint, &place)) - MARGIN, *joint);
                        }
                        let doubtful = slacker(&slack[*four], far).at_least(Singles::all(clear));
                        boxes[*four].off(&here).below(under).and(doubtful).any()
                    }) {
                        continue;
                    }
                    let mut nearest = (*last, *off);
                    self.search(posed, slot, &mut nearest, met, boxes, at, placed);
                    *last = nearest.0;
                    if nearest.1 >= most {
                        continue;
                    }
                    let depth = self.sunk(posed, slot, nearest);
                    if let Some(depths) = &mut depths {
                        depths[n as usize] = depth;
                    }
                    let (first, most) = &mut found[part as usize];
                    if depth > 0.0 && (depth > *most + ALIKE || depth >= *most - ALIKE && n < *first) {
                        *first = n;
                    }
                    *most = depth.max(*most);
                }
            }
        }
        found
    }

    #[inline(always)]
    fn place(&self, posed: &mut Posed, at: &mut [[[f32; FOUR]; 3]], placed: &mut [bool], leaf: usize) {
        if std::mem::replace(&mut placed[leaf], true) {
            return;
        }
        let Leaf { cluster, blocks } = &self.leaves[leaf];
        posed.pose(*cluster as usize);
        for (slots, at) in self.slots[blocks.clone()].iter().zip(&mut at[blocks.clone()]) {
            let [a, b, c, d] = slots.map(|slot| posed.at[slot as usize].map(|k| k as f32));
            *at = from_fn(|k| [a[k], b[k], c[k], d[k]]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        posed: &mut Posed,
        from: u32,
        nearest: &mut Nearest,
        met: &[(usize, Any)],
        boxes: &[Boxes],
        at: &mut [[[f32; FOUR]; 3]],
        placed: &mut [bool],
    ) {
        let point = posed.at[from as usize].map(|k| Singles::all(k as f32));
        let here = Reach::at(&posed.at[from as usize]).spread();
        let first = self.of_slot[nearest.0 as usize][1] as usize;
        self.scan(posed, (from, &point), nearest, at, first);
        for (four, _) in met {
            let offs = boxes[*four].off(&here);
            for lane in offs.below(Singles::all(widened(nearest.1))).which() {
                let leaf = four * FOUR + lane;
                if leaf != first && offs.lane(lane) < widened(nearest.1) {
                    self.place(posed, at, placed, leaf);
                    self.scan(posed, (from, &point), nearest, at, leaf);
                }
            }
        }
    }

    #[inline(always)]
    fn scan(
        &self,
        posed: &Posed,
        (from, here): (u32, &[Singles; 3]),
        nearest: &mut Nearest,
        at: &[[[f32; FOUR]; 3]],
        leaf: usize,
    ) {
        let blocks = self.leaves[leaf].blocks.clone();
        for (slots, at) in self.slots[blocks.clone()].iter().zip(&at[blocks]) {
            let [x, y, z] = [0, 1, 2].map(|k| here[k].less(Singles::of(&at[k])));
            let square = x.times_all(x).plus_product(y, y).plus_product(z, z);
            let closer = square.below(Singles::all(widened(nearest.1)));
            if !closer.any() {
                continue;
            }
            for lane in closer.which() {
                let (slot, least) = (slots[lane], nearest.1);
                let off = off(posed, from, slot);
                let earlier = self.of_slot[slot as usize][0] < self.of_slot[nearest.0 as usize][0];
                if off < least * (1.0 - NEARLY) || off <= least * (1.0 + NEARLY) && earlier {
                    nearest.0 = slot;
                }
                nearest.1 = off.min(least);
            }
        }
    }

    #[inline(always)]
    fn sunk(&self, posed: &Posed, from: u32, (slot, off): Nearest) -> f64 {
        let Carried { rest, joints, weights } = &self.carried[self.of_slot[slot as usize][0] as usize];
        let held = joints.iter().zip(weights).filter(|(_, weight)| **weight > 0.0);
        let turn = held.fold([[0.0; 3]; 3], |turn: [[f64; 3]; 3], (joint, weight)| {
            let matrix = &posed.matrices[*joint];
            from_fn(|c| from_fn(|r| weight.mul_add(matrix[r][c], turn[c][r])))
        });
        let [x, y, z] = &turn;
        let way = apart(&posed.at[from as usize], &posed.at[slot as usize]);
        let across = [crossed(y, z), crossed(z, x), crossed(x, y)];
        let whole = dot(x, &across[0]);
        let back = across.map(|row| dot(&row, &way) / whole);
        let distance = off.sqrt();
        if (dot(&back, &back).sqrt() - distance).abs() >= self.turned * distance + ALIKE {
            return 0.0;
        }
        let at: Place = from_fn(|k| (rest[k] + back[k]) / self.spacing - self.low[k]);
        if (0..3).any(|k| at[k] < 0.0 || at[k] > (self.shape[k] - 1) as f64) {
            return 0.0;
        }
        let cells = from_fn(|k| Between::cells(at[k], self.shape[k]));
        mean(&corners(&self.depth, &self.shape, 1, &cells), &cells)
    }
}
