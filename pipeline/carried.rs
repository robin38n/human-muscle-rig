mod between;
mod handed;

use between::{Between, Place, Shape, corners, mean};
use handed::{Filled, Given, Real};
use std::array::from_fn;
use std::ops::Range;

const VOXEL_TO_A_CORNER_OF_ANOTHER: f64 = 2.6;

fn read<T: Real>(field: &[T], shape: &Shape, wide: usize, at: &[Between; 3]) -> T {
    T::rounded(mean(&corners(field, shape, wide, at), at))
}

#[unsafe(no_mangle)]
pub extern "C" fn followed(
    asked: Given<[f64; 3]>,
    rounds: usize,
    step: f64,
    enough: f64,
    shift: Given<f32>,
    shape: &[usize; 3],
    origin: &[f64; 3],
    spacing: f64,
    mut found: Filled<[f64; 3]>,
) {
    for (asked, found) in asked.iter().zip(found.iter_mut()) {
        for _ in 0..rounds {
            let side = if found[0] > 0.0 { -1.0 } else { 1.0 };
            let at = [found[0] * side, found[1], found[2]];
            let cell = from_fn(|k| Between::cells((at[k] - origin[k]) / spacing - 0.5, shape[k]));
            let mut off = 0.0;
            for k in 0..3 {
                let moved = at[k] + f64::from(read(&shift[k..], shape, 3, &cell));
                let delta = (if k == 0 { moved * side } else { moved }) - asked[k];
                found[k] -= step * delta;
                off = if delta.abs() > off { delta.abs() } else { off };
            }
            if off <= enough {
                break;
            }
        }
    }
}

struct Block<'a> {
    low: [&'a [usize]; 3],
    share: [&'a [f64]; 3],
    way: &'a [f32],
    shape: &'a Shape,
    runs: Vec<(Range<usize>, usize)>,
    line: Vec<Place>,
}

fn mixed(below: f64, above: f64, share: f64) -> f64 {
    below + share * (above - below)
}

fn by_axis<'a, T>(all: &'a [T], size: &Shape) -> [&'a [T]; 3] {
    let (x, rest) = all.split_at(size[0]);
    let (y, z) = rest.split_at(size[1]);
    [x, y, z]
}

impl<'a> Block<'a> {
    fn of(size: &Shape, low: &'a [usize], share: &'a [f64], way: &'a [f32], shape: &'a Shape) -> Self {
        let (low, mut runs) = (by_axis(low, size), Vec::<(Range<usize>, usize)>::new());
        for run in low[2].chunk_by(|a, b| a == b) {
            let begin = runs.last().map_or(0, |(last, _)| last.end);
            runs.push((begin..begin + run.len(), run[0] - low[2][0]));
        }
        Self { low, share: by_axis(share, size), way, shape, runs, line: vec![[0.0; 3]; shape[2]] }
    }

    fn read_sources(&mut self, x: usize, y: usize) {
        let (z, deep) = (self.low[2], self.shape[2]);
        let (plane, many) = (self.shape[1] * deep, 3 * (z[z.len() - 1] - z[0] + 2));
        let begin = 3 * (self.low[0][x] * plane + self.low[1][y] * deep + z[0]);
        let (first, second) = (self.share[0][x], self.share[1][y]);
        let [a, b, c, d] = [0, plane, deep, deep + plane].map(|more| &self.way[begin + 3 * more..][..many]);
        for (k, out) in self.line.as_flattened_mut()[..many].iter_mut().enumerate() {
            let below = mixed(a[k].into(), b[k].into(), first);
            *out = mixed(below, mixed(c[k].into(), d[k].into(), first), second);
        }
    }

    fn sources(&self, far: f64) -> impl Iterator<Item = (Range<usize>, Place, Place)> {
        let ends = self.runs.iter().map(|(run, at)| (run.clone(), self.line[*at], self.line[at + 1]));
        ends.filter(move |(_, from, to)| from[0] < far && to[0] < far)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn within(
    size: &[usize; 3],
    low: Given<usize>,
    share: Given<f64>,
    way: Given<f32>,
    ways: &[usize; 3],
    far: f64,
    field: Given<f32>,
    shape: &[usize; 3],
    origin: &[f64; 3],
    spacing: f64,
    mut out: Filled<bool>,
) {
    if out.is_empty() {
        return;
    }
    let mut block = Block::of(size, &low, &share, &way, ways);
    for (line, out) in out.chunks_exact_mut(size[2]).enumerate() {
        block.read_sources(line / size[1], line % size[1]);
        for (run, from, to) in block.sources(far) {
            for (share, out) in block.share[2][run.clone()].iter().zip(&mut out[run]) {
                let at: Place =
                    from_fn(|k| (f64::from(mixed(from[k], to[k], *share) as f32) - origin[k]) / spacing - 0.5);
                let inside = (0..3).all(|k| at[k] >= 0.0 && at[k] <= (shape[k] - 1) as f64);
                *out |= inside && read(&field, shape, 1, &from_fn(|k| Between::cells(at[k], shape[k]))) > 0.5;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn taken(
    size: &[usize; 3],
    low: Given<usize>,
    share: Given<f64>,
    way: Given<f32>,
    ways: &[usize; 3],
    far: f64,
    field: Given<f32>,
    shape: &[usize; 3],
    begin: &[i64; 3],
    h: f64,
    reach: f64,
    mut found: Filled<usize>,
    mut depth: Filled<f32>,
) -> usize {
    if size.contains(&0) {
        return 0;
    }
    let (mut block, mut count) = (Block::of(size, &low, &share, &way, ways), 0);
    for line in 0..size[0] * size[1] {
        block.read_sources(line / size[1], line % size[1]);
        for (run, from, to) in block.sources(far) {
            let half: Place = from_fn(|k| (to[k] - from[k]) / (2.0 * h));
            let middle: [Between; 3] = from_fn(|k| Between::cells(from[k] / h + half[k] - begin[k] as f64, shape[k]));
            let empty = half.iter().fold(0.0, |wide, half| wide + half * half).sqrt() + VOXEL_TO_A_CORNER_OF_ANOTHER;
            let off = field[(middle[0].low * shape[1] + middle[1].low) * shape[2] + middle[2].low];
            if empty <= reach && f64::from(off) > h * (empty - 0.5) {
                continue;
            }
            for v in run {
                let cell = from_fn(|k| {
                    let at = mixed(from[k], to[k], block.share[2][v]) as f32;
                    Between::cells(f64::from(at / h as f32 - begin[k] as f32 - 0.5), shape[k])
                });
                let off = read(&field, shape, 1, &cell);
                if off <= 0.0 {
                    (found[count], depth[count]) = (line * size[2] + v, off);
                    count += 1;
                }
            }
        }
    }
    count
}

fn nearness(deep: f64, reach: f64) -> f64 {
    (1.0 - (if deep > 0.0 { deep } else { 0.0 }) / reach).clamp(0.0, 1.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn parted(
    label: Given<u16>,
    own: Given<bool>,
    depth: Given<f64>,
    gives: Given<f64>,
    lack: Given<f64>,
    way: Given<f64>,
    rounds: usize,
    side: f64,
    reach: f64,
    far: f64,
    h: f64,
    shape: &[usize; 3],
    first: usize,
    mut out: Filled<u16>,
) {
    let [_, wide, tall] = *shape;
    let all = depth.len();
    let held = |n: usize| if own[n] { label[n] } else { 0 };
    for (n, out) in (first..).zip(out.iter_mut()) {
        *out = held(n);
        if depth[n].abs() >= far {
            continue;
        }
        let near = nearness(side * depth[n], reach);
        if lack[n % (wide * tall)] * gives[n] * (near * near) <= 0.0 {
            continue;
        }
        let at = [n / (wide * tall), n / tall % wide, n % tall].map(|cell| cell as f64);
        let mut source = at;
        for _ in 0..rounds {
            let cell = from_fn(|k| Between::cells(source[k], shape[k]));
            let share = nearness(side * read(&depth, shape, 1, &cell), reach);
            let on_the_plane = [Between::cells(0.0, 1), cell[1], cell[2]];
            let much = read(&lack, &[1, shape[1], shape[2]], 1, &on_the_plane) * read(&gives, shape, 1, &cell);
            let from = from_fn(|k| {
                let by = side * (much * (share * share)) * read(&way[k * all..], shape, 1, &cell);
                at[k] - by / h
            });
            if std::mem::replace(&mut source, from) == from {
                break;
            }
        }
        let came: [usize; 3] = from_fn(|k| source[k].round_ties_even().clamp(0.0, (shape[k] - 1) as f64) as usize);
        *out = held((came[0] * wide + came[1]) * tall + came[2]);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pulls(
    i: Given<usize>,
    j: Given<usize>,
    weight: Given<f64>,
    index: Given<i64>,
    axis: usize,
    half: f64,
    stretch: Given<[[f32; 3]; 3]>,
    fixed: Given<[f64; 3]>,
    mut right: Filled<[f64; 3]>,
) {
    assert!(axis < 3);
    for (own, other, side) in [(&i, &j, -1.0), (&j, &i, 1.0)] {
        for (n, weight) in weight.iter().enumerate() {
            let Ok(at) = usize::try_from(index[own[n]]) else { continue };
            let (held, much) = (index[other[n]] < 0, half * weight);
            let (a, b, fixed, right) = (&stretch[i[n]], &stretch[j[n]], &fixed[other[n]], &mut right[at]);
            for k in 0..3 {
                right[k] += side * (f64::from(a[k][axis] + b[k][axis]) * much);
                if held {
                    right[k] += weight * fixed[k];
                }
            }
        }
    }
}
