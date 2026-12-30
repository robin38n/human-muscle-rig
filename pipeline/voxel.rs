mod handed;

use handed::{Filled, Given, Real, Shared, added_as_scipy_rounds, higher, lower};
use std::array::from_fn;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

const LANES: usize = 16;

fn own<'a, T>(of: Shared<'a, T>, from: usize, many: usize) -> &'a mut [T] {
    unsafe { of.part_of_this_thread_alone(from, many) }
}

fn run(of: bool, cells: &[bool]) -> usize {
    let alike = |cells: &&[bool; LANES]| cells.iter().fold(true, |all, cell| all & (*cell == of));
    let whole = LANES * cells.as_chunks::<LANES>().0.iter().take_while(alike).count();
    whole + cells[whole..].iter().take_while(|cell| **cell == of).count()
}

fn along(solid: &[bool], ahead: &[f32], limit: f32, out: &mut [f32]) {
    let mut begin = 0;
    while begin < solid.len() {
        let end = begin + run(false, &solid[begin..]);
        let gap = &mut out[begin..end];
        let near = match (begin, end == solid.len()) {
            (0, true) => return gap.fill(limit),
            (0, false) => 0,
            (_, true) => gap.len(),
            (_, false) => gap.len() / 2,
        };
        let (left, right) = gap.split_at_mut(near);
        left.copy_from_slice(&ahead[..left.len()]);
        right.iter_mut().rev().zip(ahead).for_each(|(out, ahead)| *out = *ahead);
        begin = end + run(true, &solid[end..]);
        out[end..begin].fill(0.0);
    }
}

type Row = [f32; LANES];

fn fold(row: &Row, one: fn(f32, f32) -> f32) -> f32 {
    let eight: [f32; 8] = from_fn(|l| one(row[l], row[l + 8]));
    let four: [f32; 4] = from_fn(|l| one(eight[l], eight[l + 4]));
    one(one(four[0], four[1]), one(four[2], four[3]))
}

struct Site {
    at: usize,
    off: Row,
    from: Row,
}

fn enter(sites: &mut Vec<Site>, at: usize, off: Row) {
    let from = loop {
        let Some(last) = sites.last() else { break [0.0; LANES] };
        let (apart, middle) = (2.0 * (at - last.at) as f32, (at + last.at) as f32 / 2.0);
        let from: Row = from_fn(|l| ((off[l] - last.off[l]) / apart + middle).ceil());
        if !from.iter().zip(&last.from).fold(true, |all, (from, last)| all & (from <= last)) {
            break from;
        }
        sites.pop();
    };
    sites.push(Site { at, off, from });
}

#[derive(Clone, Copy)]
struct Bundle<'a> {
    out: Shared<'a, f32>,
    from: usize,
    stride: usize,
    lanes: usize,
}

impl<'a> Bundle<'a> {
    fn row(self, i: usize) -> &'a mut [f32] {
        own(self.out, self.from + i * self.stride, self.lanes)
    }
}

fn settle(line: &mut [Row], sites: &[Site], square: &[f32], limit: f32, rows: Range<usize>, bundle: Bundle) {
    let reach = limit.sqrt() as usize;
    for (j, site) in sites.iter().enumerate() {
        let first = fold(&site.from, lower) as usize;
        let last = sites.get(j + 1).map_or(usize::MAX, |next| fold(&next.from, higher) as usize);
        let first = rows.start.max(first).max((site.at + 1).saturating_sub(reach));
        let last = rows.end.min(last).min(site.at.saturating_add(reach));
        if first < last {
            let squares = &square[square.len() / 2 + first - site.at..];
            for (row, square) in line[first..last].iter_mut().zip(squares) {
                *row = from_fn(|l| lower(site.off[l] + square, row[l]));
            }
        }
    }
    for (i, row) in rows.clone().zip(&line[rows]) {
        match bundle.row(i).first_chunk_mut() {
            Some(whole) => *whole = *row,
            None => bundle.row(i).copy_from_slice(&row[..bundle.lanes]),
        }
    }
}

fn nearer(line: &mut [Row], sites: &mut Vec<Site>, square: &[f32], limit: f32, bundle: Bundle) {
    for (i, row) in line.iter_mut().enumerate() {
        match bundle.row(i).first_chunk() {
            Some(whole) => *row = *whole,
            None => row[..bundle.lanes].copy_from_slice(bundle.row(i)),
        }
    }
    let mut begin = 0;
    sites.clear();
    for at in 0..line.len() {
        let off = line[at];
        if off.iter().fold(true, |all, off| all & (*off == 0.0)) {
            if begin < at {
                enter(sites, at, off);
                settle(line, sites, square, limit, begin..at, bundle);
            }
            sites.clear();
            sites.push(Site { at, off, from: [0.0; LANES] });
            begin = at + 1;
        } else if fold(&off, lower) < limit {
            enter(sites, at, off);
        }
    }
    settle(line, sites, square, limit, begin..line.len(), bundle);
}

fn all_nearer(count: usize, limit: f32, out: Shared<f32>, from: usize, stride: usize, lines: usize) {
    let square: Vec<f32> = (0..2 * count + 1).map(|k| (k as f32 - count as f32).powi(2)).collect();
    let (mut line, mut sites) = (vec![[0.0; LANES]; count], Vec::with_capacity(count));
    for at in (0..lines).step_by(LANES) {
        let bundle = Bundle { out, from: from + at, stride, lanes: LANES.min(lines - at) };
        nearer(&mut line, &mut sites, &square, limit, bundle);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn planes(solid: Given<bool>, shape: &[usize; 3], limit: f32, mut out: Filled<f32>) {
    let (wide, tall) = (shape[1], shape[2]);
    let ahead: Vec<f32> = (1..tall + 1).map(|k| lower((k * k) as f32, limit)).collect();
    for (solid, out) in solid.chunks_exact(tall).zip(out.chunks_exact_mut(tall)) {
        along(solid, &ahead, limit, out);
    }
    let (many, out) = (out.len() / (wide * tall), out.among_threads());
    for x in 0..many {
        all_nearer(wide, limit, out, x * wide * tall, tall, tall);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn lines(shape: &[usize; 3], limit: f32, out: Shared<f32>, from: usize, to: usize) {
    let [deep, wide, tall] = *shape;
    for y in from..to {
        all_nearer(deep, limit, out, y * tall, wide * tall, tall);
    }
}

fn cells(corners: [f64; 3], many: usize) -> Range<usize> {
    let [a, b, c] = corners;
    let (least, most) = (lower(a, lower(b, c)).ceil(), higher(a, higher(b, c)).floor() + 1.0);
    least as usize..many.min(most as usize)
}

#[unsafe(no_mangle)]
pub extern "C" fn voxelized(
    points: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    shape: &[usize; 3],
    mut out: Filled<bool>,
) {
    let [deep, wide, tall] = *shape;
    let mut turns = vec![0i16; deep * wide * (tall + 1)];
    for face in faces.iter() {
        let [a, b, c] = face.map(|corner| &points[corner]);
        let twice = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        for x in cells([a[0], b[0], c[0]], deep) {
            for y in cells([a[1], b[1], c[1]], wide) {
                let (u, v) = (x as f64, y as f64);
                let of_a = (b[0] - u) * (c[1] - v) - (c[0] - u) * (b[1] - v);
                let of_b = (c[0] - u) * (a[1] - v) - (a[0] - u) * (c[1] - v);
                let of_c = twice - of_a - of_b;
                if twice != 0.0 && [of_a, of_b, of_c].iter().all(|of| of * twice.signum() >= 0.0) {
                    let depth = (of_a * a[2] + of_b * b[2] + of_c * c[2]) / twice;
                    let turn = &mut turns[(x * wide + y) * (tall + 1)..][tall.min(depth.ceil() as usize)];
                    *turn -= twice.signum() as i16;
                }
            }
        }
    }
    for (turns, out) in turns.chunks_exact(tall + 1).zip(out.chunks_exact_mut(tall.max(1))) {
        if turns.iter().fold(0, |any, turn| any | turn) == 0 {
            out.fill(false);
            continue;
        }
        let mut depth = 0;
        for (turn, out) in turns.iter().zip(out) {
            depth += turn;
            *out = depth > 0;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn surface(
    points: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    spacing: f64,
    shape: &[usize; 3],
    out: Given<AtomicBool>,
) {
    for face in faces.iter() {
        let [a, b, c] = face.map(|corner| &points[corner]);
        let outside =
            |k: usize| higher(a[k], higher(b[k], c[k])) < -1.0 || lower(a[k], lower(b[k], c[k])) > shape[k] as f64;
        if (0..3).any(outside) {
            continue;
        }
        let longest = [(a, c), (b, a), (c, b)].iter().fold(0.0, |longest, (a, b)| {
            let (u, v, w) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
            higher((u * u + v * v + w * w).sqrt(), longest)
        });
        let steps = (longest / spacing).ceil().max(1.0) as usize;
        for i in 0..steps + 1 {
            for j in 0..steps - i + 1 {
                let share = [i, j, steps - i - j].map(|part| part as f64 / steps as f64);
                let [x, y, z] = from_fn(|k| {
                    let sum = added_as_scipy_rounds(share[0] * a[k], share[1], b[k]);
                    added_as_scipy_rounds(sum, share[2], c[k]).round_ties_even() as i64 as usize
                });
                if x < shape[0] && y < shape[1] && z < shape[2] {
                    out[(x * shape[1] + y) * shape[2] + z].store(true, Ordering::Relaxed);
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn filled(solid: Given<bool>, shape: &[usize; 3], out: Shared<bool>, from: usize, to: usize) {
    let [deep, many, tall] = *shape;
    let (step, wide) = (many * tall, tall + 2);
    let (mut room, mut left) = (vec![true; (deep + 2) * wide], Vec::new());
    for y in from..to {
        let given = |x: usize| &solid[x * step + y * tall..][..tall];
        room.fill(true);
        for x in 0..deep {
            room[(x + 1) * wide + 1..][..tall].copy_from_slice(given(x));
        }
        left.extend((1..deep + 1).flat_map(|x| [x * wide + 1, x * wide + tall]));
        left.extend((1..tall + 1).flat_map(|z| [wide + z, deep * wide + z]));
        while let Some(at) = left.pop() {
            if room[at] {
                continue;
            }
            let from = at - room[at / wide * wide..at].iter().rev().take_while(|seen| !**seen).count();
            let to = at + run(false, &room[at..]);
            room[from..to].fill(true);
            for (mut at, end) in [(from - wide, to - wide), (from + wide, to + wide)] {
                while at < end {
                    at += run(true, &room[at..end]);
                    if at < end {
                        left.push(at);
                        at += run(false, &room[at..end]);
                    }
                }
            }
        }
        for x in 0..deep {
            let into = own(out, x * step + y * tall, tall);
            for ((out, solid), seen) in into.iter_mut().zip(given(x)).zip(&room[(x + 1) * wide + 1..]) {
                *out = *solid | !seen;
            }
        }
    }
}

fn weighed<'a>(sum: &mut [f64], share: &[f64], row: impl Fn(usize) -> &'a [f64]) {
    let radius = share.len() / 2;
    for (sum, own) in sum.iter_mut().zip(row(radius)) {
        *sum = own * share[radius];
    }
    for (r, share) in share[..radius].iter().enumerate() {
        for (sum, (a, b)) in sum.iter_mut().zip(row(r).iter().zip(row(2 * radius - r))) {
            *sum = added_as_scipy_rounds(*sum, a + b, *share);
        }
    }
}

fn smoothed<T: Real>(
    field: Shared<T>,
    steps: &[usize; 3],
    place: &[usize],
    share: &[f64],
    out: Shared<T>,
    many: usize,
    slabs: Range<usize>,
) {
    let length = place.len() + 1 - share.len();
    if steps[1] == 1 {
        let (mut line, mut sum) = (vec![0.0; place.len()], vec![0.0; length]);
        for from in slabs.flat_map(|n| (0..many).map(move |k| n * steps[0] + k * steps[2])) {
            let row = own(field, from, length);
            line.iter_mut().zip(place).for_each(|(line, at)| *line = row[*at].into());
            weighed(&mut sum, share, |r| &line[r..][..length]);
            own(out, from, length).iter_mut().zip(&sum).for_each(|(out, sum)| *out = T::rounded(*sum));
        }
        return;
    }
    let (mut plane, mut sum) = (vec![0.0; length * many], vec![0.0; many]);
    for from in slabs.map(|n| n * steps[0]) {
        for (i, row) in plane.chunks_exact_mut(many.max(1)).enumerate() {
            row.iter_mut().zip(own(field, from + i * steps[1], many)).for_each(|(row, own)| *row = (*own).into());
        }
        for i in 0..length {
            weighed(&mut sum, share, |r| &plane[place[i + r] * many..][..many]);
            own(out, from + i * steps[1], many).iter_mut().zip(&sum).for_each(|(out, sum)| *out = T::rounded(*sum));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn smoothed_singles(
    field: Shared<f32>,
    steps: &[usize; 3],
    place: Given<usize>,
    share: Given<f64>,
    out: Shared<f32>,
    many: usize,
    from: usize,
    to: usize,
) {
    smoothed(field, steps, &place, &share, out, many, from..to);
}

#[unsafe(no_mangle)]
pub extern "C" fn smoothed_reals(
    field: Shared<f64>,
    steps: &[usize; 3],
    place: Given<usize>,
    share: Given<f64>,
    out: Shared<f64>,
    many: usize,
    from: usize,
    to: usize,
) {
    smoothed(field, steps, &place, &share, out, many, from..to);
}
