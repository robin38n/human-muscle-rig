mod handed;

use handed::{Filled, Given, Real, Shared, added_as_scipy_rounds, higher, lower};
use std::array::from_fn;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

const LANES: usize = 16;
const STEP: usize = 8;

fn own<'a, T>(of: Shared<'a, T>, from: usize, many: usize) -> &'a mut [T] {
    unsafe { of.part_of_this_thread_alone(from, many) }
}

fn run(of: bool, cells: &[bool]) -> usize {
    let alike = |cells: &&[bool; LANES]| cells.iter().fold(true, |all, cell| all & (*cell == of));
    let whole = LANES * cells.as_chunks::<LANES>().0.iter().take_while(alike).count();
    whole + cells[whole..].iter().take_while(|cell| **cell == of).count()
}

fn along(solid: &[bool], square: &[f32], out: &mut [f32]) {
    let mut begin = 0;
    while begin < solid.len() {
        let end = begin + run(false, &solid[begin..]);
        let gap = &mut out[begin..end];
        let near = match (begin, end == solid.len()) {
            (0, true) => return gap.fill(f32::INFINITY),
            (0, false) => 0,
            (_, true) => gap.len(),
            (_, false) => gap.len() / 2,
        };
        let (left, right) = gap.split_at_mut(near);
        left.copy_from_slice(&square[1..][..left.len()]);
        right.iter_mut().rev().zip(&square[1..]).for_each(|(out, square)| *out = *square);
        begin = end + run(true, &solid[end..]);
        out[end..begin].fill(0.0);
    }
}

fn fold(off: &[f32; LANES], one: fn(f32, f32) -> f32) -> f32 {
    let eight: [f32; 8] = from_fn(|l| one(off[l], off[l + 8]));
    let four: [f32; 4] = from_fn(|l| one(eight[l], eight[l + 4]));
    one(one(four[0], four[1]), one(four[2], four[3]))
}

struct Best {
    off: [f32; LANES],
    site: [i32; LANES],
}

impl Best {
    fn met(&mut self, line: &[f32; LANES], more: f32, at: usize) -> f32 {
        let now = line.map(|off| off + more);
        self.site = from_fn(|l| if now[l] < self.off[l] { at as i32 } else { self.site[l] });
        self.off = from_fn(|l| lower(now[l], self.off[l]));
        fold(&self.off, higher)
    }

    fn go_on(&mut self, to: usize, reach: usize) {
        let gone = self.site.map(|site| to as i32 - site);
        let more = gone.map(|gone| (2 * gone - 1) as f32);
        self.off = from_fn(|l| if gone[l] <= reach as i32 { self.off[l] + more[l] } else { f32::INFINITY });
    }
}

struct Rows {
    line: Vec<[f32; LANES]>,
    low: Vec<f32>,
}

fn nearer(rows: &mut Rows, reach: usize, square: &[f32], out: Shared<f32>, from: usize, stride: usize, lanes: usize) {
    let (Rows { line, low }, middle) = (rows, square.len() / 2);
    let own = |i: usize| own(out, from + i * stride, lanes);
    for (i, (line, low)) in line.iter_mut().zip(low.iter_mut()).enumerate() {
        line[..lanes].copy_from_slice(own(i));
        let first = line[0];
        line[lanes..].fill(first);
        *low = fold(line, lower);
    }
    if low.iter().all(|low| *low == f32::INFINITY) {
        return;
    }
    let mut best = Best { off: [f32::INFINITY; LANES], site: [0; LANES] };
    for (i, line_here) in line.iter().enumerate() {
        best.go_on(i, reach);
        let first = best.site.iter().fold(i32::MAX, |first, site| first.min(*site));
        let mut most = best.met(line_here, 0.0, i);
        let wide = reach.min(most.sqrt().ceil() as usize);
        let (mut at, end) = ((first as usize).max(i.saturating_sub(wide)), line.len().min(i + wide + 1));
        while at < end {
            let (low, off) = (&low[at..][..STEP], &square[middle + at - i..][..STEP]);
            if low.iter().zip(off).fold(false, |any, (low, off)| any | (low + off < most)) {
                for (k, (low, off)) in (at..end).zip(low.iter().zip(off)) {
                    if low + off < most {
                        most = best.met(&line[k], *off, k);
                    }
                }
            }
            at += STEP;
        }
        own(i).copy_from_slice(&best.off[..lanes]);
    }
}

fn all_nearer(count: usize, reach: usize, square: &[f32], out: Shared<f32>, from: usize, stride: usize, lines: usize) {
    let mut rows = Rows { line: vec![[0.0; LANES]; count], low: vec![f32::INFINITY; count + STEP] };
    for at in (0..lines).step_by(LANES) {
        nearer(&mut rows, reach, square, out, from + at, stride, LANES.min(lines - at));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn planes(
    solid: Given<bool>,
    shape: &[usize; 3],
    square: Given<f32>,
    reach: usize,
    mut out: Filled<f32>,
) {
    let (wide, tall) = (shape[1], shape[2]);
    for (solid, out) in solid.chunks_exact(tall).zip(out.chunks_exact_mut(tall)) {
        along(solid, &square[square.len() / 2..], out);
    }
    let (many, out) = (out.len() / (wide * tall), out.among_threads());
    for x in 0..many {
        all_nearer(wide, reach, &square, out, x * wide * tall, tall, tall);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn lines(
    shape: &[usize; 3],
    square: Given<f32>,
    reach: usize,
    out: Shared<f32>,
    from: usize,
    to: usize,
) {
    let [deep, wide, tall] = *shape;
    for y in from..to {
        all_nearer(deep, reach, &square, out, y * tall, wide * tall, tall);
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
        for (i, row) in plane.chunks_exact_mut(many).enumerate() {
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
