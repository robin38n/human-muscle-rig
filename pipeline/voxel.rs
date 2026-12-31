mod alike;
mod handed;

use alike::run;
use handed::{Filled, Given, Real, Shared, added_as_scipy_rounds, higher, lower};
use std::array::from_fn;
use std::ops::{Add, Div, Mul, Range, Sub};
use std::sync::atomic::{AtomicBool, Ordering};

const LANES: usize = 16;
const SCIPY_ROUNDS_PRODUCTS_FROM: usize = 10;
const IN_BLOCKS_OF: usize = 8;

fn own<'a, T>(of: Shared<'a, T>, from: usize, many: usize) -> &'a mut [T] {
    unsafe { of.part_of_this_thread_alone(from, many) }
}

trait Number:
    Copy + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    fn of(count: usize) -> Self;
    fn rounded_up(self) -> Self;
    fn whole(self) -> usize;
}

macro_rules! number {
    ($kind:ty) => {
        impl Number for $kind {
            fn of(count: usize) -> Self {
                count as Self
            }
            fn rounded_up(self) -> Self {
                self.ceil()
            }
            fn whole(self) -> usize {
                self as usize
            }
        }
    };
}

number!(f32);
number!(f64);

struct Line<T> {
    ahead: Vec<T>,
    limit: T,
    number: T,
    step: T,
}

impl<T: Number> Line<T> {
    fn fill(&self, solid: &[bool], out: &mut [T]) {
        let number = |z: usize| self.number + T::of(z) * self.step;
        let mut begin = 0;
        while begin < solid.len() {
            let end = begin + run(false, &solid[begin..]);
            let gap = &mut out[begin..end];
            let near = match (begin, end == solid.len()) {
                (0, true) => return gap.fill(self.limit),
                (0, false) => 0,
                (_, true) => gap.len(),
                (_, false) => gap.len().div_ceil(2),
            };
            let (left, right) = gap.split_at_mut(near);
            let (before, after) = (number(begin.max(1) - 1), number(end));
            left.iter_mut().zip(&self.ahead).for_each(|(out, ahead)| *out = *ahead + before);
            right.iter_mut().rev().zip(&self.ahead).for_each(|(out, ahead)| *out = *ahead + after);
            begin = end + run(true, &solid[end..]);
            out[end..begin].iter_mut().zip(end..).for_each(|(out, z)| *out = number(z));
        }
    }
}

type Row<T> = [T; LANES];

fn fold<T: Number>(row: &Row<T>, one: fn(T, T) -> T) -> T {
    let eight: [T; 8] = from_fn(|l| one(row[l], row[l + 8]));
    let four: [T; 4] = from_fn(|l| one(eight[l], eight[l + 4]));
    one(one(four[0], four[1]), one(four[2], four[3]))
}

struct Site<T> {
    at: usize,
    off: Row<T>,
    from: Row<T>,
}

fn enter<T: Number>(sites: &mut Vec<Site<T>>, at: usize, off: Row<T>, scale: T) {
    let from = loop {
        let Some(last) = sites.last() else { break [T::of(0); LANES] };
        let (apart, middle) = (scale * T::of(2 * (at - last.at)), T::of(at + last.at) / T::of(2));
        let from: Row<T> = from_fn(|l| ((off[l] - last.off[l]) / apart + middle).rounded_up());
        if !from.iter().zip(&last.from).fold(true, |all, (from, last)| all & (from <= last)) {
            break from;
        }
        sites.pop();
    };
    sites.push(Site { at, off, from });
}

#[derive(Clone, Copy)]
struct Bundle<'a, T> {
    out: Shared<'a, T>,
    from: usize,
    stride: usize,
    lanes: usize,
}

impl<'a, T> Bundle<'a, T> {
    fn row(self, i: usize) -> &'a mut [T] {
        own(self.out, self.from + i * self.stride, self.lanes)
    }
}

struct Reach<T> {
    square: Vec<T>,
    scale: T,
    limit: T,
    cells: usize,
}

fn settle<T: Number>(line: &mut [Row<T>], sites: &[Site<T>], reach: &Reach<T>, rows: Range<usize>, bundle: Bundle<T>) {
    let Reach { square, cells: reach, .. } = reach;
    for (j, site) in sites.iter().enumerate() {
        let first = fold(&site.from, lower).whole();
        let last = sites.get(j + 1).map_or(usize::MAX, |next| fold(&next.from, higher).whole());
        let first = rows.start.max(first).max((site.at + 1).saturating_sub(*reach));
        let last = rows.end.min(last).min(site.at.saturating_add(*reach));
        if first < last {
            let squares = &square[square.len() / 2 + first - site.at..];
            for (row, square) in line[first..last].iter_mut().zip(squares) {
                *row = from_fn(|l| lower(site.off[l] + *square, row[l]));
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

fn nearer<T: Number>(line: &mut [Row<T>], sites: &mut Vec<Site<T>>, reach: &Reach<T>, bundle: Bundle<T>) {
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
        if off.iter().fold(true, |all, off| all & (*off < reach.scale)) {
            if begin < at {
                enter(sites, at, off, reach.scale);
                settle(line, sites, reach, begin..at, bundle);
            }
            sites.clear();
            sites.push(Site { at, off, from: [T::of(0); LANES] });
            begin = at + 1;
        } else if fold(&off, lower) < reach.limit {
            enter(sites, at, off, reach.scale);
        }
    }
    settle(line, sites, reach, begin..line.len(), bundle);
}

impl<T: Number> Reach<T> {
    fn of(count: usize, scale: T, limit: T, cells: usize) -> Self {
        let square = (0..2 * count + 1).map(|k| scale * T::of(k.abs_diff(count).pow(2))).collect();
        Self { square, scale, limit, cells }
    }

    fn along(&self, out: Shared<T>, from: usize, stride: usize, lines: usize) {
        let count = self.square.len() / 2;
        let (mut line, mut sites) = (vec![[T::of(0); LANES]; count], Vec::with_capacity(count));
        for at in (0..lines).step_by(LANES) {
            let bundle = Bundle { out, from: from + at, stride, lanes: LANES.min(lines - at) };
            nearer(&mut line, &mut sites, self, bundle);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn planes(solid: Given<bool>, shape: &[usize; 3], limit: f32, mut out: Filled<f32>) {
    let (wide, tall) = (shape[1], shape[2]);
    let ahead = (1..tall + 1).map(|k| lower((k * k) as f32, limit)).collect();
    let line = Line { ahead, limit, number: 0.0, step: 0.0 };
    for (solid, out) in solid.chunks_exact(tall).zip(out.chunks_exact_mut(tall)) {
        line.fill(solid, out);
    }
    let (many, out, reach) =
        (out.len() / (wide * tall), out.among_threads(), Reach::of(wide, 1.0, limit, limit.sqrt() as usize));
    for x in 0..many {
        reach.along(out, x * wide * tall, tall, tall);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn lines(shape: &[usize; 3], limit: f32, out: Shared<f32>, from: usize, to: usize) {
    let (wide, tall, reach) = (shape[1], shape[2], Reach::of(shape[0], 1.0, limit, limit.sqrt() as usize));
    for y in from..to {
        reach.along(out, y * tall, wide * tall, tall);
    }
}

fn numbers(shape: &[usize; 3]) -> usize {
    shape.iter().product::<usize>().next_power_of_two()
}

#[unsafe(no_mangle)]
pub extern "C" fn signed(squares: Given<f32>, solid: Given<bool>, reach: f64, depth: f64, mut out: Filled<f64>) {
    for (out, (square, solid)) in out.iter_mut().zip(squares.iter().zip(solid.iter())) {
        let away = lower(f64::from(*square).sqrt(), if *solid { depth } else { reach }) - 0.5;
        *out = if *solid { -away } else { away };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn below(field: Given<f32>, level: f32, mut out: Filled<bool>) {
    out.iter_mut().zip(field.iter()).for_each(|(out, value)| *out = *value < level);
}

#[unsafe(no_mangle)]
pub extern "C" fn among(numbers: Given<u16>, table: Given<bool>, mut out: Filled<bool>) {
    let mut held = vec![false; usize::from(u16::MAX) + 1];
    held.iter_mut().zip(table.iter()).for_each(|(held, of)| *held = *of);
    let held: &[bool; 1 << 16] = held.first_chunk().expect("a place for every number");
    out.iter_mut().zip(numbers.iter()).for_each(|(out, number)| *out = held[usize::from(*number)]);
}

#[unsafe(no_mangle)]
pub extern "C" fn uphill(field: Given<f64>, shape: &[usize; 3], h: f64, floor: f64, mut out: Filled<f64>) {
    let [deep, wide, tall] = *shape;
    let all = field.len();
    let (first, rest) = out.split_at_mut(all);
    let (second, third) = rest.split_at_mut(all);
    let step = |at: usize, count: usize, stride: usize, cell: usize| {
        let (low, high) = (at.saturating_sub(1), (at + 1).min(count - 1));
        let apart = if high - low == 2 { 2.0 * h } else { h };
        (field[cell + (high - at) * stride] - field[cell - (at - low) * stride]) / apart
    };
    let mut cell = 0;
    for x in 0..deep {
        for y in 0..wide {
            for z in 0..tall {
                let way = [step(x, deep, wide * tall, cell), step(y, wide, tall, cell), step(z, tall, 1, cell)];
                let long = higher((way[0] * way[0] + way[1] * way[1] + way[2] * way[2]).sqrt(), floor);
                (first[cell], second[cell], third[cell]) = (way[0] / long, way[1] / long, way[2] / long);
                cell += 1;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nearest_in_planes(solid: Given<bool>, shape: &[usize; 3], from: usize, mut out: Filled<f64>) {
    let ([deep, wide, tall], scale) = (*shape, numbers(shape) as f64);
    let ahead = (1..tall + 1).map(|k| scale * (k * k) as f64).collect();
    let mut line = Line { ahead, limit: f64::INFINITY, number: 0.0, step: (deep * wide) as f64 };
    for (n, (solid, out)) in solid.chunks_exact(tall).zip(out.chunks_exact_mut(tall)).enumerate() {
        line.number = (n % wide * deep + from + n / wide) as f64;
        line.fill(solid, out);
    }
    let (many, out) = (out.len() / (wide * tall), out.among_threads());
    let reach = Reach::of(wide, scale, f64::INFINITY, usize::MAX);
    for x in 0..many {
        reach.along(out, x * wide * tall, tall, tall);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nearest_in_lines(shape: &[usize; 3], out: Shared<f64>, from: usize, to: usize) {
    let ([deep, wide, tall], numbers) = (*shape, numbers(shape));
    let reach = Reach::of(deep, numbers as f64, f64::INFINITY, usize::MAX);
    for y in from..to {
        reach.along(out, y * tall, wide * tall, tall);
        for x in 0..deep {
            for out in own(out, (x * wide + y) * tall, tall) {
                let number = *out as usize % numbers;
                let (z, rest) = (number / (deep * wide), number % (deep * wide));
                *out = f64::from_bits(((rest % deep * wide + rest / deep) * tall + z) as u64);
            }
        }
    }
}

fn cells(corners: [f64; 3], many: usize) -> Range<usize> {
    let [a, b, c] = corners;
    let (least, most) = (lower(a, lower(b, c)).ceil(), higher(a, higher(b, c)).floor() + 1.0);
    least as usize..many.min(most as usize)
}

#[unsafe(no_mangle)]
pub extern "C" fn crossed(
    field: Given<f32>,
    shape: &[usize; 3],
    level: f64,
    out: Shared<bool>,
    from: usize,
    to: usize,
) {
    let [_, wide, tall] = *shape;
    if wide < 2 || tall < 2 {
        return;
    }
    let side = |value: f32| if f64::from(value) > level { 1u8 } else { 2 };
    let pairs = |x: usize, into: &mut [u8]| {
        let lines = field[x * wide * tall..][..wide * tall].chunks_exact(tall);
        for ((here, beside), into) in lines.clone().zip(lines.skip(1)).zip(into.chunks_exact_mut(tall)) {
            into.iter_mut().zip(here.iter().zip(beside)).for_each(|(into, (a, b))| *into = side(*a) | side(*b));
        }
    };
    let (mut under, mut over, mut both) = (vec![0; (wide - 1) * tall], vec![0; (wide - 1) * tall], vec![0; tall]);
    pairs(from, &mut under);
    for x in from..to {
        pairs(x + 1, &mut over);
        for (y, (under, over)) in under.chunks_exact(tall).zip(over.chunks_exact(tall)).enumerate() {
            both.iter_mut().zip(under.iter().zip(over)).for_each(|(both, (a, b))| *both = a | b);
            let out = own(out, ((x + 1) * wide + y + 1) * tall + 1, tall - 1);
            out.iter_mut().zip(both.iter().zip(&both[1..])).for_each(|(out, (a, b))| *out = a | b == 3);
        }
        std::mem::swap(&mut under, &mut over);
    }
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
    let apart = if radius >= SCIPY_ROUNDS_PRODUCTS_FROM { radius / IN_BLOCKS_OF * IN_BLOCKS_OF } else { 0 };
    for (sum, own) in sum.iter_mut().zip(row(radius)) {
        *sum = own * share[radius];
    }
    let added = |sum: f64, pair: f64, r: usize| {
        if r < apart { sum + pair * share[r] } else { added_as_scipy_rounds(sum, pair, share[r]) }
    };
    let pairs = |r: usize| row(r).iter().zip(row(2 * radius - r));
    for r in (0..radius / 2 * 2).step_by(2) {
        for (sum, ((a, b), (c, d))) in sum.iter_mut().zip(pairs(r).zip(pairs(r + 1))) {
            *sum = added(added(*sum, a + b, r), c + d, r + 1);
        }
    }
    if radius % 2 == 1 {
        for (sum, (a, b)) in sum.iter_mut().zip(pairs(radius - 1)) {
            *sum = added(*sum, a + b, radius - 1);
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
            let radius = share.len() / 2;
            let (before, rest) = line.split_at_mut(radius);
            let (middle, after) = rest.split_at_mut(length);
            middle.iter_mut().zip(&*row).for_each(|(line, own)| *line = (*own).into());
            for (ends, places) in [(before, &place[..radius]), (after, &place[radius + length..])] {
                ends.iter_mut().zip(places).for_each(|(line, at)| *line = row[*at].into());
            }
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

type Span = [usize; 2];

const NOWHERE: Span = [usize::MAX, 0];

fn hull(a: Span, b: Span) -> Span {
    [a[0].min(b[0]), a[1].max(b[1])]
}

fn span(near: &[bool]) -> Span {
    let from = run(false, near);
    if from == near.len() { NOWHERE } else { [from, near.len() - near.iter().rev().take_while(|near| !**near).count()] }
}

fn smoothed_near<T: Real>(
    field: &[T],
    shape: &[usize; 3],
    near: &[bool],
    place: &[usize],
    share: &[f64],
    out: &mut [T],
) {
    let ([deep, wide, tall], more) = (*shape, share.len() - 1);
    let (along_x, rest) = place.split_at(deep + more);
    let (along_y, along_z) = rest.split_at(wide + more);
    let wanted: Vec<Span> = near.chunks_exact(tall).map(span).collect();
    let longer =
        |[from, to]: Span| [from.saturating_sub(more / 2), if from < to { tall.min(to + more / 2) } else { 0 }];
    let mut asked = vec![NOWHERE; wanted.len()];
    for (n, own) in wanted.iter().enumerate().filter(|(_, own)| own[0] < own[1]) {
        for y in &along_y[n % wide..=n % wide + more] {
            let beside = &mut asked[n / wide * wide + y];
            *beside = hull(*beside, longer(*own));
        }
    }
    let widen = |into: &mut [f64], line: &[T], [from, to]: Span| {
        if from < to {
            into[from..to].iter_mut().zip(&line[from..to]).for_each(|(into, own)| *into = (*own).into());
        }
    };
    let (mut half, mut plane) = (vec![T::rounded(0.0); field.len()], vec![0.0; deep.max(wide) * tall]);
    let (mut sum, mut line) = (vec![0.0; tall], vec![0.0; tall + more]);
    for y in 0..wide {
        let mut read = vec![NOWHERE; deep];
        for x in 0..deep {
            along_x[x..=x + more].iter().for_each(|beside| read[*beside] = hull(read[*beside], asked[x * wide + y]));
        }
        for (x, read) in read.iter().enumerate() {
            widen(&mut plane[x * tall..][..tall], &field[(x * wide + y) * tall..][..tall], *read);
        }
        for x in 0..deep {
            let [from, to] = asked[x * wide + y];
            if from < to {
                weighed(&mut sum[from..to], share, |r| &plane[along_x[x + r] * tall..][from..to]);
                let half = &mut half[(x * wide + y) * tall..][from..to];
                half.iter_mut().zip(&sum[from..to]).for_each(|(half, sum)| *half = T::rounded(*sum));
            }
        }
    }
    for x in 0..deep {
        for y in 0..wide {
            let at = x * wide + y;
            widen(&mut plane[y * tall..][..tall], &half[at * tall..][..tall], asked[at]);
        }
        for y in 0..wide {
            let [from, to] = wanted[x * wide + y];
            if from < to {
                let [low, high] = longer([from, to]);
                weighed(&mut sum[low..high], share, |r| &plane[along_y[y + r] * tall..][low..high]);
                let line = &mut line[from..to + more];
                line.iter_mut().zip(&along_z[from..]).for_each(|(line, z)| *line = T::rounded(sum[*z]).into());
                weighed(&mut sum[from..to], share, |r| &line[r..][..to - from]);
                let out = &mut out[(x * wide + y) * tall..][from..to];
                out.iter_mut().zip(&sum[from..to]).for_each(|(out, sum)| *out = T::rounded(*sum));
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn smoothed_singles_near(
    field: Given<f32>,
    shape: &[usize; 3],
    near: Given<bool>,
    place: Given<usize>,
    share: Given<f64>,
    mut out: Filled<f32>,
) {
    smoothed_near(&field, shape, &near, &place, &share, &mut out);
}

fn as_bytes(words: &mut [u64]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), 8 * words.len()) }
}

struct Bits {
    shape: [usize; 3],
    stride: usize,
    of: Vec<u64>,
}

impl Bits {
    fn filled(shape: [usize; 3], word: u64) -> Self {
        let stride = shape[2].div_ceil(64) + 1;
        Self { shape, stride, of: vec![word; shape[0] * shape[1] * stride + 1] }
    }

    fn of(solid: &[bool], shape: [usize; 3]) -> Self {
        let mut bits = Self::filled(shape, 0);
        let lines = bits.of.chunks_exact_mut(bits.stride);
        for (line, solid) in lines.zip(solid.chunks_exact(shape[2].max(1))) {
            let (eights, rest) = solid.as_chunks::<8>();
            let bytes = as_bytes(&mut line[1..]);
            for (byte, eight) in bytes.iter_mut().zip(eights) {
                let ones = u64::from_le(unsafe { eight.as_ptr().cast::<u64>().read_unaligned() });
                *byte = (ones.wrapping_mul(0x0102040810204080) >> 56) as u8;
            }
            for (k, cell) in rest.iter().enumerate() {
                bytes[eights.len()] |= u8::from(*cell) << k;
            }
        }
        bits
    }

    fn unpack(&mut self, out: &mut [bool]) {
        let lines = self.of.chunks_exact_mut(self.stride);
        for (line, out) in lines.zip(out.chunks_exact_mut(self.shape[2].max(1))) {
            let (eights, rest) = out.as_chunks_mut::<8>();
            let bytes = as_bytes(&mut line[1..]);
            for (eight, byte) in eights.iter_mut().zip(bytes.iter()) {
                let kept = u64::from(*byte).wrapping_mul(0x0101010101010101) & 0x8040201008040201;
                let ones = (kept.wrapping_add(0x7f7f7f7f7f7f7f7f) >> 7) & 0x0101010101010101;
                unsafe { eight.as_mut_ptr().cast::<u64>().write_unaligned(ones.to_le()) }
            }
            for (k, cell) in rest.iter_mut().enumerate() {
                *cell = (bytes[eights.len()] >> k) & 1 != 0;
            }
        }
    }

    fn line(&self, x: i64, y: i64) -> Option<usize> {
        let [deep, wide, _] = self.shape;
        let inside = (0..deep as i64).contains(&x) && (0..wide as i64).contains(&y);
        inside.then(|| (x as usize * wide + y as usize) * self.stride)
    }

    fn end(&self) -> u64 {
        u64::MAX >> (self.shape[2].wrapping_neg() % 64)
    }
}

#[inline(always)]
fn shifted(from: &[u64], by: i64, into: &mut [u64], met: impl Fn(u64, u64) -> u64) {
    let (words, bits) = (into.len(), by.unsigned_abs() as u32);
    let here = &from[1..1 + words];
    if by >= 0 {
        for ((into, here), before) in into.iter_mut().zip(here).zip(&from[..words]) {
            *into = met(*into, (here << bits) | ((before >> 1) >> (63 - bits)));
        }
    } else {
        for ((into, here), after) in into.iter_mut().zip(here).zip(&from[2..2 + words]) {
            *into = met(*into, (here >> bits) | ((after << 1) << (63 - bits)));
        }
    }
}

type Columns = [(Vec<i64>, Vec<[i64; 2]>)];

fn combined<const ALL: bool>(bits: &Bits, columns: &Columns) -> Bits {
    let [deep, wide, _] = bits.shape;
    let none = if ALL { u64::MAX } else { 0 };
    let met = |a: u64, b: u64| if ALL { a & b } else { a | b };
    let (mut out, stride) = (Bits::filled(bits.shape, none), bits.stride);
    let (inner, plane) = (bits.of.len() - 2, wide * stride);
    for (along, across) in columns {
        let mut thick = vec![none; inner + 2];
        for by in along {
            shifted(&bits.of, *by, &mut thick[1..=inner], met);
        }
        for [dx, dy] in across {
            let (first, last) = ((*dy).max(0) as usize, (wide as i64 + dy.min(&0)).max(0) as usize);
            for x in 0..deep {
                let into = &mut out.of[x * plane..][..plane];
                let from = x as i64 - dx;
                if !(0..deep as i64).contains(&from) || first >= last {
                    if ALL {
                        into.fill(0);
                    }
                    continue;
                }
                let start = from as usize * plane + (first as i64 - dy) as usize * stride;
                let (below, rest) = into.split_at_mut(first * stride);
                let (middle, above) = rest.split_at_mut((last - first) * stride);
                middle.iter_mut().zip(&thick[start..]).for_each(|(into, value)| *into = met(*into, *value));
                if ALL {
                    below.fill(0);
                    above.fill(0);
                }
            }
        }
    }
    let end = bits.end();
    for line in out.of.chunks_exact_mut(stride) {
        line[0] = 0;
        line[stride - 1] &= end;
    }
    out.of[inner + 1] = 0;
    out
}

#[unsafe(no_mangle)]
pub extern "C" fn morphed(
    solid: Given<bool>,
    shape: &[usize; 3],
    steps: Given<[i64; 3]>,
    eroding: Given<bool>,
    mut out: Filled<bool>,
) {
    let mut steps: Vec<[i64; 3]> = steps.to_vec();
    steps.sort_unstable();
    let mut columns: Vec<(Vec<i64>, Vec<[i64; 2]>)> = Vec::new();
    for column in steps.chunk_by(|a, b| a[..2] == b[..2]) {
        let along: Vec<i64> = column.iter().map(|step| step[2]).collect();
        let at = [column[0][0], column[0][1]];
        match columns.iter_mut().find(|(own, _)| *own == along) {
            Some((_, across)) => across.push(at),
            None => columns.push((along, vec![at])),
        }
    }
    if out.is_empty() {
        return;
    }
    let mut bits = Bits::of(&solid, *shape);
    for all in eroding.iter() {
        bits = if *all { combined::<true>(&bits, &columns) } else { combined::<false>(&bits, &columns) };
    }
    bits.unpack(&mut out);
}

#[unsafe(no_mangle)]
pub extern "C" fn around(
    solid: Given<bool>,
    shape: &[usize; 3],
    steps: Given<[i64; 3]>,
    mut out: Filled<[i64; 3]>,
) -> usize {
    let [deep, wide, tall] = *shape;
    if solid.is_empty() {
        return 0;
    }
    let bits = Bits::of(&solid, *shape);
    let (stride, end) = (bits.stride, bits.end());
    let held: Vec<bool> = bits.of.chunks_exact(stride).map(|line| line.iter().any(|word| *word != 0)).collect();
    let mut columns: Vec<[i64; 2]> = steps.iter().map(|step| [step[0], step[1]]).collect();
    columns.sort_unstable();
    columns.dedup();
    let mut reachable = vec![false; held.len()];
    for (n, _) in held.iter().enumerate().filter(|(_, held)| **held) {
        for [dx, dy] in &columns {
            if let Some(at) = bits.line((n / wide) as i64 - dx, (n % wide) as i64 - dy) {
                reachable[at / stride] = true;
            }
        }
    }
    let (mut left, mut reached) = (vec![0u64; stride - 1], vec![0u64; stride - 1]);
    let (mut near, mut found) = (Vec::new(), 0);
    for x in 0..deep {
        for y in 0..wide {
            if !reachable[x * wide + y] {
                continue;
            }
            near.clear();
            for step in steps.iter() {
                if let Some(at) = bits.line(x as i64 + step[0], y as i64 + step[1]) {
                    if held[at / stride] {
                        near.push((*step, at));
                    }
                }
            }
            let own = (x * wide + y) * stride;
            left.iter_mut().zip(&bits.of[own + 1..]).for_each(|(left, solid)| *left = !solid);
            left[stride - 2] &= end;
            for ([dx, dy, dz], at) in &near {
                let square = dx * dx + dy * dy + dz * dz;
                reached.fill(u64::MAX);
                shifted(&bits.of[*at..at + stride + 1], -dz, &mut reached, |a, b| a & b);
                for (w, value) in reached.iter().enumerate() {
                    let mut new = value & left[w];
                    left[w] &= !new;
                    while new != 0 {
                        let z = 64 * w + new.trailing_zeros() as usize;
                        let from = ((x as i64 + dx) * wide as i64 + y as i64 + dy) * tall as i64 + z as i64 + dz;
                        out[found] = [((x * wide + y) * tall + z) as i64, from, square];
                        found += 1;
                        new &= new - 1;
                    }
                }
            }
        }
    }
    found
}

struct Run {
    cells: Range<usize>,
    part: usize,
}

fn first_of(parts: &mut [usize], mut part: usize) -> usize {
    while parts[part] != part {
        parts[part] = parts[parts[part]];
        part = parts[part];
    }
    part
}

#[unsafe(no_mangle)]
pub extern "C" fn labelled(solid: Given<bool>, shape: &[usize; 3], mut out: Filled<i32>) -> usize {
    let [_, wide, tall] = *shape;
    let (mut runs, mut parts, mut lines) = (Vec::<Run>::new(), Vec::new(), vec![0]);
    for (n, solid) in solid.chunks_exact(tall.max(1)).enumerate() {
        let beside = if n % wide > 0 { lines[n - 1]..lines[n] } else { 0..0 };
        let before = if n >= wide { lines[n - wide]..lines[n - wide + 1] } else { 0..0 };
        let mut near = [beside, before];
        let mut at = run(false, solid);
        while at < tall {
            let cells = at..at + run(true, &solid[at..]);
            let mut part = parts.len();
            parts.push(part);
            for near in &mut near {
                while near.start < near.end && runs[near.start].cells.start < cells.end {
                    if runs[near.start].cells.end > cells.start {
                        let other = first_of(&mut parts, runs[near.start].part);
                        let (low, high) = (part.min(other), part.max(other));
                        (parts[high], part) = (low, low);
                    }
                    if runs[near.start].cells.end > cells.end {
                        break;
                    }
                    near.start += 1;
                }
            }
            at = cells.end + run(false, &solid[cells.end..]);
            runs.push(Run { cells, part });
        }
        lines.push(runs.len());
    }
    let (mut count, mut label) = (0, vec![0; parts.len()]);
    for part in 0..parts.len() {
        let first = first_of(&mut parts, part);
        if first == part {
            count += 1;
            label[part] = count;
        }
        label[part] = label[first];
    }
    for (n, out) in out.chunks_exact_mut(tall.max(1)).enumerate() {
        for run in &runs[lines[n]..lines[n + 1]] {
            out[run.cells.clone()].fill(label[run.part]);
        }
    }
    count as usize
}
