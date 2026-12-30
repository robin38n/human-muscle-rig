mod handed;

use handed::{Filled, Given, Shared};
use std::array::from_fn;
use std::ops::Range;
use std::sync::atomic::{AtomicI64, Ordering};

const SIDE: usize = 3;
const LANES: usize = 4;
const TOGETHER: usize = 512;
const FIXED: i64 = -1;
const RELAXED: f64 = 0.97;
const LEAST: f64 = 0.25;
const NEAR: f64 = 1.2;
const LOOKED: usize = 32;
const TRIES: usize = 6;

type Row = [f32; LANES];
type Sum = [f64; LANES];
type Beside = [[u32; SIDE]; 2];
type Links = [[f32; SIDE]; 2];

pub struct Matrix {
    beside: Vec<Beside>,
    value: Vec<[[f64; SIDE]; 2]>,
    diagonal: Vec<f64>,
    wall: Vec<f64>,
    walled: Range<usize>,
    links: Vec<Links>,
    root: Vec<f32>,
    inverse: Vec<f32>,
    pivot: Vec<f32>,
    middle: Vec<f32>,
    more: Vec<f32>,
}

fn pivots(beside: &[Beside], value: &[[[f64; SIDE]; 2]], diagonal: &[f64]) -> Vec<f64> {
    let above: Vec<f64> = value.iter().map(|halves| halves[1].iter().sum()).collect();
    let mut pivot = vec![0.0; diagonal.len()];
    for (i, full) in diagonal.iter().enumerate() {
        let mut left = *full;
        for (j, a) in beside[i][0].iter().zip(&value[i][0]).filter(|(j, _)| (**j as usize) < diagonal.len()) {
            let j = *j as usize;
            left -= (a * a + RELAXED * a * (above[j] - a)) / pivot[j];
        }
        let sound = if left < LEAST * full { *full } else { left };
        pivot[i] = if sound > 0.0 { sound } else { 1.0 };
    }
    pivot
}

fn made(beside: Vec<Beside>, value: Vec<[[f64; SIDE]; 2]>, diagonal: Vec<f64>, wall: &[f64]) -> Box<Matrix> {
    let size = diagonal.len();
    let pivot = pivots(&beside, &value, &diagonal);
    let root: Vec<f64> = pivot.iter().map(|pivot| pivot.sqrt()).collect();
    let of = |i: usize, half: usize, k: usize| {
        root.get(beside[i][half][k] as usize).map_or(0.0, |other| (-value[i][half][k] / (root[i] * other)) as f32)
    };
    let begin = wall.iter().position(|wall| *wall != 0.0).unwrap_or(size);
    Box::new(Matrix {
        links: (0..size).map(|i| from_fn(|half| from_fn(|k| of(i, half, k)))).collect(),
        inverse: root.iter().map(|root| (1.0 / root) as f32).collect(),
        middle: diagonal.iter().zip(&pivot).map(|(full, pivot)| (full / pivot - 2.0) as f32).collect(),
        more: wall.iter().zip(&pivot).map(|(wall, pivot)| (wall / pivot) as f32).collect(),
        root: root.iter().map(|root| *root as f32).collect(),
        pivot: pivot.iter().map(|pivot| *pivot as f32).collect(),
        walled: begin..size,
        wall: wall.to_vec(),
        beside,
        value,
        diagonal,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn matrix(
    first: Given<i32>,
    column: Given<i32>,
    given: Given<f64>,
    wall: Given<f64>,
) -> Option<Box<Matrix>> {
    let size = first.len() - 1;
    let mut beside = vec![[[size as u32; SIDE]; 2]; size];
    let (mut value, mut diagonal) = (vec![[[0.0; SIDE]; 2]; size], vec![0.0; size]);
    for (row, span) in first.windows(2).enumerate() {
        let mut many = [0; 2];
        for at in span[0] as usize..span[1] as usize {
            let other = column[at] as usize;
            assert!(other < size);
            if other == row {
                diagonal[row] = given[at];
                continue;
            }
            let half = usize::from(other > row);
            if many[half] == SIDE {
                return None;
            }
            beside[row][half][many[half]] = other as u32;
            value[row][half][many[half]] = given[at];
            many[half] += 1;
        }
    }
    Some(made(beside, value, diagonal, &wall))
}

#[unsafe(no_mangle)]
pub extern "C" fn lattice(
    shape: &[usize; 3],
    number: Given<i64>,
    limb: Given<i64>,
    joined: Given<bool>,
    fixed: Given<f32>,
    wall: Given<f64>,
    mut right: Filled<f64>,
) -> Box<Matrix> {
    let (size, wide, step) = (wall.len(), fixed.len() / number.len(), [shape[1] * shape[2], shape[2], 1]);
    let mut beside = vec![[[size as u32; SIDE]; 2]; size];
    let (mut value, mut diagonal) = (vec![[[0.0; SIDE]; 2]; size], vec![0.0; size]);
    for (cell, own) in number.iter().enumerate().filter(|(_, own)| **own >= 0) {
        let (own, at) = (*own as usize, [cell / step[0], cell / step[1] % shape[1], cell % shape[2]]);
        for k in 0..2 * SIDE {
            let (half, axis) = (k / SIDE, if k < SIDE { k } else { 2 * SIDE - 1 - k });
            if at[axis] == [0, shape[axis] - 1][half] {
                continue;
            }
            let other = if half == 0 { cell - step[axis] } else { cell + step[axis] };
            if number[other] == FIXED {
                let row = right[own * wide..][..wide].iter_mut().zip(&fixed[other * wide..][..wide]);
                row.for_each(|(right, fixed)| *right += f64::from(*fixed));
                diagonal[own] += 1.0;
            } else if number[other] >= 0 && (limb[cell] == limb[other] || joined[cell] && joined[other]) {
                beside[own][half][k % SIDE] = number[other] as u32;
                value[own][half][k % SIDE] = -1.0;
                diagonal[own] += 1.0;
            }
        }
    }
    made(beside, value, diagonal, &wall)
}

#[unsafe(no_mangle)]
pub extern "C" fn dismissed(matrix: Box<Matrix>) {
    drop(matrix);
}

#[inline(always)]
fn taken(sum: &mut Row, beside: &[u32; SIDE], links: &[f32; SIDE], of: &[Row]) {
    for (other, link) in beside.iter().zip(links) {
        let other = unsafe { of.get_unchecked(*other as usize) };
        for c in 0..LANES {
            sum[c] = link.mul_add(other[c], sum[c]);
        }
    }
}

#[inline(never)]
fn settled(whole: &mut Sum, part: &Row) {
    for c in 0..LANES {
        whole[c] += f64::from(part[c]);
    }
}

#[inline(never)]
fn dot(a: &[Row], b: &[Row]) -> Sum {
    let mut whole = [0.0; LANES];
    for (a, b) in a.chunks(TOGETHER).zip(b.chunks(TOGETHER)) {
        let mut part = [0.0; LANES];
        for (a, b) in a.iter().zip(b) {
            for c in 0..LANES {
                part[c] = a[c].mul_add(b[c], part[c]);
            }
        }
        settled(&mut whole, &part);
    }
    whole
}

#[inline(never)]
fn backward(held: &Matrix, way: &[Row], back: &mut [Row]) {
    for (i, ((beside, links), way)) in held.beside.iter().zip(&held.links).zip(way).enumerate().rev() {
        let mut sum = *way;
        taken(&mut sum, &beside[1], &links[1], back);
        back[i] = sum;
    }
}

#[inline(never)]
fn forward<const WALLED: bool>(
    held: &Matrix,
    rows: Range<usize>,
    walls: &Row,
    way: &[Row],
    back: &[Row],
    forth: &mut [Row],
) {
    let lattice = held.beside[rows.clone()].iter().zip(&held.links[rows.clone()]);
    let own = held.middle[rows.clone()].iter().zip(&held.more[rows.clone()]);
    let given = way[rows.clone()].iter().zip(&back[rows.clone()]);
    for (i, (((beside, links), (middle, more)), (way, back))) in rows.zip(lattice.zip(own).zip(given)) {
        let mut sum: Row = from_fn(|c| {
            let middle = if WALLED { walls[c].mul_add(*more, *middle) } else { *middle };
            middle.mul_add(back[c], way[c])
        });
        taken(&mut sum, &beside[0], &links[0], forth);
        forth[i] = sum;
    }
}

#[inline(never)]
fn joined(back: &[Row], forth: &mut [Row]) {
    for (back, forth) in back.iter().zip(forth) {
        for c in 0..LANES {
            forth[c] += back[c];
        }
    }
}

#[inline(never)]
fn moved(by: &Row, back: &[Row], inverse: &[f32], x: &mut [Row]) {
    for ((back, inverse), x) in back.iter().zip(inverse).zip(x) {
        for c in 0..LANES {
            x[c] = by[c].mul_add(*inverse * back[c], x[c]);
        }
    }
}

#[inline(never)]
fn lessened(by: &Row, pushed: &[Row], pivot: &[f32], left: &mut [Row]) -> (Sum, Sum) {
    let (mut long, mut heavy) = ([0.0; LANES], [0.0; LANES]);
    let given = pushed.chunks(TOGETHER).zip(pivot.chunks(TOGETHER));
    for ((pushed, pivot), left) in given.zip(left.chunks_mut(TOGETHER)) {
        let (mut plain, mut weighed) = ([0.0; LANES], [0.0; LANES]);
        for ((pushed, pivot), left) in pushed.iter().zip(pivot).zip(left) {
            let mut mine = *left;
            for c in 0..LANES {
                mine[c] = (-by[c]).mul_add(pushed[c], mine[c]);
            }
            for c in 0..LANES {
                plain[c] = mine[c].mul_add(mine[c], plain[c]);
            }
            for c in 0..LANES {
                weighed[c] = (*pivot * mine[c]).mul_add(mine[c], weighed[c]);
            }
            *left = mine;
        }
        settled(&mut long, &plain);
        settled(&mut heavy, &weighed);
    }
    (long, heavy)
}

#[inline(never)]
fn turned(keep: &Row, left: &[Row], way: &mut [Row]) {
    for (left, way) in left.iter().zip(way) {
        for c in 0..LANES {
            way[c] = keep[c].mul_add(way[c], left[c]);
        }
    }
}

#[inline(never)]
fn unswept(held: &Matrix, left: &[Row], out: &mut [Row]) {
    let lattice = held.beside.iter().zip(&held.links).zip(&held.root);
    for ((((beside, links), root), mine), out) in lattice.zip(left).zip(out) {
        let mut sum: Row = from_fn(|c| *root * mine[c]);
        taken(&mut sum, &beside[0], &links[0].map(|link| -*root * link), left);
        *out = sum;
    }
}

fn over(a: &Sum, b: &Sum, on: impl Fn(usize) -> bool) -> Row {
    from_fn(|c| if on(c) && b[c] != 0.0 { (a[c] / b[c]) as f32 } else { 0.0 })
}

fn length(of: &[f64]) -> f64 {
    of.iter().map(|v| v * v).sum::<f64>().sqrt()
}

struct Asked {
    column: usize,
    enough: f64,
    walls: f64,
    steps: usize,
    tries: usize,
}

struct Lanes<'a> {
    held: &'a Matrix,
    x: Vec<Row>,
    left: Vec<Row>,
    way: Vec<Row>,
    back: Vec<Row>,
    forth: Vec<Row>,
    walls: Row,
    before: Sum,
    off: Sum,
    since: [usize; LANES],
}

impl<'a> Lanes<'a> {
    fn of(held: &'a Matrix) -> Self {
        let size = held.diagonal.len();
        let empty = |many| vec![[0.0; LANES]; many];
        Self {
            held,
            x: empty(size),
            left: empty(size + 1),
            way: empty(size),
            back: empty(size + 1),
            forth: empty(size + 1),
            walls: [0.0; LANES],
            before: [0.0; LANES],
            off: [1.0; LANES],
            since: [0; LANES],
        }
    }

    fn begin(&mut self, lane: usize, walls: f64, residual: &[f64]) {
        let held = self.held;
        let (mut now, mut weighed) = (0.0, 0.0);
        for (i, r) in residual.iter().enumerate() {
            let mut sum = held.inverse[i] * *r as f32;
            for (other, link) in held.beside[i][0].iter().zip(&held.links[i][0]) {
                sum = link.mul_add(self.left[*other as usize][lane], sum);
            }
            self.left[i][lane] = sum;
            self.way[i][lane] = sum;
            self.x[i][lane] = 0.0;
            let v = f64::from(held.root[i] * sum);
            now += f64::from(sum) * f64::from(sum);
            weighed += v * v;
        }
        self.walls[lane] = walls as f32;
        self.before[lane] = now;
        self.off[lane] = if weighed > 0.0 { length(residual) / weighed.sqrt() } else { 1.0 };
        self.since[lane] = 0;
    }

    fn step(&mut self, asked: &[Option<Asked>; LANES]) -> [bool; LANES] {
        let (held, size) = (self.held, self.x.len());
        backward(held, &self.way, &mut self.back);
        let (open, walled) = (0..held.walled.start, held.walled.clone());
        forward::<false>(held, open, &self.walls, &self.way, &self.back, &mut self.forth);
        forward::<true>(held, walled, &self.walls, &self.way, &self.back, &mut self.forth);
        let (back, forth) = (&self.back[..size], &mut self.forth[..size]);
        joined(back, forth);
        let by = over(&self.before, &dot(&self.way, forth), |c| asked[c].is_some());
        moved(&by, back, &held.inverse, &mut self.x);
        let (now, guess) = lessened(&by, forth, &held.pivot, &mut self.left[..size]);
        turned(&over(&now, &self.before, |_| true), &self.left[..size], &mut self.way);
        self.before = now;
        let looks: [bool; LANES] = from_fn(|c| {
            self.since[c] += 1;
            let near = |asked: &Asked| guess[c].sqrt() * self.off[c] < NEAR * asked.enough;
            asked[c].as_ref().is_some_and(|asked| near(asked) || self.since[c] >= LOOKED)
        });
        if !looks.contains(&true) {
            return looks;
        }
        unswept(held, &self.left, forth);
        let long = dot(forth, forth);
        from_fn(|c| {
            if !looks[c] {
                return false;
            }
            self.since[c] = 0;
            if guess[c] > 0.0 {
                self.off[c] = (long[c] / guess[c]).sqrt();
            }
            asked[c].as_ref().is_some_and(|asked| long[c].sqrt() < asked.enough)
        })
    }
}

impl Matrix {
    fn residual(&self, walls: f64, b: &[f64], x: &[f64], out: &mut [f64]) {
        let lattice = self.beside.iter().zip(&self.value).zip(self.diagonal.iter().zip(&self.wall));
        for ((((beside, value), (diagonal, wall)), (mine, b)), out) in lattice.zip(x.iter().zip(b)).zip(out) {
            let mut sum = walls.mul_add(*wall, *diagonal) * mine;
            for (other, value) in beside.as_flattened().iter().zip(value.as_flattened()) {
                sum = value.mul_add(x.get(*other as usize).map_or(0.0, |x| *x), sum);
            }
            *out = b - sum;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn solved(
    held: &Matrix,
    right: Given<f64>,
    tasks: Given<[i64; 2]>,
    rtol: f64,
    most: usize,
    next: &AtomicI64,
    x: Shared<f64>,
    steps: Shared<i64>,
) {
    let size = held.diagonal.len();
    let wide = right.len() / size;
    let (mut lanes, mut b, mut left) = (Lanes::of(held), vec![vec![0.0; size]; LANES], vec![0.0; size]);
    let mut asked: [Option<Asked>; LANES] = from_fn(|_| None);
    let found = |column: usize| unsafe { x.part_of_this_thread_alone(column * size, size) };
    let done = |column: usize, count: i64| unsafe { steps.part_of_this_thread_alone(column, 1)[0] = count };
    loop {
        for lane in 0..LANES {
            while asked[lane].is_none() {
                let column = next.fetch_add(1, Ordering::Relaxed) as usize;
                let Some([from, walls]) = tasks.get(column) else { break };
                for (b, row) in b[lane].iter_mut().zip(right.chunks_exact(wide)) {
                    *b = row[*from as usize];
                }
                let (enough, walls) = (rtol * length(&b[lane]), *walls as f64);
                if enough == 0.0 {
                    found(column).fill(0.0);
                    done(column, 0);
                    continue;
                }
                held.residual(walls, &b[lane], found(column), &mut left);
                if length(&left) < enough {
                    done(column, 0);
                    continue;
                }
                lanes.begin(lane, walls, &left);
                asked[lane] = Some(Asked { column, enough, walls, steps: 0, tries: 1 });
            }
        }
        if asked.iter().all(Option::is_none) {
            return;
        }
        let near = lanes.step(&asked);
        for lane in 0..LANES {
            let Some(mine) = &mut asked[lane] else { continue };
            mine.steps += 1;
            if !near[lane] && mine.steps < most {
                continue;
            }
            let x = found(mine.column);
            for (x, row) in x.iter_mut().zip(&lanes.x) {
                *x += f64::from(row[lane]);
            }
            held.residual(mine.walls, &b[lane], x, &mut left);
            if length(&left) < mine.enough {
                done(mine.column, mine.steps as i64);
            } else if mine.steps < most && mine.tries < TRIES {
                lanes.begin(lane, mine.walls, &left);
                mine.tries += 1;
                continue;
            } else {
                done(mine.column, -1);
            }
            asked[lane] = None;
        }
    }
}
