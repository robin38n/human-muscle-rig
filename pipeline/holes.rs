mod alike;
mod handed;

use alike::run;
use handed::{Filled, Given};
use std::array::from_fn;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const fn beside(most: i32) -> [u32; 27] {
    let mut near = [0; 27];
    let mut pair = 0;
    while pair < 27 * 27 {
        let (a, b) = ((pair / 27) as i32, (pair % 27) as i32);
        let away = [a / 9 - b / 9, a / 3 % 3 - b / 3 % 3, a % 3 - b % 3];
        let squares = away[0] * away[0] + away[1] * away[1] + away[2] * away[2];
        let next = away[0] * away[0] < 2 && away[1] * away[1] < 2 && away[2] * away[2] < 2;
        if a != b && next && squares <= most {
            near[a as usize] |= 1 << b;
        }
        pair += 1;
    }
    near
}

const MIDDLE: usize = 13;
const BY_FACES: [u32; 27] = beside(1);
const BY_CORNERS: [u32; 27] = beside(3);
const FACES: u32 = BY_FACES[MIDDLE];
const EDGES: u32 = beside(2)[MIDDLE];
const ALL: u32 = BY_CORNERS[MIDDLE];

fn pieces(room: u32, from: u32, near: &[u32; 27]) -> usize {
    let (mut left, mut many) = (room & from, 0);
    while left != 0 {
        let mut piece = left & left.wrapping_neg();
        let mut next = piece;
        while next != 0 {
            let more = near[next.trailing_zeros() as usize] & room & !piece;
            next &= next - 1;
            piece |= more;
            next |= more;
        }
        left &= !piece;
        many += 1;
    }
    many
}

fn around(shape: &[usize; 3], at: usize, mut visit: impl FnMut(usize, usize)) {
    let place = [at / (shape[1] * shape[2]), at / shape[2] % shape[1], at % shape[2]];
    for near in 0..27 {
        let [x, y, z] = [near / 9, near / 3 % 3, near % 3];
        let [x, y, z] = [place[0] + x, place[1] + y, place[2] + z];
        if (1..=shape[0]).contains(&x) && (1..=shape[1]).contains(&y) && (1..=shape[2]).contains(&z) {
            visit(near, ((x - 1) * shape[1] + y - 1) * shape[2] + z - 1);
        }
    }
}

fn held_around(solid: &[bool], shape: &[usize; 3], at: usize) -> u32 {
    let mut held = 0;
    around(shape, at, |near, there| held |= u32::from(solid[there]) << near);
    held
}

fn may_change(held: u32) -> bool {
    let parts = pieces(held & EDGES, FACES, &BY_FACES);
    if held >> MIDDLE & 1 == 1 {
        held & ALL == 0 || parts == 1 && pieces(!held & ALL, ALL, &BY_CORNERS) == 1
    } else {
        parts == 1
    }
}

fn is_unclear(cube: [bool; 8]) -> bool {
    let across = |a: usize, b: usize| cube[a] == cube[b];
    let crossed = |a: usize, u: usize, v: usize| across(a, a ^ u ^ v) && across(a ^ u, a ^ v) && !across(a, a ^ u);
    let alone = |a: usize| across(a, a ^ 7) && (0..8).filter(|b| across(a, *b)).count() == 2;
    [(1, 2), (1, 4), (2, 4)].iter().any(|(u, v)| crossed(0, *u, *v) || crossed(7, *u, *v)) || (0..4).any(alone)
}

fn unclear(held: u32, cubes: &[bool; 256]) -> usize {
    let of_cube = |cube: usize| {
        let corner =
            |k: usize| (cube >> 2) * 9 + (cube >> 1 & 1) * 3 + (cube & 1) + (k >> 2) * 9 + (k >> 1 & 1) * 3 + (k & 1);
        (0..8).fold(0, |code, k| code | (held >> corner(k) & 1) << k) as usize
    };
    (0..8).filter(|cube| cubes[of_cube(*cube)]).count()
}

struct Queue<'a> {
    turn: &'a [f32],
    waits: Vec<bool>,
    next: BinaryHeap<Reverse<(i32, usize)>>,
}

impl<'a> Queue<'a> {
    fn of(turn: &'a [f32], waits: Vec<bool>) -> Self {
        let mut queue = Queue { turn, waits, next: BinaryHeap::new() };
        queue.next = (0..turn.len()).filter(|at| queue.waits[*at]).map(|at| Reverse(queue.place(at))).collect();
        queue
    }

    fn place(&self, at: usize) -> (i32, usize) {
        let bits = self.turn[at].to_bits() as i32;
        (bits ^ ((bits >> 31) as u32 >> 1) as i32, at)
    }

    fn enter(&mut self, at: usize) {
        if !self.waits[at] {
            self.waits[at] = true;
            self.next.push(Reverse(self.place(at)));
        }
    }

    fn leave(&mut self) -> Option<usize> {
        let Reverse((_, at)) = self.next.pop()?;
        self.waits[at] = false;
        Some(at)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn towards(mut solid: Filled<bool>, shape: &[usize; 3], wanted: Given<bool>, turn: Given<f32>) {
    let mut queue = Queue::of(&turn, solid.iter().zip(wanted.iter()).map(|(is, to)| is != to).collect());
    while let Some(at) = queue.leave() {
        if may_change(held_around(&solid, shape, at)) {
            solid[at] = wanted[at];
            around(shape, at, |_, there| {
                if solid[there] != wanted[there] {
                    queue.enter(there);
                }
            });
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn filled(mut solid: Filled<bool>, shape: &[usize; 3]) {
    let [deep, wide, long] = *shape;
    let mut shut = solid.to_vec();
    let mut next = vec![0; solid.len().min(1)];
    while let Some(at) = next.pop() {
        if shut[at] {
            continue;
        }
        let (x, y, line) = (at / long / wide, at / long % wide, at / long * long);
        let from = at - shut[line..at].iter().rev().take_while(|shut| !**shut).count();
        let to = at + run(false, &shut[at..line + long]);
        shut[from..to].fill(true);
        let (low, high) = ((from - line).saturating_sub(1), (to - line + 1).min(long));
        for beside in
            (x.max(1) - 1..deep.min(x + 2)).flat_map(|x| (y.max(1) - 1..wide.min(y + 2)).map(move |y| x * wide + y))
        {
            let (mut at, end) = (beside * long + low, beside * long + high);
            while at < end {
                at += run(true, &shut[at..end]);
                if at < end {
                    next.push(at);
                    at += run(false, &shut[at..end]);
                }
            }
        }
    }
    solid.iter_mut().zip(shut).for_each(|(solid, shut)| *solid |= !shut);
}

const SEVERAL: i32 = -1;

#[unsafe(no_mangle)]
pub extern "C" fn touching(
    labels: Given<i32>,
    shape: &[usize; 3],
    parts: usize,
    least: usize,
    ways: Given<[i64; 3]>,
    mut out: Filled<[[i64; 3]; 2]>,
) -> usize {
    let empty = |line: &[i32]| line.iter().fold(0, |any, label| any | label) == 0;
    let lines: Vec<&[i32]> =
        labels.chunks_exact(shape[2].max(1)).map(|line| if empty(line) { &[] } else { line }).collect();
    let mut size = vec![0; parts + 1];
    lines.iter().flat_map(|line| line.iter()).for_each(|label| size[*label as usize] += 1);
    let counts = |label: i32| label > 0 && size[label as usize] >= least;
    let one_part = |line: &&[i32]| {
        let mut held = line.iter().copied().filter(|label| counts(*label));
        let first = held.next().unwrap_or(0);
        if held.all(|label| label == first) { first } else { SEVERAL }
    };
    let of_line: Vec<i32> = lines.iter().map(one_part).collect();
    let mut many = 0;
    for [dx, dy, dz] in ways.iter() {
        for (n, line) in lines.iter().enumerate().filter(|(n, _)| of_line[*n] != 0) {
            let [x, y] = [(n / shape[1]) as i64, (n % shape[1]) as i64];
            if !(0..shape[0] as i64).contains(&(x + dx)) || !(0..shape[1] as i64).contains(&(y + dy)) {
                continue;
            }
            let beside = (x + dx) as usize * shape[1] + (y + dy) as usize;
            if of_line[beside] == 0 || of_line[beside] == of_line[n] && of_line[n] != SEVERAL {
                continue;
            }
            for z in (-dz).max(0)..line.len() as i64 - dz.max(&0) {
                let [one, other] = [line[z as usize], lines[beside][(z + dz) as usize]];
                if one != other && counts(one) && counts(other) {
                    if let Some(out) = out.get_mut(many) {
                        *out = [[x, y, z], [x + dx, y + dy, z + dz]];
                    }
                    many += 1;
                }
            }
        }
    }
    many
}

fn beside_unclear(solid: &[bool], shape: &[usize; 3], cubes: &[bool; 256]) -> Vec<bool> {
    let [_, wide, long] = *shape;
    let mut out = vec![false; solid.len()];
    for corner in (0..solid.len()).step_by(long.max(1)).filter(|at| at / long % wide + 1 < wide) {
        let rows = [0, long, wide * long, (wide + 1) * long].map(|off| corner + off);
        if rows[3] >= solid.len() {
            break;
        }
        let across = |z: usize| (0..4).fold(0, |code, k| code | usize::from(solid[rows[k] + z]) << (2 * k));
        let mut last = across(0);
        for z in 1..long {
            let next = across(z);
            if cubes[last | next << 1] {
                rows.iter().for_each(|row| out[row + z - 1..=row + z].fill(true));
            }
            last = next;
        }
    }
    out
}

#[unsafe(no_mangle)]
pub extern "C" fn cleared(mut solid: Filled<bool>, shape: &[usize; 3], turn: Given<f32>) {
    let cubes: [bool; 256] = from_fn(|code| is_unclear(from_fn(|k| code >> k & 1 == 1)));
    let mut queue = Queue::of(&turn, beside_unclear(&solid, shape, &cubes));
    while let Some(at) = queue.leave() {
        let held = held_around(&solid, shape, at);
        if unclear(held ^ 1 << MIDDLE, &cubes) < unclear(held, &cubes) && may_change(held) {
            solid[at] = !solid[at];
            around(shape, at, |_, there| queue.enter(there));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn euler(solid: Given<bool>, shape: &[usize; 3]) -> i64 {
    let [_, wide, long] = *shape;
    let mut sum = 0;
    for (row, cells) in solid.chunks_exact(long.max(1)).enumerate() {
        let beside = |x: usize, y: usize| {
            let there = row.checked_sub(x * wide + y).filter(|_| row % wide >= y && row / wide >= x)?;
            Some(&solid[there * long..(there + 1) * long])
        };
        let rows = [Some(cells), beside(0, 1), beside(1, 0), beside(1, 1)];
        let mut last = [0; 4];
        for z in 0..long {
            let [own, left, under, both] = rows.map(|row| row.map_or(0, |row| i64::from(row[z])));
            let of = |[own, left, under, both]: [i64; 4]| own - own * left - own * under + own * left * under * both;
            let now = [own, left, under, both];
            sum += of(now) - of(from_fn(|k| now[k] * last[k]));
            last = now;
        }
    }
    sum
}
