use crate::figure::{Rows, Turn, Vector, about, cross, dot, minus, norm, plus, rotated, rows, times};
use crate::holding::{Body, Held, Scratch, axis};
use std::array::from_fn;

const TOUCH: f64 = 1e-6;
const NEAR: f64 = 0.003;
const WIDE: f64 = 0.05;
const STEPS: usize = 100;
const ROUNDED: f64 = 1e-9;
const BEYOND: f64 = 1e-12;
const TURNED: f64 = 1e-6;

type Flat = [f64; 2];

struct Tip {
    at: Flat,
    along: Option<Flat>,
}

#[derive(Clone, Copy)]
struct Move {
    turn: Rows,
    shift: Vector,
}

impl Move {
    fn put(&self, p: &Vector) -> Vector {
        plus(&rotated(&self.turn, p), &self.shift)
    }
}

fn chain<'a>(points: impl Iterator<Item = &'a Flat>, out: &mut Vec<Flat>) {
    let from = out.len();
    for p in points {
        while let [.., a, b] = out[from..] {
            if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0.0 {
                break;
            }
            out.pop();
        }
        out.push(*p);
    }
    out.pop();
}

fn hull(points: &mut Vec<Flat>) -> Vec<Flat> {
    points.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    points.dedup();
    if points.len() < 3 {
        return points.clone();
    }
    let mut out = Vec::new();
    chain(points.iter(), &mut out);
    chain(points.iter().rev(), &mut out);
    out
}

fn tip(corners: &[Flat], over: Flat) -> Option<Tip> {
    let many = corners.len();
    let edge = |k: usize| {
        let (a, b) = (corners[k], corners[(k + 1) % many]);
        (a, [b[0] - a[0], b[1] - a[1]], [over[0] - a[0], over[1] - a[1]])
    };
    let inside = |k: usize| {
        let (_, way, off) = edge(k);
        way[0] * off[1] - way[1] * off[0] >= 0.0
    };
    if many >= 3 && (0..many).all(inside) {
        return None;
    }
    let mut best = (f64::INFINITY, Tip { at: corners[0], along: None });
    for k in 0..if many >= 3 { many } else { many - 1 } {
        let (a, way, off) = edge(k);
        let square = way[0] * way[0] + way[1] * way[1];
        let share = ((off[0] * way[0] + off[1] * way[1]) / square).clamp(0.0, 1.0);
        let at = [a[0] + share * way[0], a[1] + share * way[1]];
        let far = (over[0] - at[0]).hypot(over[1] - at[1]);
        if far < best.0 {
            let between = 0.0 < share && share < 1.0;
            best = (far, Tip { at, along: between.then(|| way.map(|x| x / square.sqrt())) });
        }
    }
    Some(best.1)
}

fn low(points: &[Vector]) -> f64 {
    points.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min)
}

fn rolled(points: &mut [Vector], mut centre: Vector, height: f64) -> (Vec<Move>, bool) {
    let down = height - low(points);
    let mut now = Move { turn: from_fn(axis), shift: [0.0, down, 0.0] };
    points.iter_mut().for_each(|p| p[1] += down);
    centre[1] += down;
    let mut moves = vec![now];
    for _ in 0..STEPS {
        let mut touching: Vec<Flat> = points.iter().filter(|p| p[1] < height + TOUCH).map(|p| [p[0], p[2]]).collect();
        let Some(Tip { at, along }) = tip(&hull(&mut touching), [centre[0], centre[2]]) else { break };
        let at = [at[0], height, at[1]];
        let mut out = [centre[0] - at[0], 0.0, centre[2] - at[2]];
        if let Some([x, z]) = along {
            let much = out[0] * x + out[2] * z;
            out = [out[0] - much * x, 0.0, out[2] - much * z];
        }
        let size = norm(&out);
        let out = out.map(|x| x / size);
        let beyond = points.iter().filter(|p| p[1] >= height + TOUCH).filter_map(|p| {
            let far = dot(&minus(p, &at), &out);
            (far > BEYOND).then(|| (p[1] - height).atan2(far))
        });
        let angle = beyond.fold(f64::INFINITY, f64::min);
        if angle.is_infinite() {
            return (moves, true);
        }
        let step = rows(about(&cross(&[0.0, 1.0, 0.0], &out), angle.to_degrees()));
        let turned = |p: &Vector| plus(&rotated(&step, &minus(p, &at)), &at);
        points.iter_mut().for_each(|p| *p = turned(p));
        let down = height - low(points);
        points.iter_mut().for_each(|p| p[1] += down);
        centre = turned(&centre);
        centre[1] += down;
        now = Move { turn: times(&step, &now.turn), shift: turned(&now.shift) };
        now.shift[1] += down;
        moves.push(now);
    }
    (moves, false)
}

fn turn_of(rows: &Rows) -> Turn {
    let along: Vector = from_fn(|k| rows[k][k]);
    let w = (1.0 + along[0] + along[1] + along[2]).max(0.0).sqrt() / 2.0;
    let across: Vector = from_fn(|k| rows[(k + 2) % 3][(k + 1) % 3] - rows[(k + 1) % 3][(k + 2) % 3]);
    if w > TURNED {
        let [x, y, z] = across.map(|x| x / (4.0 * w));
        return [x, y, z, w];
    }
    let i = (0..3).fold(0, |most, k| if along[k] > along[most] { k } else { most });
    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
    let r = (1.0 + along[i] - along[j] - along[k]).max(0.0).sqrt();
    let mut out = [0.0; 4];
    out[i] = r / 2.0;
    out[j] = (rows[j][i] + rows[i][j]) / (2.0 * r);
    out[k] = (rows[k][i] + rows[i][k]) / (2.0 * r);
    out
}

fn lowest_of_each_square(points: &[Vector], low: &[f64]) -> Vec<bool> {
    let least = |k: usize| points.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
    let [x, z] = [0, 2].map(|k| (k, least(k)));
    let along = |p: &Vector, (k, least): (usize, f64)| ((p[k] - least) / WIDE) as usize;
    let wide = points.iter().map(|p| along(p, x)).max().map_or(0, |most| most + 1);
    let squares: Vec<usize> = points.iter().map(|p| along(p, z) * wide + along(p, x)).collect();
    let mut lowest = vec![f64::INFINITY; squares.iter().max().map_or(0, |most| most + 1)];
    squares.iter().zip(low).for_each(|(square, low)| lowest[*square] = lowest[*square].min(*low));
    squares.iter().zip(low).map(|(square, low)| lowest[*square] == *low).collect()
}

impl Body<'_> {
    pub fn rest(&self, q: &[Turn], held: &Held, near: &Vector, scratch: &mut Scratch) -> (Turn, Vector) {
        self.stand(q, near, scratch);
        self.unbind(scratch);
        let (centre, height) = (self.masses.centre(&scratch.world), held.target.point[1]);
        let every = self.points_of(held.anchor).iter().map(|n| self.skin.posed(*n, &scratch.skin));
        let every: Vec<Vector> = every.collect();
        let over: Vec<Vector> = every.iter().copied().filter(|p| held.target.over(p)).collect();
        let points = if over.is_empty() { every } else { over };
        let least = low(&points);
        let mut above: Vec<f64> = points.iter().map(|p| p[1] - least).collect();
        let mut some = lowest_of_each_square(&points, &above);
        let last = loop {
            some.iter_mut().zip(&above).for_each(|(some, above)| *some |= *above < NEAR);
            let mut rolling: Vec<Vector> =
                points.iter().zip(&some).filter(|(_, some)| **some).map(|(p, _)| *p).collect();
            let (moves, stopped) = rolled(&mut rolling, centre, height);
            for (above, p) in above.iter_mut().zip(&points) {
                let heights = moves.iter().map(|now| now.put(p)[1]);
                *above = if stopped { 0.0 } else { heights.fold(f64::INFINITY, f64::min) - height };
            }
            if !some.iter().zip(&above).any(|(some, above)| !some && *above < TOUCH + ROUNDED) {
                break moves[moves.len() - 1];
            }
        };
        let pivot = plus(&self.figure.offsets[0], near);
        let root = plus(near, &minus(&last.put(&pivot), &pivot));
        (turn_of(&last.turn), [near[0], root[1], near[2]])
    }
}
