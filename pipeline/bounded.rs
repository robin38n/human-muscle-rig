#![allow(dead_code)]

use crate::algebra::{add, cholesky, dot, forward, solve};
use crate::handed::{higher, lower};

const WITHIN: f64 = 1e-10;
const LEVEL: f64 = 1e-8;
const CHEAPER: f64 = 1e-4;
const MOVED: f64 = 1e-5;
const INSIDE: f64 = 0.995;
const TRIES: usize = 10;
const MET: f64 = 0.01;
const OPEN: f64 = 1e-13;
const RIDGE: f64 = 1e-12;

pub trait Problem {
    fn cost(&mut self, x: &[f64]) -> f64;
    fn slopes_there(&mut self, gram: &mut [f64], pull: &mut [f64]);
}

pub struct Ended {
    pub asked: usize,
    pub cost: f64,
}

fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

fn scaled(x: &[f64], by: &[f64]) -> Vec<f64> {
    x.iter().zip(by).map(|(x, by)| x * by).collect()
}

fn times(x: &mut [f64], much: f64) {
    x.iter_mut().for_each(|x| *x *= much);
}

struct Bowl {
    square: Vec<f64>,
    pull: Vec<f64>,
    root: Vec<f64>,
    seen: Vec<f64>,
}

impl Bowl {
    fn of(gram: &[f64], pull: &[f64], scale: &[f64], held: &[f64]) -> Self {
        let many = pull.len();
        let mut square = gram.to_vec();
        for (k, column) in square.chunks_exact_mut(many).enumerate() {
            column.iter_mut().zip(scale).for_each(|(out, by)| *out *= by * scale[k]);
            column[k] += held[k];
        }
        Self { square, pull: scaled(pull, scale), root: vec![0.0; many * many], seen: vec![0.0; many] }
    }

    fn across(&self, a: &[f64], b: &[f64]) -> f64 {
        self.square.chunks_exact(a.len()).zip(a).fold(0.0, |sum, (column, a)| a.mul_add(dot(column, b), sum))
    }

    fn height(&self, step: &[f64]) -> f64 {
        0.5 * self.across(step, step) + dot(&self.pull, step)
    }

    fn lowest_along(&self, from: Option<&[f64]>, way: &[f64], least: f64, most: f64) -> (f64, f64) {
        let bend = 0.5 * self.across(way, way);
        let slope = dot(&self.pull, way) + from.map_or(0.0, |from| self.across(from, way));
        let begun = from.map_or(0.0, |from| self.height(from));
        let bottom = -0.5 * slope / bend;
        let inner = (bend != 0.0 && least < bottom && bottom < most).then_some(bottom);
        let at = [Some(least), Some(most), inner].into_iter().flatten();
        let heights = at.map(|t| (t, t.mul_add(bend * t + slope, begun)));
        heights.reduce(|best, one| if one.1 < best.1 { one } else { best }).unwrap()
    }

    fn step_at(&mut self, damping: f64, out: &mut [f64]) -> bool {
        let many = out.len();
        self.root.copy_from_slice(&self.square);
        (0..many).for_each(|k| self.root[k * many + k] += damping);
        let found = cholesky(&mut self.root, many);
        let decided = |k: usize| self.root[k * many + k].powi(2) > OPEN * (self.square[k * many + k] + damping);
        let stands = found && (0..many).all(decided);
        if stands {
            out.iter_mut().zip(&self.pull).for_each(|(out, pull)| *out = -pull);
            solve(&self.root, out);
        }
        stands
    }

    fn beyond(&mut self, step: &[f64], radius: f64) -> (f64, f64) {
        self.seen.copy_from_slice(step);
        forward(&self.root, &mut self.seen);
        let length = norm(step);
        (length - radius, -dot(&self.seen, &self.seen) / length)
    }

    fn step_within(&mut self, radius: f64, damping: &mut f64, out: &mut [f64]) {
        let many = out.len();
        let mut firm = 0.0;
        if !self.step_at(firm, out) {
            firm = RIDGE * (0..many).map(|k| self.square[k * many + k]).fold(0.0, higher);
            self.step_at(firm, out);
        }
        if norm(out) <= radius {
            *damping = 0.0;
            return;
        }
        let (beyond, slope) = self.beyond(out, radius);
        let (mut least, mut most) = (firm - beyond / slope, norm(&self.pull) / radius);
        let between = |least: f64, most: f64| higher(0.001 * most, (least * most).sqrt());
        for _ in 0..TRIES {
            if *damping < least || *damping > most {
                *damping = between(least, most);
            }
            self.step_at(*damping, out);
            let (beyond, slope) = self.beyond(out, radius);
            if beyond < 0.0 {
                most = *damping;
            }
            let ratio = beyond / slope;
            least = higher(least, *damping - ratio);
            *damping -= (beyond + radius) * ratio / radius;
            if beyond.abs() < MET * radius {
                break;
            }
        }
        self.step_at(if firm > 0.0 { higher(*damping, firm) } else { *damping }, out);
        let much = radius / norm(out);
        times(out, much);
    }
}

pub struct Ends<'a> {
    pub low: &'a [f64],
    pub high: &'a [f64],
}

impl Ends<'_> {
    fn hold(&self, x: &mut [f64]) {
        for (x, (low, high)) in x.iter_mut().zip(self.low.iter().zip(self.high)) {
            *x = lower(higher(*x, *low), *high);
            let off = |end: f64| if end.is_finite() { WITHIN * higher(end.abs(), 1.0) } else { 0.0 };
            let (low, high) = (low + off(*low), high - off(*high));
            let middle = 0.5 * (low + high);
            *x = if low > high { middle } else { lower(higher(*x, low), high) };
        }
    }

    fn keep_off(&self, x: &mut [f64]) {
        for (x, (low, high)) in x.iter_mut().zip(self.low.iter().zip(self.high)) {
            let (low, high) = (low.next_up(), high.next_down());
            *x = lower(higher(*x, low), high);
        }
    }

    fn hold_a_step(&self, x: &[f64], step: &[f64]) -> bool {
        let ends = self.low.iter().zip(self.high);
        x.iter().zip(step).zip(ends).all(|((x, step), (low, high))| x + step >= *low && x + step <= *high)
    }

    fn room(&self, x: f64, way: f64, k: usize) -> f64 {
        if way == 0.0 { f64::INFINITY } else { higher((self.low[k] - x) / way, (self.high[k] - x) / way) }
    }

    fn first_met(&self, x: &[f64], way: &[f64]) -> f64 {
        x.iter().zip(way).enumerate().fold(f64::INFINITY, |least, (k, (x, way))| lower(least, self.room(*x, *way, k)))
    }

    fn rooms(&self, x: &[f64], pull: &[f64]) -> Vec<(f64, f64)> {
        let each = x.iter().zip(pull).zip(self.low.iter().zip(self.high));
        each.map(|((x, pull), (low, high))| {
            if *pull < 0.0 && high.is_finite() {
                (high - x, -1.0)
            } else if *pull > 0.0 && low.is_finite() {
                (x - low, 1.0)
            } else {
                (1.0, 0.0)
            }
        })
        .collect()
    }
}

struct Step {
    way: Vec<f64>,
    size: f64,
    gain: f64,
}

struct Region<'a> {
    ends: &'a Ends<'a>,
    bowl: Bowl,
    scale: Vec<f64>,
    share: f64,
}

impl Region<'_> {
    fn chosen(&mut self, x: &[f64], radius: f64, damping: &mut f64) -> Step {
        let many = x.len();
        let mut way = vec![0.0; many];
        self.bowl.step_within(radius, damping, &mut way);
        let mut step = scaled(&way, &self.scale);
        if self.ends.hold_a_step(x, &step) {
            return Step { size: norm(&way), gain: -self.bowl.height(&way), way: step };
        }
        let met = self.ends.first_met(x, &step);
        let mut mirrored = way.clone();
        for k in 0..many {
            if self.ends.room(x[k], step[k], k) == met {
                mirrored[k] = -mirrored[k];
            }
        }
        times(&mut way, met);
        times(&mut step, met);
        let there: Vec<f64> = x.iter().zip(&step).map(|(x, step)| x + step).collect();
        let mut tried = Vec::with_capacity(3);
        let to_the_radius = until(&way, &mirrored, radius);
        let to_an_end = self.ends.first_met(&there, &scaled(&mirrored, &self.scale));
        let stride = lower(to_an_end, to_the_radius);
        if stride > 0.0 {
            let least = (1.0 - self.share) * met / stride;
            let most = if stride == to_an_end { self.share * to_an_end } else { to_the_radius };
            if least <= most {
                let (much, height) = self.bowl.lowest_along(Some(&way), &mirrored, least, most);
                times(&mut mirrored, much);
                add(&mut mirrored, 1.0, &way);
                tried.push((height, mirrored));
            }
        }
        times(&mut way, self.share);
        tried.insert(0, (self.bowl.height(&way), way));
        let down: Vec<f64> = self.bowl.pull.iter().map(|pull| -pull).collect();
        let (to_the_radius, to_an_end) = (radius / norm(&down), self.ends.first_met(x, &scaled(&down, &self.scale)));
        let most = if to_an_end < to_the_radius { self.share * to_an_end } else { to_the_radius };
        let (much, height) = self.bowl.lowest_along(None, &down, 0.0, most);
        tried.push((height, down.iter().map(|down| much * down).collect()));
        let (height, way) = tried.into_iter().reduce(|best, one| if one.0 < best.0 { one } else { best }).unwrap();
        Step { size: norm(&way), gain: -height, way: scaled(&way, &self.scale) }
    }
}

fn until(from: &[f64], way: &[f64], radius: f64) -> f64 {
    let (a, b, c) = (dot(way, way), dot(from, way), dot(from, from) - radius * radius);
    let q = -(b + (b * b - a * c).sqrt().copysign(b));
    higher(q / a, c / q)
}

pub fn least(problem: &mut impl Problem, ends: &Ends, x: &mut [f64], most: usize) -> Ended {
    let many = x.len();
    ends.hold(x);
    let (mut gram, mut pull) = (vec![0.0; many * many], vec![0.0; many]);
    let (mut cost, mut asked, mut damping) = (problem.cost(x), 1, 0.0);
    problem.slopes_there(&mut gram, &mut pull);
    let size = |gram: &[f64], k: usize| gram[k * many + k].sqrt();
    let mut sizes: Vec<f64> =
        (0..many).map(|k| size(&gram, k)).map(|size| if size == 0.0 { 1.0 } else { size }).collect();
    let mut radius = {
        let rooms = ends.rooms(x, &pull);
        let far = (0..many).map(|k| {
            let (room, side) = rooms[k];
            x[k] * sizes[k] / (if side == 0.0 { room } else { room * sizes[k] }).sqrt()
        });
        norm(&far.collect::<Vec<_>>())
    };
    if radius == 0.0 {
        radius = 1.0;
    }
    let mut done = false;
    loop {
        let rooms = ends.rooms(x, &pull);
        let steepest = rooms.iter().zip(&pull).fold(0.0, |most, ((room, _), pull)| higher(most, (pull * room).abs()));
        if done || steepest < LEVEL || asked == most {
            return Ended { asked, cost };
        }
        let of_room = |k: usize| if rooms[k].1 == 0.0 { rooms[k].0 } else { rooms[k].0 * sizes[k] };
        let scale: Vec<f64> = (0..many).map(|k| of_room(k).sqrt() / sizes[k]).collect();
        let held: Vec<f64> = (0..many).map(|k| pull[k] * rooms[k].1 / sizes[k]).collect();
        let bowl = Bowl::of(&gram, &pull, &scale, &held);
        let mut region = Region { ends, bowl, scale, share: higher(INSIDE, 1.0 - steepest) };
        let mut gain = -1.0;
        while gain <= 0.0 && asked < most {
            let step = region.chosen(x, radius, &mut damping);
            let mut there: Vec<f64> = x.iter().zip(&step.way).map(|(x, step)| x + step).collect();
            ends.keep_off(&mut there);
            let found = problem.cost(&there);
            asked += 1;
            if !found.is_finite() {
                radius = 0.25 * step.size;
                continue;
            }
            gain = cost - found;
            let ratio = if step.gain > 0.0 {
                gain / step.gain
            } else if step.gain == 0.0 && gain == 0.0 {
                1.0
            } else {
                0.0
            };
            done = (gain < CHEAPER * cost && ratio > 0.25) || norm(&step.way) < MOVED * (MOVED + norm(x));
            if gain > 0.0 {
                x.copy_from_slice(&there);
                cost = found;
            }
            if done {
                break;
            }
            let before = radius;
            if ratio < 0.25 {
                radius = 0.25 * step.size;
            } else if ratio > 0.75 && step.size > 0.95 * radius {
                radius *= 2.0;
            }
            damping *= before / radius;
        }
        if gain > 0.0 && !done && asked < most {
            problem.slopes_there(&mut gram, &mut pull);
            sizes.iter_mut().enumerate().for_each(|(k, sized)| *sized = higher(*sized, size(&gram, k)));
        }
    }
}
