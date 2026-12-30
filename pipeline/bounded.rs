#![allow(dead_code)]

use crate::algebra::{add, cholesky, dot, forward, solve};
use crate::handed::{higher, lower};
use std::ops::Range;

const ENOUGH: f64 = 1e-10;
const SMOOTHED: f64 = 1e-7;
const LIGHTEST: f64 = 1e-9;
const HEAVIER: f64 = 8.0;
const HEAVIEST: usize = 40;
const NEWTON_STEPS: usize = 120;
const HALVED: usize = 52;
const SETTLED: f64 = 1e-9;
const FITTED: usize = 6;
const NEARLY: f64 = 0.1;
const ALIKE: f64 = 1e-9;

pub trait Problem {
    fn cost(&mut self, x: &[f64]) -> f64;
    fn slopes_there(&mut self, model: &mut Model);

    fn learned(&mut self) -> bool {
        false
    }
}

pub struct Ends<'a> {
    pub low: &'a [f64],
    pub high: &'a [f64],
}

pub struct Ended {
    pub asked: usize,
    pub cost: f64,
}

pub struct Model {
    many: usize,
    pub gram: Vec<f64>,
    pub curve: Vec<f64>,
    pub pull: Vec<f64>,
    values: Vec<f64>,
    slopes: Vec<f64>,
    begins: Vec<usize>,
}

struct Deepest {
    much: f64,
    counted: usize,
}

impl Model {
    pub fn of(many: usize) -> Self {
        let (gram, curve, pull) = (vec![0.0; many * many], vec![0.0; many * many], vec![0.0; many]);
        Self { many, gram, curve, pull, values: Vec::new(), slopes: Vec::new(), begins: Vec::new() }
    }

    fn clear(&mut self) {
        self.gram.fill(0.0);
        self.curve.fill(0.0);
        self.pull.fill(0.0);
        self.values.clear();
        self.slopes.clear();
        self.begins.clear();
    }

    pub fn side(&mut self, value: f64) -> &mut [f64] {
        self.begins.push(self.values.len());
        self.or_deeper(value)
    }

    pub fn or_deeper(&mut self, value: f64) -> &mut [f64] {
        let from = self.slopes.len();
        self.values.push(value);
        self.slopes.resize(from + self.many, 0.0);
        &mut self.slopes[from..]
    }

    fn sides(&self) -> impl Iterator<Item = Range<usize>> {
        let ends = self.begins.iter().skip(1).copied().chain([self.values.len()]);
        self.begins.iter().zip(ends).map(|(begin, end)| *begin..end)
    }

    fn slopes_of(&self, side: usize) -> &[f64] {
        &self.slopes[side * self.many..][..self.many]
    }

    fn deepest(&self, own: Range<usize>, at: &[f64], order: &mut Vec<usize>) -> Deepest {
        order.clear();
        order.extend(own.filter(|side| at[*side] > 0.0));
        order.sort_unstable_by(|a, b| at[*b].total_cmp(&at[*a]).then(a.cmp(b)));
        let (mut sum, mut much) = (0.0, 0.0);
        for (counted, side) in order.iter().enumerate() {
            if at[*side] <= much {
                return Deepest { much, counted };
            }
            sum += at[*side];
            much = sum / ((counted + 1) as f64 + SMOOTHED);
        }
        Deepest { much, counted: order.len() }
    }

    fn sides_at(&self, step: &[f64], at: &mut Vec<f64>) {
        at.clear();
        at.extend(
            self.values.iter().zip(self.slopes.chunks_exact(self.many)).map(|(value, own)| value + dot(own, step)),
        );
    }

    fn stiffen(&self, step: &[f64], space: &mut Space, bowl: &mut [f64], way: &mut [f64]) {
        let mut stiffen = |much: f64, slopes: &[f64]| {
            for (column, slope) in bowl.chunks_exact_mut(self.many).zip(slopes).filter(|(_, slope)| **slope != 0.0) {
                add(column, much * slope, slopes);
            }
        };
        self.sides_at(step, &mut space.at);
        for own in self.sides() {
            let Deepest { much, counted } = self.deepest(own, &space.at, &mut space.order);
            if let [side] = space.order[..counted] {
                add(way, -much, self.slopes_of(side));
                stiffen(1.0 / (1.0 + SMOOTHED), self.slopes_of(side));
                continue;
            }
            let mut mean = vec![0.0; self.many];
            for side in &space.order[..counted] {
                add(way, (much - space.at[*side]) / SMOOTHED, self.slopes_of(*side));
                add(&mut mean, 1.0 / counted as f64, self.slopes_of(*side));
            }
            for side in &space.order[..counted] {
                let off: Vec<f64> = self.slopes_of(*side).iter().zip(&mean).map(|(own, mean)| own - mean).collect();
                stiffen(1.0 / SMOOTHED, &off);
            }
            if counted > 0 {
                stiffen(counted as f64 / (counted as f64 + SMOOTHED), &mean);
            }
        }
    }

    pub fn here(&self) -> (Vec<f64>, Vec<f64>) {
        let (mut bowl, mut way) = (self.gram.clone(), self.pull.iter().map(|pull| -pull).collect::<Vec<f64>>());
        self.stiffen(&vec![0.0; self.many], &mut Space::default(), &mut bowl, &mut way);
        (way, bowl)
    }

    fn height(&self, bowl: &[f64], held: &[f64], step: &[f64], space: &mut Space) -> f64 {
        let columns = bowl.chunks_exact(self.many).zip(step).zip(held.iter().zip(&self.pull));
        let mut sum = columns.fold(0.0, |sum, ((column, own), (held, pull))| {
            sum + own * (0.5 * (dot(column, step) + held * own) + pull)
        });
        self.sides_at(step, &mut space.at);
        for own in self.sides() {
            let Deepest { much, counted } = self.deepest(own, &space.at, &mut space.order);
            let off = space.order[..counted].iter().fold(0.0, |sum, side| sum + (space.at[*side] - much).powi(2));
            sum += 0.5 * (much * much + off / SMOOTHED);
        }
        sum
    }
}

#[derive(Default)]
struct Space {
    at: Vec<f64>,
    order: Vec<usize>,
}

struct Search<'a> {
    model: &'a Model,
    sizes: &'a [f64],
    room: Vec<[f64; 2]>,
    bowl: Vec<f64>,
    root: Vec<f64>,
    way: Vec<f64>,
    fixed: Vec<bool>,
    at: Vec<f64>,
    by: Vec<f64>,
    space: Space,
}

impl Search<'_> {
    fn far(&self, step: &[f64]) -> f64 {
        step.iter().zip(self.sizes).fold(0.0, |sum, (step, size)| sum + step * step * size).sqrt()
    }

    fn bend(&mut self, held: &[f64], step: &[f64]) {
        let many = step.len();
        self.root.copy_from_slice(&self.bowl);
        for (k, column) in self.bowl.chunks_exact(many).enumerate() {
            self.way[k] = -(self.model.pull[k] + dot(column, step) + held[k] * step[k]);
            self.root[k * many + k] += held[k];
        }
        self.model.stiffen(step, &mut self.space, &mut self.root, &mut self.way);
    }

    fn pushed_out(&self, step: &[f64], k: usize) -> bool {
        let [low, high] = self.room[k];
        step[k] <= low && self.way[k] <= 0.0 || step[k] >= high && self.way[k] >= 0.0
    }

    fn hold(&mut self) {
        let many = self.way.len();
        for k in (0..many).filter(|k| self.fixed[*k]) {
            (0..many).for_each(|n| (self.root[k * many + n], self.root[n * many + k]) = (0.0, 0.0));
            (self.root[k * many + k], self.way[k]) = (1.0, 0.0);
        }
    }

    fn given_back(&self, step: &[f64]) -> Option<usize> {
        let inwards = (0..step.len()).filter(|k| self.fixed[*k] && !self.pushed_out(step, *k));
        let pulls = |k: &usize| self.way[*k].powi(2) / self.sizes[*k];
        inwards.reduce(|best, k| if pulls(&k) > pulls(&best) * (1.0 + ALIKE) { k } else { best })
    }

    fn slope_along(&mut self, much: f64, begun: f64, bend: f64) -> f64 {
        let Self { model, at, by, space, .. } = self;
        space.at.clear();
        space.at.extend(at.iter().zip(by.iter()).map(|(at, by)| much.mul_add(*by, *at)));
        model.sides().fold(much.mul_add(bend, begun), |sum, own| {
            let Deepest { much, counted } = model.deepest(own, &space.at, &mut space.order);
            match &space.order[..counted] {
                [side] => much.mul_add(by[*side], sum),
                these => these.iter().fold(sum, |sum, side| sum + (space.at[*side] - much) / SMOOTHED * by[*side]),
            }
        })
    }

    fn best_along(&mut self, held: &[f64], step: &[f64]) -> (f64, bool) {
        let (mut begun, mut bend, mut most) = (0.0, 0.0, 1.0);
        for (k, column) in self.bowl.chunks_exact(step.len()).enumerate() {
            let (way, [low, high]) = (self.way[k], self.room[k]);
            begun += way * (self.model.pull[k] + dot(column, step) + held[k] * step[k]);
            bend += way * (dot(column, &self.way) + held[k] * way);
            let end = if way < 0.0 { low } else { high };
            most = if way == 0.0 { most } else { lower(most, higher((end - step[k]) / way, 0.0)) };
        }
        self.model.sides_at(step, &mut self.at);
        self.by.clear();
        self.by.extend(self.model.slopes.chunks_exact(step.len()).map(|own| dot(own, &self.way)));
        let (steepest, last) = (self.slope_along(0.0, begun, bend), self.slope_along(most, begun, bend));
        if last <= SETTLED * steepest.abs() {
            return (most, most == 1.0 && last >= -SETTLED * steepest.abs());
        }
        let (mut short, mut long) = (0.0, most);
        for _ in 0..HALVED {
            let middle = 0.5 * (short + long);
            *if self.slope_along(middle, begun, bend) < 0.0 { &mut short } else { &mut long } = middle;
        }
        (short, false)
    }

    fn lowest(&mut self, held: &[f64], step: &mut [f64]) -> bool {
        let many = step.len();
        step.fill(0.0);
        self.bend(held, step);
        self.fixed = (0..many).map(|k| self.pushed_out(step, k)).collect();
        let mut settled = false;
        for _ in 0..NEWTON_STEPS {
            if settled {
                let Some(back) = self.given_back(step) else { return true };
                self.fixed[back] = false;
            }
            self.hold();
            if !cholesky(&mut self.root, many) {
                return false;
            }
            solve(&self.root, &mut self.way);
            let much;
            (much, settled) = self.best_along(held, step);
            for (k, step) in step.iter_mut().enumerate() {
                let (way, [low, high]) = (self.way[k], self.room[k]);
                let end = if way < 0.0 { low } else { high };
                let met = way != 0.0 && higher((end - *step) / way, 0.0) <= much && much < 1.0;
                *step = if met { end } else { lower(higher(way.mul_add(much, *step), low), high) };
                self.fixed[k] |= met;
            }
            self.bend(held, step);
        }
        true
    }

    fn held_by(&mut self, damping: f64, step: &mut [f64]) -> Option<f64> {
        let held: Vec<f64> = self.sizes.iter().map(|size| damping * size).collect();
        self.lowest(&held, step).then(|| self.far(step))
    }

    fn within(&mut self, radius: f64, step: &mut [f64]) -> Option<f64> {
        let (mut damping, mut far) = (0.0, self.held_by(0.0, step));
        for _ in 0..HEAVIEST {
            if far.is_none() {
                damping = higher(LIGHTEST, damping * HEAVIER);
                far = self.held_by(damping, step);
            }
        }
        let firm = damping;
        for _ in 0..FITTED {
            let now = far?;
            if now <= radius * (1.0 + NEARLY) && (damping == firm || now >= radius * (1.0 - NEARLY)) {
                break;
            }
            self.way.iter_mut().zip(step.iter().zip(self.sizes)).for_each(|(way, (step, size))| *way = step * size);
            self.hold();
            if !cholesky(&mut self.root, step.len()) {
                return far;
            }
            forward(&self.root, &mut self.way);
            let slope = dot(&self.way, &self.way) / now;
            damping = higher(damping + (now - radius) / radius * now / slope, firm);
            far = self.held_by(damping, step);
        }
        far
    }

    fn promised(&mut self, curved: bool, step: &[f64]) -> f64 {
        let none = vec![0.0; step.len()];
        self.pick(curved);
        let begun = self.model.height(&self.bowl, &none, &none, &mut self.space);
        begun - self.model.height(&self.bowl, &none, step, &mut self.space)
    }

    fn pick(&mut self, curved: bool) {
        self.bowl.copy_from_slice(&self.model.gram);
        if curved {
            add(&mut self.bowl, 1.0, &self.model.curve);
        }
    }
}

pub fn least(problem: &mut impl Problem, ends: &Ends, x: &mut [f64], most: usize) -> Ended {
    let many = x.len();
    let within = |x: &mut [f64]| {
        for (x, (low, high)) in x.iter_mut().zip(ends.low.iter().zip(ends.high)) {
            *x = lower(higher(*x, *low), *high);
        }
    };
    within(x);
    let (mut cost, mut asked, mut radius, mut curved) = (problem.cost(x), 1, f64::INFINITY, false);
    let (mut model, mut sizes, mut step) = (Model::of(many), vec![0.0; many], vec![0.0; many]);
    loop {
        model.clear();
        problem.slopes_there(&mut model);
        for (k, size) in sizes.iter_mut().enumerate() {
            *size = higher(*size, model.gram[k * many + k]);
        }
        let firm: Vec<f64> = sizes.iter().map(|size| if *size > 0.0 { *size } else { 1.0 }).collect();
        let mut search = Search {
            model: &model,
            sizes: &firm,
            room: (0..many).map(|k| [ends.low[k] - x[k], ends.high[k] - x[k]]).collect(),
            bowl: vec![0.0; many * many],
            root: vec![0.0; many * many],
            way: vec![0.0; many],
            fixed: Vec::new(),
            at: Vec::new(),
            by: Vec::new(),
            space: Space::default(),
        };
        loop {
            search.pick(curved);
            let Some(far) = search.within(radius, &mut step) else {
                return Ended { asked, cost };
            };
            let (other, promised) = (search.promised(!curved, &step), search.promised(curved, &step));
            if promised <= ENOUGH * cost || asked >= most {
                return Ended { asked, cost };
            }
            let mut there: Vec<f64> = x.iter().zip(&step).map(|(x, step)| x + step).collect();
            within(&mut there);
            let found = problem.cost(&there);
            asked += 1;
            let gain = cost - found;
            let kept = gain / promised;
            curved ^= (gain - other).abs() < (gain - promised).abs();
            if kept > 0.75 {
                radius = higher(radius, 3.0 * far);
            } else if !(kept > 0.25) {
                let surprise = 1.0 - kept;
                let share = if surprise.is_finite() { (0.5 / surprise).cbrt() } else { 0.0 };
                radius = far * lower(higher(share, 0.05), 0.5);
            }
            if kept > 1e-3 {
                x.copy_from_slice(&there);
                cost = found;
                break;
            }
            if problem.learned() {
                problem.cost(x);
                (asked, radius) = (asked + 1, f64::INFINITY);
                break;
            }
        }
    }
}
