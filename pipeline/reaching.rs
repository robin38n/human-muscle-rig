#![allow(dead_code)]

use crate::algebra::Singular;
use crate::figure::{
    Figure, Place, Rows, STILL, Turn, Vector, about, back, by, cross, dot, minus, mixed, multiplied, norm, plus,
    read_back, rotated, rows, span, times, within,
};
use crate::handed::Given;
use crate::holding::{Body, Held, Scratch, axis, felt, turned};
use std::array::from_fn;
use std::ops::Range;

const STEPS: usize = 30;
const HALVINGS: usize = 12;
const AS_NEAR: f64 = 1.0 + 1e-9;
const STILL_STANDING: f64 = 1e-10;
const LONGEST: f64 = 0.2;
const SLACK: f64 = 1e-3;
const CUT: f64 = 1e-6;
const SETTLED: f64 = 1e-4;
const UNFELT: f64 = 1e-9;
const KNEE_LOCK: f64 = 90.0;
const PAST: f64 = 1e-12;
const FREE: f64 = 1e-9;
const TURNING: f64 = 1e-6;
const SLIDING: f64 = 1e-6;
const UPRIGHT: f64 = 1.0;
const SPREAD: usize = 6;

#[repr(C)]
pub struct Reaching<'a> {
    pub ends: Given<'a, [f64; 2]>,
    pub flexion: Given<'a, usize>,
    pub rotation: Given<'a, usize>,
    pub knee_bends: Given<'a, f64>,
    pub knee_turns: Given<'a, [f64; 2]>,
    pub most: [f64; 2],
    pub align: bool,
}

impl Reaching<'_> {
    fn knee_turn(&self, bend: f64) -> [f64; 2] {
        let (k, share) = within(&self.knee_bends, bend);
        from_fn(|end| mixed(self.knee_turns[k][end], self.knee_turns[k + 1][end], share))
    }
}

#[derive(Clone)]
pub struct Limb {
    pub joints: Vec<usize>,
    pub held: Vec<Held>,
    pub keep: Vec<[Vector; 2]>,
    pub level: Option<[Vector; 2]>,
    pub girdle: Vec<usize>,
    pub knee: Option<usize>,
}

impl Limb {
    fn rows(&self) -> usize {
        3 * self.held.len() + usize::from(self.level.is_some()) + 3 * self.keep.len()
    }
}

#[derive(Clone, Copy)]
pub enum Trouble {
    Far { limb: usize, anchor: usize, metres: f64 },
    Turned { limb: usize, sole: bool, degrees: f64 },
    Unheld,
    NoTurnFree,
    MoreThanOneTurnFree,
    AboutAnUprightAxis,
    FreeToSlide,
}

struct Off {
    metres: f64,
    anchor: usize,
    degrees: f64,
}

#[derive(Default)]
struct Look {
    tall: usize,
    residual: Vec<f64>,
    columns: Vec<f64>,
}

impl Look {
    fn clear(&mut self, tall: usize, wide: usize) {
        self.tall = tall;
        self.residual.clear();
        self.residual.resize(tall, 0.0);
        self.columns.clear();
        self.columns.resize(tall * wide, 0.0);
    }

    fn put(&mut self, row: usize, column: usize, values: &[f64]) {
        self.columns[column * self.tall + row..][..values.len()].copy_from_slice(values);
    }

    fn off(&self) -> f64 {
        self.residual.iter().fold(0.0, |sum, x| x.mul_add(*x, sum)).sqrt()
    }
}

#[derive(Default)]
struct Solver {
    factors: Vec<(Vec<usize>, Singular)>,
    used: usize,
    free: Vec<usize>,
    right: Vec<f64>,
    columns: Vec<f64>,
    found: Vec<f64>,
    step: Vec<f64>,
}

impl Solver {
    fn step_within(&mut self, look: &Look, share: f64, toward: &[f64], low: &[f64], high: &[f64]) {
        let Self { factors, used, free, right, columns, found, step } = self;
        free.clear();
        free.extend(0..toward.len());
        step.clear();
        step.resize(toward.len(), 0.0);
        loop {
            right.clear();
            right.extend(look.residual.iter().map(|x| -share * x));
            columns.clear();
            for (c, column) in look.columns.chunks_exact(look.tall).enumerate() {
                let taken = free.binary_search(&c).is_ok();
                let much = if taken { share * toward[c] } else { step[c] };
                right.iter_mut().zip(column).for_each(|(right, x)| *right -= much * x);
                if taken {
                    columns.extend_from_slice(column);
                }
            }
            if !free.is_empty() {
                found.resize(free.len(), 0.0);
                let entry = factors[..*used].iter().position(|(active, _)| active == free).unwrap_or_else(|| {
                    let slot = *used;
                    if slot == factors.len() {
                        factors.push(Default::default());
                    }
                    let (active, singular) = &mut factors[slot];
                    active.clone_from(free);
                    singular.of(columns, look.tall);
                    *used += 1;
                    slot
                });
                let singular = &mut factors[entry].1;
                singular.least(right, CUT, found);
                free.iter().zip(&*found).for_each(|(c, found)| step[*c] = found + share * toward[*c]);
            }
            let before = free.len();
            free.retain(|c| {
                let inside = step[*c] >= low[*c] - PAST && step[*c] <= high[*c] + PAST;
                if !inside {
                    step[*c] = step[*c].max(low[*c]).min(high[*c]);
                }
                inside
            });
            if free.len() == before {
                return;
            }
        }
    }
}

pub fn step(columns: &[f64], off: &[f64], toward: &[f64], low: &[f64], high: &[f64]) -> Vec<f64> {
    let look = Look { tall: off.len(), residual: off.to_vec(), columns: columns.to_vec() };
    let mut solver = Solver::default();
    solver.step_within(&look, 1.0, toward, low, high);
    solver.step
}

trait Bent {
    fn look(&mut self, x: &[f64], out: &mut Look);
    fn toward(&self, x: &[f64], out: &mut Vec<f64>);
    fn bounds(&self, x: &[f64], low: &mut Vec<f64>, high: &mut Vec<f64>);
    fn steady(&self, x: &[f64], step: &mut [f64]);
}

fn steps(bent: &mut impl Bent, x: &mut Vec<f64>, solver: &mut Solver) -> Vec<f64> {
    let (mut now, mut then) = (Look::default(), Look::default());
    let (mut toward, mut low, mut high) = (Vec::new(), Vec::new(), Vec::new());
    bent.look(x, &mut now);
    for _ in 0..STEPS {
        bent.bounds(x, &mut low, &mut high);
        bent.toward(x, &mut toward);
        toward.iter_mut().for_each(|x| *x = x.to_radians());
        low.iter_mut().zip(&*x).for_each(|(low, x)| *low = (*low - x).to_radians());
        high.iter_mut().zip(&*x).for_each(|(high, x)| *high = (*high - x).to_radians());
        let (before, mut share, mut better) = (now.off().max(SLACK), 1.0, None);
        solver.used = 0;
        for _ in 0..HALVINGS {
            solver.step_within(&now, share, &toward, &low, &high);
            bent.steady(x, &mut solver.step);
            let longest = solver.step.iter().fold(0.0_f64, |most, x| most.max(x.abs()));
            if longest <= LONGEST {
                let next: Vec<f64> = x.iter().zip(&solver.step).map(|(x, step)| x + step.to_degrees()).collect();
                bent.look(&next, &mut then);
                if then.off() <= before * AS_NEAR || longest < STILL_STANDING {
                    better = Some((next, longest));
                    break;
                }
            }
            share /= 2.0;
        }
        let Some((next, longest)) = better else { break };
        *x = next;
        std::mem::swap(&mut now, &mut then);
        if longest < STILL_STANDING {
            break;
        }
    }
    now.residual
}

pub fn turn_of(place: &Place<3>) -> Rows {
    place.map(|[x, y, z, _]| [x, y, z])
}

fn at_of(place: &Place<3>) -> Vector {
    place.map(|[.., at]| at)
}

pub struct Bending<'a> {
    reaching: &'a Reaching<'a>,
    limb: &'a Limb,
    back: Turn,
    starts: Vec<usize>,
    axes: Vec<Vector>,
    authored: Vec<f64>,
    low: Vec<f64>,
    high: Vec<f64>,
    bend: usize,
    turn: Option<usize>,
    before: Vec<Turn>,
}

impl<'a> Bending<'a> {
    fn of(figure: &Figure, reaching: &'a Reaching<'a>, limb: &'a Limb, q: &[Turn]) -> Self {
        let carried = limb.girdle.iter().map(|joint| q[*joint]).reduce(multiplied).unwrap_or(STILL);
        let (mut starts, mut axes, mut authored, mut ends) = (vec![0], Vec::new(), Vec::new(), Vec::new());
        for (n, joint) in limb.joints.iter().enumerate() {
            let columns = span(&figure.first_axis, *joint);
            let turn = if n == 0 { multiplied(carried, q[*joint]) } else { q[*joint] };
            authored.resize(axes.len() + columns.len(), 0.0);
            read_back(
                &figure.axes[columns.clone()],
                turn,
                &reaching.ends[columns.clone()],
                &mut authored[axes.len()..],
            );
            axes.extend_from_slice(&figure.axes[columns.clone()]);
            ends.extend_from_slice(&reaching.ends[columns]);
            starts.push(axes.len());
        }
        let place = |joint: usize, column: usize| {
            let n = limb.joints.iter().position(|own| *own == joint).unwrap();
            starts[n] + column - figure.first_axis[joint]
        };
        let bend = place(limb.joints[1], reaching.flexion[limb.joints[1]]);
        let turn = limb.knee.map(|knee| place(knee, reaching.rotation[knee]));
        let [mut low, high]: [Vec<f64>; 2] = from_fn(|side| ends.iter().map(|ends| ends[side]).collect());
        low[bend] = low[bend].max(authored[bend].min(0.0));
        let before = vec![STILL; axes.len()];
        Self { reaching, limb, back: back(carried), starts, axes, authored, low, high, bend, turn, before }
    }

    fn own(&self, n: usize) -> Range<usize> {
        self.starts[n]..self.starts[n + 1]
    }

    fn many(&self) -> usize {
        self.axes.len()
    }

    fn bounds(&self, theta: &[f64], low: &mut Vec<f64>, high: &mut Vec<f64>) {
        let from = low.len();
        low.extend_from_slice(&self.low);
        high.extend_from_slice(&self.high);
        if let Some(turn) = self.turn {
            let share = (theta[self.bend].max(0.0) / KNEE_LOCK).min(1.0);
            let [least, most] = self.reaching.knee_turn(theta[self.bend]);
            low[from + turn] = (low[from + turn] * share).max(least);
            high[from + turn] = (high[from + turn] * share).min(most);
        }
    }

    fn steady(&self, theta: &[f64], step: &mut [f64]) {
        if let Some(turn) = self.turn {
            let [bend, turned] = [self.bend, turn].map(|k| theta[k] + step[k].to_degrees());
            let [least, most] = self.reaching.knee_turn(bend);
            if turned < least || turned > most {
                step[turn] = (turned.clamp(least, most) - theta[turn]).to_radians();
            }
        }
    }

    fn pose(&mut self, theta: &[f64], q: &mut [Turn]) {
        for (n, joint) in self.limb.joints.iter().enumerate() {
            let mut own = STILL;
            for k in self.own(n) {
                self.before[k] = own;
                own = multiplied(own, about(&self.axes[k], theta[k]));
            }
            q[*joint] = if n == 0 { multiplied(self.back, own) } else { own };
        }
    }

    fn turns(&self, figure: &Figure, world: &[Place<3>], out: &mut Vec<[Vector; 2]>) {
        out.clear();
        for (n, joint) in self.limb.joints.iter().enumerate() {
            let above = turn_of(&world[figure.parents[*joint] as usize]);
            let above = if n == 0 { times(&above, &rows(self.back)) } else { above };
            let at = at_of(&world[*joint]);
            let ways = self.own(n).map(|k| rotated(&above, &rotated(&rows(self.before[k]), &self.axes[k])));
            out.extend(ways.map(|way| [way, at]));
        }
    }

    fn look(
        &self,
        body: &Body,
        scratch: &mut Scratch,
        turns: &[[Vector; 2]],
        (row, columns): (usize, &[usize]),
        out: &mut Look,
    ) {
        let mut row = row;
        for held in &self.limb.held {
            let p = body.at(held, scratch);
            out.residual[row..row + 3].copy_from_slice(&held.target.off(&p));
            for ([way, at], column) in turns.iter().zip(columns) {
                out.put(row, *column, &held.target.fixed(&cross(way, &minus(&p, at))));
            }
            row += 3;
        }
        let end = turn_of(&scratch.world[self.limb.joints[self.limb.joints.len() - 1]]);
        if let Some([local, normal]) = &self.limb.level {
            let now = rotated(&end, local);
            out.residual[row] = dot(normal, &now);
            for ([way, _], column) in turns.iter().zip(columns) {
                out.put(row, *column, &[dot(&cross(way, &now), normal)]);
            }
            row += 1;
        }
        for [local, kept] in &self.limb.keep {
            let now = rotated(&end, local);
            out.residual[row..row + 3].copy_from_slice(&minus(&now, kept));
            for ([way, _], column) in turns.iter().zip(columns) {
                out.put(row, *column, &cross(way, &now));
            }
            row += 3;
        }
    }

    fn off(&self, residual: &[f64]) -> Off {
        let (places, turns) = residual.split_at(3 * self.limb.held.len());
        let (flat, chords) = turns.split_at(usize::from(self.limb.level.is_some()));
        let mut out = Off { metres: f64::NEG_INFINITY, anchor: 0, degrees: 0.0 };
        for (held, off) in self.limb.held.iter().zip(places.as_chunks::<3>().0) {
            if norm(off) > out.metres {
                out = Off { metres: norm(off), anchor: held.anchor, ..out };
            }
        }
        let flat = flat.iter().map(|x| x.abs().min(1.0).asin());
        let chords = chords.as_chunks::<3>().0.iter().map(|chord| 2.0 * (norm(chord) / 2.0).min(1.0).asin());
        Off { degrees: flat.chain(chords).fold(0.0, f64::max).to_degrees(), ..out }
    }

    fn trouble(&self, off: &Off, most: &[f64; 2]) -> Option<Trouble> {
        let limb = self.limb.joints[0];
        if off.metres > most[0] {
            return Some(Trouble::Far { limb, anchor: off.anchor, metres: off.metres });
        }
        (off.degrees > most[1]).then(|| Trouble::Turned { limb, sole: self.limb.knee.is_some(), degrees: off.degrees })
    }
}

struct One<'a, 'b> {
    body: &'a Body<'a>,
    bend: &'a mut Bending<'b>,
    below: &'a [usize],
    q: &'a mut [Turn],
    scratch: &'a mut Scratch,
    rests: bool,
    turns: Vec<[Vector; 2]>,
    columns: Vec<usize>,
}

impl Bent for One<'_, '_> {
    fn look(&mut self, theta: &[f64], out: &mut Look) {
        self.bend.pose(theta, self.q);
        self.body.figure.moved(self.below, self.q, &mut self.scratch.world);
        if self.rests {
            self.body.unbind(self.scratch);
        }
        self.bend.turns(self.body.figure, &self.scratch.world, &mut self.turns);
        out.clear(self.bend.limb.rows(), self.bend.many());
        self.bend.look(self.body, self.scratch, &self.turns, (0, &self.columns), out);
    }

    fn toward(&self, theta: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend(self.bend.authored.iter().zip(theta).map(|(authored, theta)| authored - theta));
    }

    fn bounds(&self, theta: &[f64], low: &mut Vec<f64>, high: &mut Vec<f64>) {
        low.clear();
        high.clear();
        self.bend.bounds(theta, low, high);
    }

    fn steady(&self, theta: &[f64], step: &mut [f64]) {
        self.bend.steady(theta, step);
    }
}

struct Whole<'a, 'b, 'c> {
    body: &'a Body<'a>,
    bends: &'a mut [Bending<'b>],
    starts: Vec<usize>,
    free: &'a [Held],
    carrying: Vec<Vec<usize>>,
    local: &'a [Turn],
    turn: Turn,
    root: Vector,
    centre: Option<Vector>,
    arm: Vector,
    scratch: &'c mut Scratch,
    rests: bool,
    turns: Vec<[Vector; 2]>,
}

impl Whole<'_, '_, '_> {
    fn posed(&mut self, x: &[f64]) -> (Turn, Vector, Vec<Turn>) {
        let rotation: Vector = from_fn(|k| x[k].to_radians());
        let shift: Vector = from_fn(|k| x[k + 3].to_radians());
        let size = norm(&rotation);
        let (mut turn, mut root) = (self.turn, plus(&self.root, &shift));
        if size != 0.0 {
            let spin = by(&rotation.map(|x| x / size), size);
            turn = multiplied(spin, self.turn);
            if self.centre.is_some() {
                root = plus(&root, &minus(&rotated(&rows(spin), &self.arm), &self.arm));
            }
        }
        let mut q = turned(self.local, turn);
        for (bend, own) in self.bends.iter_mut().zip(self.starts.windows(2)) {
            bend.pose(&x[own[0]..own[1]], &mut q);
        }
        (turn, root, q)
    }

    fn many(&self) -> usize {
        self.starts[self.starts.len() - 1]
    }
}

impl Bent for Whole<'_, '_, '_> {
    fn look(&mut self, x: &[f64], out: &mut Look) {
        let (_, root, q) = self.posed(x);
        self.body.stand(&q, &root, self.scratch);
        if self.rests {
            self.body.unbind(self.scratch);
        }
        let shift: Vector = from_fn(|k| x[k + 3].to_radians());
        let pivot = self.centre.map_or(at_of(&self.scratch.world[0]), |centre| plus(&centre, &shift));
        let limbs: usize = self.bends.iter().map(|bend| bend.limb.rows()).sum();
        out.clear(limbs + 3 * self.free.len(), self.many());
        let (mut row, free) = (0, limbs);
        for (k, bend) in self.bends.iter().enumerate() {
            bend.turns(self.body.figure, &self.scratch.world, &mut self.turns);
            for (i, held) in self.free.iter().enumerate() {
                let p = self.body.at(held, self.scratch);
                for (c, [way, at]) in self.turns[..self.carrying[k][i]].iter().enumerate() {
                    out.put(free + 3 * i, self.starts[k] + c, &held.target.fixed(&cross(way, &minus(&p, at))));
                }
            }
            self.turns.extend((0..3).map(|k| [axis(k), pivot]));
            let columns: Vec<usize> = (self.starts[k]..self.starts[k + 1]).chain(0..3).collect();
            bend.look(self.body, self.scratch, &self.turns, (row, &columns), out);
            for (i, held) in bend.limb.held.iter().enumerate() {
                (0..3).for_each(|k| out.put(row + 3 * i, 3 + k, &held.target.fixed(&axis(k))));
            }
            row += bend.limb.rows();
        }
        for (i, held) in self.free.iter().enumerate() {
            let p = self.body.at(held, self.scratch);
            let row = free + 3 * i;
            out.residual[row..row + 3].copy_from_slice(&held.target.off(&p));
            for k in 0..3 {
                out.put(row, k, &held.target.fixed(&cross(&axis(k), &minus(&p, &pivot))));
                out.put(row, 3 + k, &held.target.fixed(&axis(k)));
            }
        }
    }

    fn toward(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend(x[..SPREAD].iter().map(|x| -x));
        let authored = self.bends.iter().flat_map(|bend| &bend.authored);
        out.extend(authored.zip(&x[SPREAD..]).map(|(authored, theta)| authored - theta));
    }

    fn bounds(&self, x: &[f64], low: &mut Vec<f64>, high: &mut Vec<f64>) {
        low.clear();
        high.clear();
        low.resize(SPREAD, f64::NEG_INFINITY);
        high.resize(SPREAD, f64::INFINITY);
        for (bend, own) in self.bends.iter().zip(self.starts.windows(2)) {
            bend.bounds(&x[own[0]..own[1]], low, high);
        }
    }

    fn steady(&self, x: &[f64], step: &mut [f64]) {
        let turn = felt(multiplied(self.turn, self.local[0]), &from_fn(|k| step[k]), UNFELT);
        step[..3].copy_from_slice(&turn);
        for (bend, own) in self.bends.iter().zip(self.starts.windows(2)) {
            bend.steady(&x[own[0]..own[1]], &mut step[own[0]..own[1]]);
        }
    }
}

fn skew([x, y, z]: Vector) -> Rows {
    [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]
}

struct FreeMoves {
    pivot: Vector,
    moves: Vec<[f64; 6]>,
}

impl Body<'_> {
    fn free_moves(&self, limbs: &[Limb], free: &[Held], scratch: &mut Scratch) -> FreeMoves {
        let pivot = at_of(&scratch.world[0]);
        let mut blocks: Vec<[f64; 6]> = Vec::new();
        for held in limbs.iter().flat_map(|limb| &limb.held).chain(free) {
            let p = self.at(held, scratch);
            let p = minus(&p, &held.target.off(&p));
            let ways: [Vector; 6] = from_fn(|k| {
                let moved = if k < 3 { cross(&axis(k), &minus(&p, &pivot)) } else { axis(k - 3) };
                held.target.fixed(&moved)
            });
            blocks.extend((0..3).map(|row| from_fn(|k| ways[k][row])));
        }
        for limb in limbs {
            let end = turn_of(&scratch.world[limb.joints[limb.joints.len() - 1]]);
            if let Some([local, normal]) = &limb.level {
                let [x, y, z] = cross(&rotated(&end, local), normal);
                blocks.push([x, y, z, 0.0, 0.0, 0.0]);
            }
            for [_, kept] in &limb.keep {
                blocks.extend(skew(*kept).map(|[x, y, z]| [-x, -y, -z, 0.0, 0.0, 0.0]));
            }
        }
        let columns: Vec<f64> = (0..6).flat_map(|k| blocks.iter().map(move |row| row[k])).collect();
        let mut found = Singular::default();
        found.of(&columns, blocks.len());
        let moves = (found.rank(FREE * found.size(0))..6).map(|k| from_fn(|i| found.way(k)[i])).collect();
        FreeMoves { pivot, moves }
    }

    fn free_axis(&self, limbs: &[Limb], free: &[Held], scratch: &mut Scratch) -> Option<Vector> {
        let FreeMoves { pivot, moves } = self.free_moves(limbs, free, scratch);
        let turns: Vec<f64> = (0..3).flat_map(|k| moves.iter().map(move |way| way[k])).collect();
        let mut found = Singular::default();
        found.of(&turns, moves.len());
        if moves.is_empty() || found.rank(TURNING) < moves.len() {
            return None;
        }
        let across: Vec<Rows> = moves.iter().map(|way| skew([way[0], way[1], way[2]])).collect();
        let columns: Vec<f64> = (0..3).flat_map(|k| across.iter().flatten().map(move |row| row[k])).collect();
        let right: Vec<f64> = moves.iter().flat_map(|way| [-way[3], -way[4], -way[5]]).collect();
        let mut out = [0.0; 3];
        found.of(&columns, right.len());
        found.least(&right, FREE, &mut out);
        Some(plus(&pivot, &out))
    }

    fn reach(
        &self,
        reaching: &Reaching,
        limb: &Limb,
        q: &mut [Turn],
        root: &Vector,
        scratch: &mut Scratch,
    ) -> (Off, Vec<f64>, Option<Trouble>) {
        let mut bend = Bending::of(self.figure, reaching, limb, q);
        self.stand(q, root, scratch);
        let (mut low, mut high) = (Vec::new(), Vec::new());
        bend.bounds(&bend.authored, &mut low, &mut high);
        let ends = low.iter().zip(&high);
        let mut theta: Vec<f64> =
            bend.authored.iter().zip(ends).map(|(x, (low, high))| x.max(*low).min(*high)).collect();
        let columns = (0..bend.many()).collect();
        let below = self.figure.below(limb.joints[0]);
        let rests = limb.held.iter().any(|held| self.on_its_skin(held));
        let mut one = One { body: self, bend: &mut bend, below, q, scratch, rests, turns: Vec::new(), columns };
        let residual = steps(&mut one, &mut theta, &mut Solver::default());
        bend.pose(&theta, q);
        self.figure.eased_of(q, |joint| limb.joints.contains(&joint));
        let off = bend.off(&residual);
        let trouble = bend.trouble(&off, &reaching.most);
        (off, theta, trouble)
    }

    pub fn bend(
        &self,
        reaching: &Reaching,
        limbs: &[Limb],
        q: &mut [Turn],
        root: &Vector,
        scratch: &mut Scratch,
    ) -> Result<(), Trouble> {
        let troubles: Vec<_> = limbs.iter().map(|limb| self.reach(reaching, limb, q, root, scratch).2).collect();
        troubles.into_iter().flatten().next().map_or(Ok(()), Err)
    }

    pub fn settle(
        &self,
        reaching: &Reaching,
        limbs: &[Limb],
        local: &[Turn],
        (turn, root): (Turn, Vector),
        held: &[Held],
        scratch: &mut Scratch,
    ) -> Result<(Turn, Vector, Vec<Turn>), Trouble> {
        let mut q = turned(local, turn);
        let bent: Vec<_> = limbs.iter().map(|limb| self.reach(reaching, limb, &mut q, &root, scratch)).collect();
        if bent.iter().any(|(off, ..)| off.metres > SETTLED) {
            let bent: Vec<f64> = bent.into_iter().flat_map(|(_, theta, _)| theta).collect();
            return self.whole(reaching, limbs, local, (turn, root), held, &bent, scratch);
        }
        bent.into_iter().find_map(|(.., trouble)| trouble).map_or(Ok((turn, root, q)), Err)
    }

    fn whole(
        &self,
        reaching: &Reaching,
        limbs: &[Limb],
        local: &[Turn],
        (turn, root): (Turn, Vector),
        held: &[Held],
        bent: &[f64],
        scratch: &mut Scratch,
    ) -> Result<(Turn, Vector, Vec<Turn>), Trouble> {
        let figure = self.figure;
        let now = turned(local, turn);
        let mut bends: Vec<Bending> = limbs.iter().map(|limb| Bending::of(figure, reaching, limb, &now)).collect();
        let own = |held: &Held| limbs.iter().any(|limb| limb.held.iter().any(|own| own.anchor == held.anchor));
        let free: Vec<Held> = held.iter().copied().filter(|held| !own(held)).collect();
        let mut starts = vec![SPREAD];
        bends.iter().for_each(|bend| starts.push(starts[starts.len() - 1] + bend.many()));
        self.stand(&now, &root, scratch);
        let rests = held.iter().chain(limbs.iter().flat_map(|limb| &limb.held)).any(|held| self.on_its_skin(held));
        if rests {
            self.unbind(scratch);
        }
        let centre = self.free_axis(limbs, &free, scratch);
        let arm = centre.map_or([0.0; 3], |centre| minus(&at_of(&scratch.world[0]), &centre));
        let carrying = |bend: &Bending, held: &Held| {
            let joints = bend.limb.joints.iter();
            bend.starts[joints.take_while(|joint| self.all_below(held.anchor, figure.below(**joint))).count()]
        };
        let carrying = bends.iter().map(|bend| free.iter().map(|held| carrying(bend, held)).collect()).collect();
        let mut x = vec![0.0; SPREAD];
        x.extend_from_slice(bent);
        let turns = Vec::new();
        let mut whole = Whole {
            body: self,
            bends: &mut bends,
            starts,
            free: &free,
            carrying,
            local,
            turn,
            root,
            centre,
            arm,
            scratch,
            rests,
            turns,
        };
        let residual = steps(&mut whole, &mut x, &mut Solver::default());
        let (turn, root, mut q) = whole.posed(&x);
        let mut at = 0;
        for bend in &bends {
            let off = bend.off(&residual[at..at + bend.limb.rows()]);
            if let Some(trouble) = bend.trouble(&off, &reaching.most) {
                return Err(trouble);
            }
            at += bend.limb.rows();
            figure.eased_of(&mut q, |joint| bend.limb.joints.contains(&joint));
        }
        Ok((turn, root, q))
    }

    fn plumb_axis(&self, limbs: &[Limb], held: &[Held], scratch: &mut Scratch) -> Result<[Vector; 2], Trouble> {
        if held.is_empty() {
            return Err(Trouble::Unheld);
        }
        let own = |held: &Held| limbs.iter().any(|limb| limb.held.iter().any(|own| own.anchor == held.anchor));
        let free: Vec<Held> = held.iter().copied().filter(|held| !own(held)).collect();
        let FreeMoves { pivot, moves } = self.free_moves(limbs, &free, scratch);
        let turns: Vec<f64> = (0..3).flat_map(|k| moves.iter().map(move |way| way[k])).collect();
        let mut found = Singular::default();
        found.of(&turns, moves.len());
        match if moves.is_empty() { 0 } else { found.rank(TURNING) } {
            0 => return Err(Trouble::NoTurnFree),
            1 => {}
            _ => return Err(Trouble::MoreThanOneTurnFree),
        }
        let way: Vector = from_fn(|k| found.way(0)[k]);
        let most = (0..3).fold(0, |most, k| if way[k].abs() > way[most].abs() { k } else { most });
        let way = way.map(|x| x * way[most].signum());
        if way[0].hypot(way[2]) < UPRIGHT.to_radians().sin() {
            return Err(Trouble::AboutAnUprightAxis);
        }
        let parts = |of: &[f64; 6]| ([of[0], of[1], of[2]], [of[3], of[4], of[5]]);
        let shares: Vec<f64> = moves.iter().map(|own| dot(&parts(own).0, &way)).collect();
        let square: f64 = shares.iter().map(|share| share * share).sum();
        let turn: [f64; 6] =
            from_fn(|k| moves.iter().zip(&shares).map(|(own, share)| share * own[k]).sum::<f64>() / square);
        let across = |v: &Vector| from_fn(|k| v[k] - dot(v, &way) * way[k]);
        for (own, share) in moves.iter().zip(&shares) {
            let slide: Vector = from_fn(|k| own[k + 3] - share * turn[k + 3]);
            if norm(&across(&slide)) > SLIDING {
                return Err(Trouble::FreeToSlide);
            }
        }
        Ok([plus(&pivot, &cross(&way, &across(&parts(&turn).1))), way])
    }

    pub fn plumb(
        &self,
        q: &[Turn],
        root: &Vector,
        held: &[Held],
        limbs: &[Limb],
        angle: Option<f64>,
        scratch: &mut Scratch,
    ) -> Result<(Vec<Turn>, Vector, f64), Trouble> {
        self.stand(q, root, scratch);
        self.unbind(scratch);
        let [point, way] = self.plumb_axis(limbs, held, scratch)?;
        let angle = angle.unwrap_or_else(|| {
            let across = |v: &Vector| -> Vector { from_fn(|k| v[k] - dot(v, &way) * way[k]) };
            let off = across(&minus(&self.masses.centre(&scratch.world), &point));
            let up = across(&[0.0, 1.0, 0.0]);
            let size = if dot(&off, &up) > 0.0 { norm(&up) } else { -norm(&up) };
            let up = up.map(|x| x / size);
            dot(&way, &cross(&off, &up)).atan2(dot(&off, &up))
        });
        let spin = by(&way, angle);
        let arm = minus(&at_of(&scratch.world[0]), &point);
        Ok((turned(q, spin), plus(root, &minus(&rotated(&rows(spin), &arm), &arm)), angle))
    }

    fn all_below(&self, anchor: usize, below: &[usize]) -> bool {
        let joint = self.anchors.joints[anchor];
        if joint >= 0 {
            return below.binary_search(&(joint as usize)).is_ok();
        }
        let carriers = &self.anchors.carriers[span(&self.anchors.first_carrier, anchor)];
        carriers.iter().all(|joint| below.binary_search(joint).is_ok())
    }
}
