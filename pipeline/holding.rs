#![allow(dead_code)]

use crate::algebra::{inverse_where_it_holds, symmetric};
use crate::figure::{
    Figure, Masses, Place, Rows, STILL, Turn, Vector, by, cross, dot, minus, multiplied, norm, plus, put, rotated,
    rows, span, transposed,
};
use crate::handed::Given;
use crate::points::{Points, unbound};
use std::array::from_fn;
use std::ops::Range;

const MET: f64 = 1e-6;
const TURNS: usize = 50;
const TURN_CUT: f64 = 1e-3;
const FIX_CUT: f64 = 1e-9;
const SOFT: f64 = 1e-3;
const UNTURNED: f64 = 1e-12;
const LEVEL: f64 = 1.0 - 1e-9;

pub const POINT: usize = 0;
pub const LINE: usize = 1;
pub const PLANE: usize = 2;
pub const PIN: usize = 3;

#[repr(C)]
pub struct Anchors<'a> {
    pub joints: Given<'a, i64>,
    pub offsets: Given<'a, [f64; 3]>,
    pub rests: Given<'a, bool>,
    pub whole: Given<'a, bool>,
    pub first_point: Given<'a, usize>,
    pub points: Given<'a, usize>,
    pub first_carrier: Given<'a, usize>,
    pub carriers: Given<'a, usize>,
}

#[derive(Clone, Copy, PartialEq)]
pub struct Target {
    pub kind: usize,
    pub point: Vector,
    pub direction: Vector,
    pub tilted: bool,
    pub half: Vector,
}

#[derive(Clone, Copy)]
pub struct Held {
    pub anchor: usize,
    pub target: Target,
}

pub fn axis(k: usize) -> Vector {
    from_fn(|i| if i == k { 1.0 } else { 0.0 })
}

impl Target {
    pub fn at(point: Vector) -> Self {
        Self { kind: POINT, point, direction: [0.0; 3], tilted: false, half: [f64::INFINITY; 3] }
    }

    pub fn fixed(&self, v: &Vector) -> Vector {
        let along = dot(v, &self.direction);
        match self.kind {
            PLANE => self.direction.map(|d| d * along),
            LINE => from_fn(|k| v[k] - self.direction[k] * along),
            _ => *v,
        }
    }

    pub fn off(&self, p: &Vector) -> Vector {
        self.fixed(&minus(p, &self.point))
    }

    pub fn over(&self, p: &Vector) -> bool {
        (0..3).all(|k| self.direction[k].abs() >= 0.5 || (p[k] - self.point[k]).abs() <= self.half[k])
    }
}

pub fn weights(held: &[Held], soft: &[bool]) -> Vec<f64> {
    let all = held.iter().all(|held| soft[held.anchor]);
    held.iter().map(|held| if soft[held.anchor] && !all { SOFT } else { 1.0 }).collect()
}

fn fixes(held: &[Held], weights: &[f64]) -> Rows {
    held.iter().zip(weights).fold([[0.0; 3]; 3], |sum, (held, weight)| {
        let fixes: Rows = from_fn(|k| held.target.fixed(&axis(k)));
        from_fn(|i| from_fn(|k| sum[i][k] + weight * weight * fixes[i][k]))
    })
}

pub fn share_that_holds(held: &[Held], soft: &[bool]) -> Rows {
    let fixes = fixes(held, &weights(held, soft));
    let inverse = inverse_where_it_holds(fixes, FIX_CUT);
    from_fn(|i| from_fn(|k| (0..3).fold(0.0, |sum, n| inverse[i][n].mul_add(fixes[n][k], sum))))
}

pub struct Body<'a> {
    pub figure: &'a Figure<'a>,
    pub masses: &'a Masses<'a>,
    pub skin: &'a Points<'a>,
    pub anchors: &'a Anchors<'a>,
    pub floor: &'a [usize],
}

#[derive(Default)]
pub struct Scratch {
    pub world: Vec<Place<3>>,
    pub skin: Vec<Place<3>>,
    clouds: Vec<Vector>,
}

impl Scratch {
    fn stand(&mut self, figure: &Figure, q: &[Turn], root: &Vector) {
        self.world.resize(figure.joints(), [[0.0; 4]; 3]);
        figure.world(q, root, &mut self.world);
    }

    fn unbind(&mut self, figure: &Figure) {
        self.skin.resize(figure.joints(), [[0.0; 4]; 3]);
        unbound(figure, &self.world, &mut self.skin);
    }
}

pub fn above_the_floor(
    figure: &Figure,
    skin: &Points,
    floor: &[usize],
    q: &[Turn],
    lift: f64,
    scratch: &mut Scratch,
) -> Vector {
    scratch.stand(figure, q, &[0.0; 3]);
    scratch.unbind(figure);
    let low = floor.iter().map(|n| skin.height(*n, &scratch.skin)).fold(f64::INFINITY, f64::min);
    [0.0, lift - low, 0.0]
}

pub fn turned(q: &[Turn], turn: Turn) -> Vec<Turn> {
    let mut out = q.to_vec();
    if turn != STILL {
        out[0] = multiplied(turn, q[0]);
    }
    out
}

pub fn lowest(points: impl Iterator<Item = Vector>, direction: &Vector) -> Vector {
    points
        .fold((f64::INFINITY, [0.0; 3]), |best, p| {
            let height = dot(&p, direction);
            if height < best.0 { (height, p) } else { best }
        })
        .1
}

struct Seen {
    at: Vector,
    cloud: Range<usize>,
}

struct Look {
    moved: [Vector; 3],
    off: Vector,
}

impl Body<'_> {
    pub fn points_of(&self, anchor: usize) -> &[usize] {
        &self.anchors.points[span(&self.anchors.first_point, anchor)]
    }

    pub fn on_its_skin(&self, held: &Held) -> bool {
        held.target.kind == PLANE && self.anchors.rests[held.anchor]
    }

    pub fn stand(&self, q: &[Turn], root: &Vector, scratch: &mut Scratch) {
        scratch.stand(self.figure, q, root);
    }

    pub fn unbind(&self, scratch: &mut Scratch) {
        scratch.unbind(self.figure);
    }

    pub fn centre(&self, q: &[Turn], root: &Vector, scratch: &mut Scratch) -> Vector {
        self.stand(q, root, scratch);
        self.masses.centre(&scratch.world)
    }

    pub fn point(&self, anchor: usize, world: &[Place<3>]) -> Vector {
        put(&world[self.anchors.joints[anchor] as usize], &self.anchors.offsets[anchor])
    }

    pub fn at(&self, held: &Held, scratch: &Scratch) -> Vector {
        if !self.on_its_skin(held) {
            return self.point(held.anchor, &scratch.world);
        }
        let points = self.points_of(held.anchor).iter().map(|n| self.skin.posed(*n, &scratch.skin));
        lowest(points, &held.target.direction)
    }

    pub fn lying(&self, held: &[Held]) -> bool {
        let [Held { anchor, target }] = held else { return false };
        self.anchors.whole[*anchor] && target.kind == PLANE && target.direction[1] > LEVEL
    }

    pub fn above_the_floor(&self, q: &[Turn], lift: f64, scratch: &mut Scratch) -> Vector {
        above_the_floor(self.figure, self.skin, self.floor, q, lift, scratch)
    }

    fn see(&self, q: &[Turn], held: &[Held], pivot: &Vector, scratch: &mut Scratch) -> Vec<Seen> {
        self.stand(q, &[0.0; 3], scratch);
        if held.iter().any(|held| self.on_its_skin(held)) {
            self.unbind(scratch);
        }
        let Scratch { world, skin, clouds } = scratch;
        clouds.clear();
        let seen = held.iter().map(|held| {
            let from = clouds.len();
            if !self.on_its_skin(held) {
                return Seen { at: minus(&self.point(held.anchor, world), pivot), cloud: from..from };
            }
            clouds.extend(self.points_of(held.anchor).iter().map(|n| minus(&self.skin.posed(*n, skin), pivot)));
            Seen { at: [0.0; 3], cloud: from..clouds.len() }
        });
        seen.collect()
    }

    pub fn placement(
        &self,
        q: &[Turn],
        held: &[Held],
        near: &Vector,
        turn: Turn,
        soft: &[bool],
        scratch: &mut Scratch,
    ) -> (Turn, Vector) {
        if held.is_empty() {
            return (STILL, self.above_the_floor(q, 0.0, scratch));
        }
        if self.lying(held) {
            return self.rest(q, &held[0], near, scratch);
        }
        let pivot = self.figure.offsets[0];
        let (seen, weights) = (self.see(q, held, &pivot, scratch), weights(held, soft));
        let fixes = fixes(held, &weights);
        let (inverse, held_near) = (inverse_where_it_holds(fixes, FIX_CUT), rotated(&fixes, near));
        let squares: Vec<f64> = weights.iter().map(|weight| weight * weight).collect();
        let turn_points = |turn: Turn, points: &mut Vec<Vector>| {
            let (rows, mut pull) = (rows(turn), held_near.map(|x| -x));
            points.clear();
            for ((held, square), seen) in held.iter().zip(&squares).zip(&seen) {
                let direction = rotated(&transposed(&rows), &held.target.direction);
                let cloud = &scratch.clouds[seen.cloud.clone()];
                let at = if cloud.is_empty() { seen.at } else { lowest(cloud.iter().copied(), &direction) };
                let p = rotated(&rows, &at);
                let off = held.target.off(&plus(&p, &pivot));
                pull = from_fn(|k| pull[k] - square * off[k]);
                points.push(p);
            }
            plus(near, &rotated(&inverse, &pull))
        };
        let least = squares.iter().fold(1.0, |a: f64, b| a.min(*b));
        let alike = squares.iter().all(|square| *square == squares[0]);
        let mut points = Vec::with_capacity(held.len());
        let mut now = (turn, turn_points(turn, &mut points));
        let mut last = (f64::INFINITY, now);
        for _ in 0..TURNS {
            let (mut worst, mut all, mut follow) = (0.0_f64, 0.0, [[0.0; 3]; 3]);
            let mut looks = Vec::with_capacity(held.len());
            for ((held, square), p) in held.iter().zip(&squares).zip(&points) {
                let off = held.target.off(&plus(&plus(p, &pivot), &now.1));
                (worst, all) = (worst.max(square * dot(&off, &off)), all + square * dot(&off, &off));
                let moved: [Vector; 3] = from_fn(|k| cross(&axis(k), p));
                for (follow, moved) in follow.iter_mut().zip(&moved) {
                    let fixed = held.target.fixed(moved);
                    *follow = from_fn(|k| follow[k] + square * fixed[k]);
                }
                looks.push(Look { moved, off });
            }
            if worst < MET * MET * least {
                break;
            }
            let off = if alike { worst } else { all }.sqrt();
            if off >= last.0 {
                now = last.1;
                break;
            }
            last = (off, now);
            let follow = follow.map(|follow| rotated(&inverse, &follow));
            let (mut grip, mut pull) = ([[0.0; 3]; 3], [0.0; 3]);
            for ((held, square), look) in held.iter().zip(&squares).zip(&looks) {
                let ways: [Vector; 3] = from_fn(|k| held.target.fixed(&minus(&look.moved[k], &follow[k])));
                for i in 0..3 {
                    pull[i] += square * dot(&ways[i], &look.off);
                    (0..3).for_each(|k| grip[i][k] += square * dot(&ways[i], &ways[k]));
                }
            }
            let found = symmetric(grip);
            let turning = (0..3).filter(|k| found.values[*k] > TURN_CUT * TURN_CUT * found.values[2]);
            let step = turning.fold([0.0; 3], |step: Vector, k| {
                let much = dot(&found.ways[k], &pull) / found.values[k];
                from_fn(|i| step[i] - much * found.ways[k][i])
            });
            let angle = norm(&step);
            if angle < UNTURNED {
                break;
            }
            let more = multiplied(by(&step.map(|x| x / angle), angle), now.0);
            let size = more.iter().fold(0.0, |sum, x| sum + x * x).sqrt();
            let more = more.map(|x| x / size);
            now = (more, turn_points(more, &mut points));
        }
        now
    }
}
