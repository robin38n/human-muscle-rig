#![allow(dead_code)]

use crate::algebra::{inverse_where_it_holds, symmetric};
use crate::figure::{
    Figure, Masses, Place, Rows, STILL, Turn, Vector, by, cross, dot, minus, multiplied, norm, plus, put, rotated,
    rows, transposed,
};
use crate::handed::Given;
use crate::points::unbound;
use crate::regions::{Lowest, Regions};
use crate::tiles::Skin;
use std::array::from_fn;

const TURNS: usize = 50;
const TURN_CUT: f64 = 1e-3;
const FIX_CUT: f64 = 1e-9;
const SOFT: f64 = 1e-3;
const UNTURNED: f64 = 1e-7;
const MET: f64 = 1e-6;
const CLOSER: f64 = 1.0 - 1e-9;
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
    pub skin: &'a Skin<'a>,
    pub anchors: &'a Anchors<'a>,
    pub regions: &'a Regions<'a>,
}

#[derive(Default)]
pub struct Scratch {
    pub changes: crate::tiles::Changes,
    pub world: Vec<Place<3>>,
    pub bones: Vec<Place<3>>,
    pub lowest: Lowest,
}

impl Scratch {
    fn stand(&mut self, figure: &Figure, q: &[Turn], root: &Vector) {
        self.world.resize(figure.joints(), [[0.0; 4]; 3]);
        figure.world(q, root, &mut self.world);
    }

    fn unbind(&mut self, figure: &Figure) {
        self.bones.resize(figure.joints(), [[0.0; 4]; 3]);
        unbound(figure, &self.world, &mut self.bones);
    }
}

pub fn above_the_floor(
    figure: &Figure,
    skin: &Skin,
    (regions, region): (&Regions, usize),
    q: &[Turn],
    lift: f64,
    scratch: &mut Scratch,
) -> Vector {
    scratch.stand(figure, q, &[0.0; 3]);
    scratch.unbind(figure);
    skin.shape(&scratch.bones, &mut scratch.changes);
    let skin = &skin.changed(&scratch.changes);
    let up = (&[0.0, 1.0, 0.0], &scratch.bones[..]);
    let low = regions.lowest(skin, region, up, 0.0, |_| true, &mut scratch.lowest);
    [0.0, lift - low.high, 0.0]
}

pub fn turned(q: &[Turn], turn: Turn) -> Vec<Turn> {
    let mut out = q.to_vec();
    if turn != STILL {
        out[0] = multiplied(turn, q[0]);
    }
    out
}

enum Spot {
    At(Vector),
    Lowest(usize),
}

struct Seen<'a> {
    held: &'a [Held],
    squares: Vec<f64>,
    spots: Vec<Spot>,
    facing: Turn,
    pivot: Vector,
    near: Vector,
    fixes: Rows,
    inverse: Rows,
}

struct Met {
    turn: Turn,
    root: Vector,
    points: Vec<Vector>,
    off: f64,
    met: bool,
}

pub fn felt(facing: Turn, turn: &Vector, least: f64) -> Vector {
    let own = rows(facing);
    rotated(&own, &rotated(&transposed(&own), turn).map(|x| if x.abs() < least { 0.0 } else { x }))
}

fn turned_by(way: &Vector, angle: f64, turn: Turn) -> Turn {
    let turn = multiplied(by(way, angle), turn);
    let size = turn.iter().fold(0.0, |sum, x| sum + x * x).sqrt();
    turn.map(|x| x / size)
}

impl Seen<'_> {
    fn off(&self, k: usize, p: &Vector, root: &Vector) -> Vector {
        self.held[k].target.off(&plus(&plus(p, &self.pivot), root))
    }

    fn turn_that_meets(&self, met: &Met) -> Vector {
        let moved = |p: &Vector| -> [Vector; 3] { from_fn(|k| cross(&axis(k), p)) };
        let mut follow = [[0.0; 3]; 3];
        for ((held, square), p) in self.held.iter().zip(&self.squares).zip(&met.points) {
            for (follow, moved) in follow.iter_mut().zip(moved(p)) {
                let fixed = held.target.fixed(&moved);
                *follow = from_fn(|k| follow[k] + square * fixed[k]);
            }
        }
        let follow = follow.map(|follow| rotated(&self.inverse, &follow));
        let (mut grip, mut pull) = ([[0.0; 3]; 3], [0.0; 3]);
        for (k, p) in met.points.iter().enumerate() {
            let (square, off, moved) = (self.squares[k], self.off(k, p, &met.root), moved(p));
            let ways: [Vector; 3] = from_fn(|i| self.held[k].target.fixed(&minus(&moved[i], &follow[i])));
            for i in 0..3 {
                pull[i] += square * dot(&ways[i], &off);
                (0..3).for_each(|j| grip[i][j] += square * dot(&ways[i], &ways[j]));
            }
        }
        let found = symmetric(grip);
        let turning = (0..3).filter(|k| found.values[*k] > TURN_CUT * TURN_CUT * found.values[2]);
        let step = turning.fold([0.0; 3], |step, k| {
            let much = dot(&found.ways[k], &pull) / found.values[k];
            from_fn(|i| step[i] - much * found.ways[k][i])
        });
        felt(multiplied(met.turn, self.facing), &step, UNTURNED)
    }
}

impl Body<'_> {
    pub fn on_its_skin(&self, held: &Held) -> bool {
        held.target.kind == PLANE && self.anchors.rests[held.anchor]
    }

    pub fn stand(&self, q: &[Turn], root: &Vector, scratch: &mut Scratch) {
        scratch.stand(self.figure, q, root);
    }

    pub fn unbind(&self, scratch: &mut Scratch) {
        scratch.unbind(self.figure);
        self.skin.shape(&scratch.bones, &mut scratch.changes);
    }

    pub fn centre(&self, q: &[Turn], root: &Vector, scratch: &mut Scratch) -> Vector {
        self.stand(q, root, scratch);
        self.masses.centre(&scratch.world)
    }

    pub fn point(&self, anchor: usize, world: &[Place<3>]) -> Vector {
        put(&world[self.anchors.joints[anchor] as usize], &self.anchors.offsets[anchor])
    }

    pub fn at(&self, held: &Held, scratch: &mut Scratch) -> Vector {
        if !self.on_its_skin(held) {
            return self.point(held.anchor, &scratch.world);
        }
        self.touching(held.anchor, &held.target.direction, scratch)
    }

    fn touching(&self, anchor: usize, way: &Vector, scratch: &mut Scratch) -> Vector {
        let skin = self.skin.changed(&scratch.changes);
        self.regions.touching(&skin, anchor, (way, &scratch.bones), &mut scratch.lowest)
    }

    pub fn lying(&self, held: &[Held]) -> bool {
        let [Held { anchor, target }] = held else { return false };
        self.anchors.whole[*anchor] && target.kind == PLANE && target.direction[1] > LEVEL
    }

    pub fn above_the_floor(&self, q: &[Turn], lift: f64, scratch: &mut Scratch) -> Vector {
        let floor = (self.regions, self.anchors.joints.len());
        above_the_floor(self.figure, self.skin, floor, q, lift, scratch)
    }

    fn see<'a>(
        &self,
        q: &[Turn],
        (held, soft): (&'a [Held], &[bool]),
        near: &Vector,
        scratch: &mut Scratch,
    ) -> Seen<'a> {
        let pivot = self.figure.offsets[0];
        self.stand(q, &[0.0; 3], scratch);
        if held.iter().any(|held| self.on_its_skin(held)) {
            self.unbind(scratch);
        }
        let spots = held.iter().map(|held| match self.on_its_skin(held) {
            true => Spot::Lowest(held.anchor),
            false => Spot::At(minus(&self.point(held.anchor, &scratch.world), &pivot)),
        });
        let (spots, weights) = (spots.collect(), weights(held, soft));
        let fixes = fixes(held, &weights);
        let inverse = inverse_where_it_holds(fixes, FIX_CUT);
        let squares = weights.iter().map(|weight| weight * weight).collect();
        Seen { held, squares, spots, facing: q[0], pivot, near: *near, fixes, inverse }
    }

    fn met(&self, seen: &Seen, turn: Turn, scratch: &mut Scratch) -> Met {
        let (rows, mut points) = (rows(turn), Vec::with_capacity(seen.held.len()));
        for (held, spot) in seen.held.iter().zip(&seen.spots) {
            let at = match spot {
                Spot::At(at) => *at,
                Spot::Lowest(anchor) => {
                    let way = rotated(&transposed(&rows), &held.target.direction);
                    minus(&self.touching(*anchor, &way, scratch), &seen.pivot)
                }
            };
            points.push(rotated(&rows, &at));
        }
        let weighed = |root: &Vector| {
            let offs = points.iter().enumerate().map(|(k, p)| (seen.squares[k], seen.off(k, p, root)));
            offs.collect::<Vec<_>>()
        };
        let pull = weighed(&[0.0; 3])
            .iter()
            .fold(rotated(&seen.fixes, &seen.near), |pull, (square, off)| from_fn(|k| pull[k] + square * off[k]));
        let root = minus(&seen.near, &rotated(&seen.inverse, &pull));
        let off = weighed(&root).into_iter().map(|(square, off)| square * dot(&off, &off));
        let (all, worst) = off.fold((0.0, 0.0_f64), |(all, worst), off| (all + off, worst.max(off)));
        let least = seen.squares.iter().fold(1.0, |least: f64, square| least.min(*square));
        let alike = seen.squares.iter().all(|square| *square == least);
        Met { turn, root, points, off: if alike { worst } else { all }, met: worst < MET * MET * least }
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
        let seen = self.see(q, (held, soft), near, scratch);
        let mut now = self.met(&seen, turn, scratch);
        for _ in 0..TURNS {
            let step = seen.turn_that_meets(&now);
            let angle = norm(&step);
            if now.met || angle < UNTURNED / 2.0 {
                break;
            }
            let next = self.met(&seen, turned_by(&step.map(|x| x / angle), angle, now.turn), scratch);
            if !next.met && next.off >= CLOSER * now.off {
                break;
            }
            now = next;
        }
        (now.turn, now.root)
    }
}
