use crate::figure::{Masses, Vector, cross, dot, minus, plus, put, rotated};
use crate::handed::{higher, lower};
use crate::pressed::{Near, Region};
use crate::shapes::{Spot, hull, within};
use crate::surface::Posed;
use std::array::from_fn;
use std::f64::consts::PI;

const FAR: f64 = 100.0;
const LEVELS: usize = 9;
const ALIKE: f64 = 1e-9;
const APART: f64 = 1e-3;
const SMOOTH: usize = 2;
pub const ASKED: usize = 19;
type World = [[f64; 4]; 4];

pub struct Limits {
    pub touch: f64,
    pub stand: f64,
    pub gravity: f64,
    pub frames: f64,
}

pub struct Bar {
    pub at: Vector,
    pub height: f64,
}

pub struct Face {
    pub at: Vector,
    pub way: Spot,
}

#[derive(Default)]
pub struct Places {
    pub points: Vec<Vector>,
    pub bars: Vec<Bar>,
    pub faces: Vec<Face>,
    pub hung: bool,
}

pub struct Moving<'a> {
    pub accel: Vector,
    pub turning: Vector,
    pub points: &'a [Vector],
    pub speeds: &'a [Vector],
    pub shares: &'a [f64],
}

type Off = (f64, Option<Spot>);

fn flat([x, _, z]: &Vector) -> Spot {
    [*x, *z]
}

fn along(a: &Spot, b: &Spot) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn spanned(bars: &[Bar], touch: f64) -> Vec<Spot> {
    let mut out: Vec<Spot> = Vec::new();
    for (n, a) in bars.iter().enumerate() {
        for b in bars[n + 1..].iter().filter(|b| (a.height - b.height).abs() > touch) {
            let way = flat(&minus(&b.at, &a.at));
            let long = way[0].hypot(way[1]);
            if long <= touch {
                return vec![[1.0, 0.0], [0.0, 1.0]];
            }
            let way = way.map(|k| k / long);
            match out.first() {
                None => out.push(way),
                Some(first) if (first[0] * way[1] - first[1] * way[0]).abs() > APART => return vec![*first, way],
                _ => {}
            }
        }
    }
    out
}

fn pushed_by(bars: &[Bar], faces: &[Face], touch: f64) -> Vec<Spot> {
    let mut out: Vec<Spot> = Vec::new();
    for face in faces {
        for bar in bars.iter().filter(|bar| (bar.height - face.at[1]).abs() > touch) {
            let way = if bar.height > face.at[1] { face.way } else { face.way.map(|k| -k) };
            if !out.iter().any(|own| (0..2).all(|k| (own[k] - way[k]).abs() <= ALIKE)) {
                out.push(way);
            }
        }
    }
    out
}

fn everywhere(across: &[Spot], ways: &[Spot]) -> bool {
    let both = across.iter().flat_map(|way| [*way, way.map(|k| -k)]);
    let mut turns: Vec<f64> = both.chain(ways.iter().copied()).map(|way| way[1].atan2(way[0])).collect();
    turns.sort_unstable_by(f64::total_cmp);
    let round = turns.first().map(|first| first + 2.0 * PI);
    let next = turns.iter().copied().skip(1).chain(round);
    turns.len() > 2 && turns.iter().zip(next).all(|(turn, next)| next - turn < PI - ALIKE)
}

enum Base {
    Everywhere,
    Between { normal: Spot, low: f64, high: f64 },
    Corners(Vec<Spot>),
}

impl Base {
    fn of(places: &Places, touch: f64) -> Self {
        let across = spanned(&places.bars, touch);
        let ways = pushed_by(&places.bars, &places.faces, touch);
        if across.len() > 1 || everywhere(&across, &ways) {
            return Self::Everywhere;
        }
        let mut points: Vec<Spot> = places.points.iter().map(flat).collect();
        for way in &ways {
            points.extend(places.points.iter().map(|at| [at[0] + FAR * way[0], at[2] + FAR * way[1]]));
        }
        if let [way] = across[..] {
            let normal = [-way[1], way[0]];
            let off = points.iter().map(|at| along(at, &normal));
            let (low, high) =
                off.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), off| (lower(low, off), higher(high, off)));
            return Self::Between { normal, low, high };
        }
        let mut corners = Vec::new();
        hull(&mut points, &mut corners);
        Self::Corners(corners)
    }

    fn within(&self, p: &Spot) -> Off {
        match self {
            Self::Everywhere => (f64::INFINITY, None),
            Self::Corners(corners) => within(corners, p),
            Self::Between { normal, low, high } => {
                let (at, back) = (along(p, normal), normal.map(|k| -k));
                if high - low < ALIKE {
                    (-(at - low).abs(), Some(if at > *low { *normal } else { back }))
                } else if at - low < high - at {
                    (at - low, Some(back))
                } else {
                    (high - at, Some(*normal))
                }
            }
        }
    }
}

fn better(best: Off, other: Off) -> Off {
    if other.0 > best.0 { other } else { best }
}

fn pushed(centre: &Vector, moving: &Moving, [low, high]: [f64; 2], base: &Base, limits: &Limits) -> Off {
    let Moving { accel, turning, .. } = moving;
    let up = accel[1] + limits.gravity;
    if up <= 0.0 {
        return (f64::NEG_INFINITY, None);
    }
    let levels = if high - low > limits.touch { LEVELS } else { 1 };
    let at = |level: usize| {
        let off = low + (high - low) * level as f64 / (LEVELS - 1) as f64 - centre[1];
        [centre[0] + (off * accel[0] + turning[2]) / up, centre[2] + (off * accel[2] - turning[0]) / up]
    };
    (0..levels).map(|level| base.within(&at(level))).fold((f64::NEG_INFINITY, None), better)
}

fn carried(centre: &Vector, moving: &Moving, low: f64, base: &Base, limits: &Limits) -> Off {
    let (off, way) = base.within(&flat(centre));
    let height = centre[1] - low;
    let Some(way) = way.filter(|_| off.is_finite() && height > 0.0) else { return (off, way) };
    let edge = [centre[0] + off * way[0], low, centre[2] + off * way[1]];
    let axis = [-way[1], 0.0, way[0]];
    let (mut momentum, mut inertia) = (0.0, 0.0);
    for ((at, speed), share) in moving.points.iter().zip(moving.speeds).zip(moving.shares) {
        let from = minus(at, &edge);
        momentum += share * dot(&cross(&from, speed), &axis);
        inertia += share * (dot(&from, &from) - dot(&from, &axis).powi(2));
    }
    if momentum <= 0.0 {
        return (off, Some(way));
    }
    let k = momentum * momentum / (2.0 * inertia * limits.gravity);
    (off + (k * k + 2.0 * height * k).sqrt(), Some(way))
}

pub fn borne(places: &Places, centre: &Vector, moving: Option<&Moving>, limits: &Limits) -> Off {
    let base = Base::of(places, limits.touch);
    let heights = places.points.iter().map(|at| at[1]);
    let ends = heights.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], y| [lower(low, y), higher(high, y)]);
    let mut found = base.within(&flat(centre));
    if let Some(moving) = moving {
        if [moving.accel, moving.turning].as_flattened().iter().any(|k| *k != 0.0) {
            found = better(found, pushed(centre, moving, ends, &base, limits));
        }
        found = better(found, carried(centre, moving, ends[0], &base, limits));
    }
    found
}

struct Asked {
    kind: usize,
    joint: Option<usize>,
    offset: Vector,
    region: Option<usize>,
    rests: bool,
    whole: bool,
    grips: bool,
    height: f64,
    way: Vector,
    middle: Vector,
    half: Vector,
}

impl Asked {
    fn of(numbers: &[f64; ASKED]) -> Self {
        let place = |from: usize| from_fn(|k| numbers[from + k]);
        let index = |at: usize| (numbers[at] >= 0.0).then_some(numbers[at] as usize);
        Self {
            kind: numbers[0] as usize,
            joint: index(1),
            offset: place(2),
            region: index(5),
            rests: numbers[6] != 0.0,
            whole: numbers[7] != 0.0,
            grips: numbers[8] != 0.0,
            height: numbers[9],
            way: place(10),
            middle: place(13),
            half: place(16),
        }
    }

    fn over(&self, at: &Vector) -> bool {
        (0..3).all(|k| self.way[k].abs() >= 0.5 || (at[k] - self.middle[k]).abs() <= self.half[k])
    }

    fn put(&self, frame: &mut Frame, limits: &Limits, places: &mut Places) {
        if self.kind == 0 {
            places.points.push(self.middle);
            places.hung = true;
            return;
        }
        let region = self.region.map(|region| frame.regions[region]);
        let lowest = |frame: &mut Frame| {
            let region = region.expect("what rests has a region");
            let over =
                self.whole.then(|| frame.near.least(frame.posed, region, &self.way, |at| self.over(at))).flatten();
            over.or_else(|| frame.near.least(frame.posed, region, &self.way, |_| true)).expect("a region has points")
        };
        let point = match self.joint {
            Some(joint) if !self.rests => put(&frame.world[joint], &self.offset),
            _ => lowest(frame),
        };
        if self.kind == 1 {
            places.points.push(point);
            places.hung = true;
            if self.grips {
                let height = if self.height.is_nan() { point[1] } else { self.height };
                places.bars.push(Bar { at: point, height });
            }
            return;
        }
        let before = places.points.len();
        match region {
            Some(region) => {
                let limit = dot(&point, &self.way) + limits.touch;
                frame.near.under(frame.posed, Some(region), &self.way, limit, |at| {
                    if self.over(at) {
                        places.points.push(*at);
                    }
                });
            }
            None if self.over(&point) => places.points.push(point),
            None => {}
        }
        if places.points.len() == before {
            places.points.push(point);
        }
        if self.way[1].abs() < ALIKE {
            places.faces.push(Face { at: point, way: flat(&self.way) });
        }
    }
}

pub struct Frame<'a, 'b, 'c> {
    pub posed: &'a mut Posed<'b>,
    pub near: &'a mut Near<'b>,
    pub regions: &'a [&'c Region],
    pub world: &'a [World],
}

impl Frame<'_, '_, '_> {
    pub fn places(&mut self, asked: &[[f64; ASKED]], limits: &Limits) -> Places {
        let mut places = Places::default();
        for numbers in asked {
            Asked::of(numbers).put(self, limits, &mut places);
        }
        let (before, mut least) = (places.points.len(), f64::INFINITY);
        self.near.under(self.posed, None, &[0.0, 1.0, 0.0], limits.touch, |[x, y, z]| {
            least = lower(least, *y);
            places.points.push([*x, 0.0, *z]);
        });
        if least >= limits.stand {
            places.points.truncate(before);
        }
        places
    }
}

pub struct Weighed {
    pub centres: Vec<Vector>,
    pub ends: Vec<Vector>,
    pub shares: Vec<f64>,
}

impl Weighed {
    pub fn of(masses: &Masses, rods: &[Vector], worlds: &[World], joints: usize) -> Self {
        let mut own = Self { centres: Vec::new(), ends: Vec::new(), shares: Vec::new() };
        own.shares = [&masses.shares[..]; 2].concat().iter().map(|share| share / 2.0).collect();
        for world in worlds.chunks_exact(joints) {
            own.centres.push(masses.centre(world));
            for way in [1.0, -1.0] {
                own.ends.extend(masses.joints.iter().zip(masses.offsets.iter()).zip(rods).map(
                    |((joint, offset), rod)| {
                        let turn = from_fn(|r| from_fn(|c| world[*joint][r][c]));
                        plus(&put(&world[*joint], offset), &rotated(&turn, &rod.map(|k| k * way)))
                    },
                ));
            }
        }
        own
    }

    pub fn many(&self) -> usize {
        self.shares.len()
    }
}

pub struct Run {
    pub from: usize,
    pub to: usize,
    pub loops: bool,
}

impl Run {
    fn at(&self, frame: usize, off: isize) -> usize {
        let many = self.to - self.from;
        let at = (frame - self.from) as isize + off;
        let own =
            if self.loops && many > 2 { at.rem_euclid(many as isize - 1) } else { at.clamp(0, many as isize - 1) };
        self.from + own as usize
    }

    fn rate(&self, of: &[Vector], (each, own): (usize, usize), frame: usize, second: bool, frames: f64) -> Vector {
        let wide = SMOOTH as isize + 1;
        let [first, before, after, last] =
            [-wide, 1 - wide, wide - 1, wide].map(|off| &of[self.at(frame, off) * each + own]);
        let many = (2 * SMOOTH + 1) as f64;
        from_fn(|k| match second {
            true => ((last[k] - after[k]) - (before[k] - first[k])) * frames * frames / many,
            false => ((last[k] + after[k]) - (before[k] + first[k])) * frames / 2.0 / many,
        })
    }

    pub fn moving(&self, weighed: &Weighed, frame: usize, frames: f64, speeds: &mut Vec<Vector>) -> [Vector; 2] {
        let (many, centre) = (weighed.many(), &weighed.centres[frame]);
        speeds.clear();
        speeds.extend((0..many).map(|n| self.rate(&weighed.ends, (many, n), frame, false, frames)));
        let turning = (0..many).fold([0.0; 3], |sum, n| {
            let accel = self.rate(&weighed.ends, (many, n), frame, true, frames);
            let turned = cross(&minus(&weighed.ends[frame * many + n], centre), &accel);
            from_fn(|k| weighed.shares[n].mul_add(turned[k], sum[k]))
        });
        [self.rate(&weighed.centres, (1, 0), frame, true, frames), turning]
    }
}
