#![allow(dead_code)]

use crate::handed::{higher, lower};
use std::array::from_fn;

pub const NUMBERS: usize = 30;
const ALIKE: f64 = 1e-9;
const FIRST_OF_ALIKE: Spot = [0.8, 0.6];

pub type Place = [f64; 3];
pub type Spot = [f64; 2];
type Turn = [Place; 3];

pub enum Shape {
    Floor,
    Box { middle: Place, half: Place },
    Cylinder { middle: Place, axis: usize, half: f64, radius: f64 },
    Bent { middle: Place, axis: usize, half: f64, radius: f64, at: Place, bend: f64 },
    Ring { centre: Place, turn: Turn, radius: f64, tube: f64, top: Place, strap: Turn, half: Place },
}

#[inline(always)]
fn apart(a: &Place, b: &Place) -> Place {
    from_fn(|k| a[k] - b[k])
}

#[inline(always)]
fn seen_from(turn: &Turn, way: &Place) -> Place {
    from_fn(|c| turn[2][c].mul_add(way[2], turn[1][c].mul_add(way[1], turn[0][c] * way[0])))
}

#[inline(always)]
fn long(a: f64, b: f64) -> f64 {
    a.mul_add(a, b * b).sqrt()
}

#[inline(always)]
fn past<const SIDES: usize>(sides: [f64; SIDES]) -> f64 {
    let (mut most, mut sum) = (f64::NEG_INFINITY, 0.0);
    for side in sides {
        let out = higher(side, 0.0);
        (most, sum) = (higher(most, side), out.mul_add(out, sum));
    }
    sum.sqrt() + lower(most, 0.0)
}

#[inline(always)]
fn past_a_box(off: &Place, half: &Place) -> f64 {
    past(from_fn::<_, 3, _>(|k| off[k].abs() - half[k]))
}

#[inline(always)]
fn past_a_cylinder<const AXIS: usize>(off: &Place, half: f64, radius: f64) -> f64 {
    past([long(off[(AXIS + 1) % 3], off[(AXIS + 2) % 3]) - radius, off[AXIS].abs() - half])
}

#[inline(always)]
fn past_its_bends<const AXIS: usize>(off: &Place, half: f64, radius: f64, bend: f64) -> f64 {
    let (u, v) = (off[AXIS].abs() - half, off[1] + bend);
    let ends = lower(long(u, v - bend), long(u - bend, v));
    let flat = if (u >= 0.0) & (v >= 0.0) { (long(u, v) - bend).abs() } else { ends };
    long(flat, off[2 - AXIS]) - radius
}

impl Shape {
    pub fn of(numbers: &[f64; NUMBERS]) -> Self {
        let place = |from: usize| from_fn(|k| numbers[from + k]);
        let turn = |from: usize| from_fn(|r| place(from + 3 * r));
        let (middle, axis, half, radius) = (place(1), numbers[4] as usize, numbers[5], numbers[6]);
        match numbers[0] as usize {
            0 => Self::Floor,
            1 => Self::Box { middle, half: place(4) },
            2 => Self::Cylinder { middle, axis, half, radius },
            3 => Self::Bent { middle, axis, half, radius, at: place(7), bend: numbers[10] },
            _ => Self::Ring {
                centre: middle,
                turn: turn(4),
                radius: numbers[13],
                tube: numbers[14],
                top: place(15),
                strap: turn(18),
                half: place(27),
            },
        }
    }

    pub fn distances(&self, points: &[Place], out: &mut [f64]) {
        match *self {
            Self::Floor => each(points, out, |p| p[1]),
            Self::Box { middle, half } => each(points, out, |p| past_a_box(&apart(p, &middle), &half)),
            Self::Cylinder { axis: 0, .. } => self.past_along::<0>(points, out),
            Self::Cylinder { axis: 1, .. } => self.past_along::<1>(points, out),
            Self::Cylinder { .. } => self.past_along::<2>(points, out),
            Self::Bent { axis: 0, .. } => self.past_bent_along::<0>(points, out),
            Self::Bent { .. } => self.past_bent_along::<2>(points, out),
            Self::Ring { centre, turn, radius, tube, top, strap, half } => each(points, out, |p| {
                let [off, up, front] = seen_from(&turn, &apart(p, &centre));
                let [wide, hung, deep] = seen_from(&strap, &apart(p, &top));
                lower(long(long(up, front) - radius, off) - tube, past_a_box(&[wide, hung + half[1], deep], &half))
            }),
        }
    }

    fn past_along<const AXIS: usize>(&self, points: &[Place], out: &mut [f64]) {
        let &Self::Cylinder { middle, half, radius, .. } = self else { return };
        each(points, out, |p| past_a_cylinder::<AXIS>(&apart(p, &middle), half, radius));
    }

    fn past_bent_along<const AXIS: usize>(&self, points: &[Place], out: &mut [f64]) {
        let &Self::Bent { middle, half, radius, at, bend, .. } = self else { return };
        each(points, out, |p| {
            let straight = past_a_cylinder::<AXIS>(&apart(p, &middle), half, radius);
            lower(straight, past_its_bends::<AXIS>(&apart(p, &at), half, radius, bend))
        });
    }

    pub fn away(&self, p: &Place) -> Place {
        match *self {
            Self::Floor => [0.0, 1.0, 0.0],
            Self::Box { middle, half } => {
                let off = apart(p, &middle);
                let share = share_of::<3>(from_fn(|k| off[k].abs() - half[k]));
                from_fn(|k| share[k].copysign(off[k]))
            }
            Self::Cylinder { middle, axis, half, radius } => {
                away_from_a_cylinder(&apart(p, &middle), axis, half, radius)
            }
            Self::Bent { middle, axis, half, radius, at, bend } => {
                let straight = away_from_a_cylinder(&apart(p, &middle), axis, half, radius);
                let bends = away_from_its_bends(&apart(p, &at), axis, half, bend);
                let off = Self::Cylinder { middle, axis, half, radius }.distance(p);
                if off <= self.distance(p) { straight } else { bends }
            }
            Self::Ring { centre, turn, radius, top, strap, half, .. } => {
                let [off, up, front] = seen_from(&turn, &apart(p, &centre));
                let [wide, hung, deep] = seen_from(&strap, &apart(p, &top));
                let hung = [wide, hung + half[1], deep];
                if past_a_box(&hung, &half) <= self.distance(p) {
                    let share = share_of::<3>(from_fn(|k| hung[k].abs() - half[k]));
                    let way: Place = from_fn(|k| share[k].copysign(hung[k]));
                    return from_fn(|r| (0..3).fold(0.0, |sum, c| sum + strap[r][c] * way[c]));
                }
                let around = parts_of(up, front);
                let [out, aside] = parts_of(long(up, front) - radius, off);
                let way = [aside, out * around[0], out * around[1]];
                from_fn(|r| (0..3).fold(0.0, |sum, c| sum + turn[r][c] * way[c]))
            }
        }
    }

    pub fn distance(&self, p: &Place) -> f64 {
        let mut out = [0.0];
        self.distances(&[*p], &mut out);
        out[0]
    }
}

fn share_of<const SIDES: usize>(sides: [f64; SIDES]) -> [f64; SIDES] {
    let out = sides.map(|side| higher(side, 0.0));
    let far = out.iter().fold(0.0, |sum, out| sum + out * out).sqrt();
    if far > 0.0 {
        return out.map(|out| out / far);
    }
    let most = (0..SIDES).fold(0, |most, k| if sides[k] > sides[most] { k } else { most });
    from_fn(|k| if k == most { 1.0 } else { 0.0 })
}

fn parts_of(a: f64, b: f64) -> [f64; 2] {
    let far = long(a, b);
    if far > 0.0 { [a / far, b / far] } else { [0.0; 2] }
}

fn away_from_a_cylinder(off: &Place, axis: usize, half: f64, radius: f64) -> Place {
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let [out, on] = share_of([long(off[u], off[v]) - radius, off[axis].abs() - half]);
    let [a, b] = parts_of(off[u], off[v]);
    let mut way = [0.0; 3];
    (way[u], way[v], way[axis]) = (out * a, out * b, on.copysign(off[axis]));
    way
}

fn away_from_its_bends(off: &Place, axis: usize, half: f64, bend: f64) -> Place {
    let (u, v) = (off[axis].abs() - half, off[1] + bend);
    let (down, up) = ([u, v - bend], [u - bend, v]);
    let nearer = if long(down[0], down[1]) < long(up[0], up[1]) { down } else { up };
    let curved = u >= 0.0 && v >= 0.0;
    let (flat, [a, b]) = if curved {
        let beyond = long(u, v) - bend;
        (beyond.abs(), parts_of(u, v).map(|part| part * 1.0_f64.copysign(beyond)))
    } else {
        (long(nearer[0], nearer[1]), parts_of(nearer[0], nearer[1]))
    };
    let [on, aside] = parts_of(flat, off[2 - axis]);
    let mut way = [0.0; 3];
    (way[axis], way[1], way[2 - axis]) = (on * a * 1.0_f64.copysign(off[axis]), on * b, aside);
    way
}

#[inline(always)]
fn each(points: &[Place], out: &mut [f64], distance: impl Fn(&Place) -> f64) {
    for (out, p) in out.iter_mut().zip(points) {
        *out = distance(p);
    }
}

fn dot(a: &Spot, b: &Spot) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn left_of(a: &Spot, b: &Spot, p: &Spot) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

pub fn hull(points: &mut [Spot], corners: &mut Vec<Spot>) {
    points.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    corners.clear();
    let mut chain = |points: &mut dyn Iterator<Item = &Spot>| {
        let first = corners.len();
        for p in points {
            while corners.len() >= first + 2
                && left_of(&corners[corners.len() - 2], &corners[corners.len() - 1], p) <= 0.0
            {
                corners.pop();
            }
            if corners.len() == first || corners[corners.len() - 1] != *p {
                corners.push(*p);
            }
        }
        if corners.len() > first + 1 || first > 0 {
            corners.pop();
        }
    };
    chain(&mut points.iter());
    chain(&mut points.iter().rev());
}

pub fn within(corners: &[Spot], p: &Spot) -> (f64, Option<Spot>) {
    if corners.is_empty() {
        return (f64::NEG_INFINITY, None);
    }
    let edges = || corners.iter().zip(corners.iter().cycle().skip(1));
    if corners.len() > 2 {
        let inside = |(a, b): (&Spot, &Spot)| {
            let size = long(b[0] - a[0], b[1] - a[1]);
            (left_of(a, b, p) / size, [(b[1] - a[1]) / size, (a[0] - b[0]) / size])
        };
        let nearest = edges().map(inside).fold(f64::INFINITY, |nearest, (off, _)| lower(nearest, off));
        if nearest >= 0.0 {
            let alike = edges().map(inside).filter(|(off, _)| *off <= nearest + ALIKE).map(|(_, out)| out);
            return (nearest, alike.max_by(|a, b| dot(a, &FIRST_OF_ALIKE).total_cmp(&dot(b, &FIRST_OF_ALIKE))));
        }
    }
    let mut nearest = (f64::INFINITY, [0.0; 2]);
    for (a, b) in edges() {
        let way = [b[0] - a[0], b[1] - a[1]];
        let share = dot(&[p[0] - a[0], p[1] - a[1]], &way) / higher(dot(&way, &way), 1e-18);
        let share = share.clamp(0.0, 1.0);
        let off = [p[0] - (a[0] + share * way[0]), p[1] - (a[1] + share * way[1])];
        let far = long(off[0], off[1]);
        if far < nearest.0 {
            nearest = (far, off);
        }
    }
    let (far, off) = nearest;
    (-far, (far > 0.0).then(|| off.map(|off| off / far)))
}
