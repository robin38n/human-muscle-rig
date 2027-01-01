#![allow(dead_code)]

use crate::handed::Given;
use std::array::from_fn;
use std::ops::Range;

pub type Vector = [f64; 3];
pub type Turn = [f64; 4];
pub type Rows = [[f64; 3]; 3];
pub type Place<const ROWS: usize> = [[f64; 4]; ROWS];

pub const STILL: Turn = [0.0, 0.0, 0.0, 1.0];
pub const EASY: usize = 0;
pub const LIMIT: usize = 1;
const NONE: usize = usize::MAX;
const PARALLEL: f64 = 1e-12;
const UPRIGHT: f64 = 1e-6;
const LEVEL: f64 = 1e-12;
const SWEPT: f64 = 5.0;

pub fn dot(a: &Vector, b: &Vector) -> f64 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}

pub fn cross(a: &Vector, b: &Vector) -> Vector {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn norm(v: &Vector) -> f64 {
    dot(v, v).sqrt()
}

pub fn unit(v: &Vector) -> Vector {
    let length = norm(v);
    v.map(|x| x / length)
}

pub fn minus(a: &Vector, b: &Vector) -> Vector {
    from_fn(|k| a[k] - b[k])
}

pub fn plus(a: &Vector, b: &Vector) -> Vector {
    from_fn(|k| a[k] + b[k])
}

#[inline(always)]
pub fn multiplied([ax, ay, az, aw]: Turn, [bx, by, bz, bw]: Turn) -> Turn {
    [
        az.mul_add(-by, ay.mul_add(bz, ax.mul_add(bw, aw * bx))),
        az.mul_add(bx, ay.mul_add(bw, ax.mul_add(-bz, aw * by))),
        az.mul_add(bw, ay.mul_add(-bx, ax.mul_add(by, aw * bz))),
        az.mul_add(-bz, ay.mul_add(-by, ax.mul_add(-bx, aw * bw))),
    ]
}

pub fn back([x, y, z, w]: Turn) -> Turn {
    [-x, -y, -z, w]
}

pub fn by([x, y, z]: &Vector, radians: f64) -> Turn {
    let (sin, cos) = (radians / 2.0).sin_cos();
    [x * sin, y * sin, z * sin, cos]
}

pub fn about(axis: &Vector, degrees: f64) -> Turn {
    by(axis, degrees.to_radians())
}

#[inline(always)]
pub fn rows([x, y, z, w]: Turn) -> Rows {
    let [x2, y2, z2] = [x + x, y + y, z + z];
    let (xx, yy, zz) = (x * x2, y * y2, z * z2);
    let (xy, xz, yz) = (x * y2, x * z2, y * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    [[1.0 - (yy + zz), xy - wz, xz + wy], [xy + wz, 1.0 - (xx + zz), yz - wx], [xz - wy, yz + wx, 1.0 - (xx + yy)]]
}

pub fn transposed(rows: &Rows) -> Rows {
    from_fn(|i| from_fn(|k| rows[k][i]))
}

pub fn times(a: &Rows, b: &Rows) -> Rows {
    from_fn(|i| from_fn(|k| (0..3).fold(0.0, |sum, n| a[i][n].mul_add(b[n][k], sum))))
}

pub fn rotated(rows: &Rows, v: &Vector) -> Vector {
    from_fn(|k| dot(&rows[k], v))
}

pub fn from_to(a: &Vector, b: &Vector) -> Turn {
    let (a, b) = (unit(a), unit(b));
    let both = norm(&plus(&a, &b));
    if both > PARALLEL {
        let [x, y, z] = cross(&a, &b).map(|x| x / both);
        return [x, y, z, both / 2.0];
    }
    let least = (0..3).fold(0, |least, k| if a[k].abs() < a[least].abs() { k } else { least });
    let [x, y, z] = unit(&cross(&a, &from_fn(|k| f64::from(u8::from(k == least)))));
    [x, y, z, 0.0]
}

pub fn shared([x, y, z, w]: Turn, shares: &[f64], mut give: impl FnMut(usize, Turn)) {
    let [x, y, z, w] = if w < 0.0 { [-x, -y, -z, -w] } else { [x, y, z, w] };
    let length = norm(&[x, y, z]);
    let half = length.atan2(w);
    for (n, share) in shares.iter().enumerate() {
        let (sin, cos) = (share * half).sin_cos();
        let by = if length > 0.0 { sin / length } else { *share };
        give(n, [x * by, y * by, z * by, cos]);
    }
}

pub fn between(from: Turn, to: Turn, share: f64) -> Turn {
    let alike = (0..4).fold(0.0, |sum, k| sum + from[k] * to[k]);
    on_the_way(from, if alike < -LEVEL { to.map(|x| -x) } else { to }, share)
}

pub fn on_the_way(from: Turn, to: Turn, share: f64) -> Turn {
    let [apart, along]: [Turn; 2] = [from_fn(|k| from[k] - to[k]), from_fn(|k| from[k] + to[k])];
    let [apart, along] = [apart, along].map(|v| v.iter().fold(0.0, |sum, x| sum + x * x).sqrt());
    if apart == 0.0 {
        return from;
    }
    let whole = 2.0 * apart.atan2(along);
    let (left, right) = (((1.0 - share) * whole).sin(), (share * whole).sin());
    let out: Turn = from_fn(|k| left * from[k] + right * to[k]);
    let size = out.iter().fold(0.0, |sum, x| sum + x * x).sqrt();
    out.map(|x| x / size)
}

pub fn wrapped(degrees: f64) -> f64 {
    (degrees + 180.0).rem_euclid(360.0) - 180.0
}

#[inline(always)]
pub fn under<const ROWS: usize>(above: &Place<ROWS>, turn: Turn, offset: &Vector) -> Place<ROWS> {
    let own = rows(turn);
    let own: Place<3> = from_fn(|k| [own[k][0], own[k][1], own[k][2], offset[k]]);
    from_fn(|row| {
        if row == 3 {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let [x, y, z, at] = above[row];
        let [right, up, front, to]: [f64; 4] = from_fn(|k| z.mul_add(own[2][k], y.mul_add(own[1][k], x * own[0][k])));
        [right, up, front, to + at]
    })
}

pub fn put<const ROWS: usize>(place: &Place<ROWS>, v: &Vector) -> Vector {
    from_fn(|k| {
        let [x, y, z, at] = place[k];
        z.mul_add(v[2], y.mul_add(v[1], x.mul_add(v[0], at)))
    })
}

#[repr(C)]
pub struct Figure<'a> {
    pub parents: Given<'a, i64>,
    pub offsets: Given<'a, [f64; 3]>,
    pub positions: Given<'a, [f64; 3]>,
    pub first_axis: Given<'a, usize>,
    pub axes: Given<'a, [f64; 3]>,
    pub first_below: Given<'a, usize>,
    pub below: Given<'a, usize>,
    pub brought: Given<'a, [usize; 3]>,
    pub brought_share: Given<'a, f64>,
    pub rhythm: [f64; 3],
    pub arms: Given<'a, usize>,
    pub arm_bones: Given<'a, [f64; 3]>,
    pub first_carrying: Given<'a, usize>,
    pub carrying: Given<'a, usize>,
    pub first_lifted: Given<'a, usize>,
    pub lifted: Given<'a, [usize; 2]>,
    pub lifted_part: Given<'a, f64>,
    pub followers: Given<'a, usize>,
    pub follower_points: Given<'a, [f64; 3]>,
    pub first_leading: Given<'a, usize>,
    pub leading: Given<'a, usize>,
    pub eased: Given<'a, usize>,
    pub first_helper: Given<'a, usize>,
    pub helpers: Given<'a, usize>,
    pub helper_shares: Given<'a, f64>,
    pub riders: Given<'a, usize>,
    pub first_way: Given<'a, usize>,
    pub way: Given<'a, usize>,
    pub way_back: Given<'a, bool>,
}

pub fn span(first: &[usize], k: usize) -> Range<usize> {
    first[k]..first[k + 1]
}

impl Figure<'_> {
    pub fn joints(&self) -> usize {
        self.parents.len()
    }

    pub fn columns(&self) -> usize {
        self.axes.len()
    }

    pub fn below(&self, joint: usize) -> &[usize] {
        &self.below[span(&self.first_below, joint)]
    }

    pub fn axes_of(&self, joint: usize) -> &[Vector] {
        &self.axes[span(&self.first_axis, joint)]
    }

    pub fn helpers_of(&self, joint: usize) -> &[usize] {
        let eased = self.eased.iter().position(|eased| *eased == joint);
        eased.map_or(&[], |k| &self.helpers[span(&self.first_helper, k)])
    }

    pub fn composed(&self, joint: usize, angles: &[f64]) -> Turn {
        let own = span(&self.first_axis, joint);
        let turns = self.axes[own.clone()].iter().zip(&angles[own]).filter(|(_, degrees)| **degrees != 0.0);
        turns.map(|(axis, degrees)| about(axis, *degrees)).reduce(multiplied).unwrap_or(STILL)
    }

    pub fn rhythm(&self, bone: &Vector, direction: &Vector) -> f64 {
        let [from, share, limit] = self.rhythm;
        let raised = |radians: f64| ((radians.to_degrees() - from) * share).clamp(0.0, limit);
        let lifted = norm(&cross(bone, direction)).atan2(dot(bone, direction));
        let behind = (-direction[2]).max(0.0).atan2(direction[0].hypot(direction[1]));
        raised(lifted) - 2.0 * raised(behind)
    }

    pub fn carried(&self, arm: usize, q: &[Turn]) -> Turn {
        let between = &self.carrying[span(&self.first_carrying, arm)];
        between.iter().map(|joint| q[*joint]).reduce(multiplied).unwrap_or(STILL)
    }

    pub fn bring(&self, angles: &mut [f64]) {
        for ([_, to, from], share) in self.brought.iter().zip(self.brought_share.iter()) {
            angles[*to] += share * angles[*from];
        }
    }

    pub fn lift(&self, arm: usize, rhythm: f64, angles: &mut [f64], mut recompose: impl FnMut(usize, &[f64])) {
        let own = span(&self.first_lifted, arm);
        for ([_, column], part) in self.lifted[own.clone()].iter().zip(&self.lifted_part[own.clone()]) {
            angles[*column] += rhythm * part;
        }
        for alike in self.lifted[own].chunk_by(|a, b| a[0] == b[0]) {
            recompose(alike[0][0], angles);
        }
    }

    pub fn driven(&self, angles: &mut [f64], q: &mut [Turn]) {
        self.bring(angles);
        for [joint, ..] in self.brought.iter() {
            q[*joint] = self.composed(*joint, angles);
        }
        for (arm, joint) in self.arms.iter().enumerate() {
            let bone = &self.arm_bones[arm];
            let rhythm = self.rhythm(bone, &rotated(&rows(q[*joint]), bone));
            self.lift(arm, rhythm, angles, |joint, angles| q[joint] = self.composed(joint, angles));
            q[*joint] = multiplied(back(self.carried(arm, q)), q[*joint]);
        }
        for (k, joint) in self.followers.iter().enumerate() {
            q[*joint] = self.following(k, q);
        }
        self.eased(q);
    }

    pub fn solved(&self, angles: &mut [f64], q: &mut [Turn]) {
        for (joint, q) in q.iter_mut().enumerate() {
            *q = self.composed(joint, angles);
        }
        self.driven(angles, q);
    }

    fn following(&self, k: usize, q: &[Turn]) -> Turn {
        let (joint, point) = (self.followers[k], &self.follower_points[k]);
        let moved = self.leading[span(&self.first_leading, k)].iter().fold(*point, |moved, above| {
            let at = &self.positions[*above];
            plus(&rotated(&rows(q[*above]), &minus(&moved, at)), at)
        });
        from_to(&minus(point, &self.positions[joint]), &minus(&moved, &self.positions[joint]))
    }

    pub fn eased(&self, q: &mut [Turn]) {
        self.eased_of(q, |_| true);
    }

    pub fn eased_of(&self, q: &mut [Turn], own: impl Fn(usize) -> bool) {
        for (k, joint) in self.eased.iter().enumerate().filter(|(_, joint)| own(**joint)) {
            let helpers = span(&self.first_helper, k);
            shared(q[*joint], &self.helper_shares[helpers.clone()], |n, turn| {
                q[self.helpers[helpers.start + n]] = turn
            });
        }
        for (k, rider) in self.riders.iter().enumerate() {
            let way = span(&self.first_way, k);
            let turns = self.way[way.clone()].iter().zip(&self.way_back[way]);
            let turns = turns.map(|(joint, ahead)| if *ahead { back(q[*joint]) } else { q[*joint] });
            q[*rider] = turns.reduce(multiplied).unwrap_or(STILL);
        }
    }

    pub fn standing<const ROWS: usize>(&self, turn: Turn, root: &Vector) -> Place<ROWS> {
        let nowhere: Place<ROWS> = from_fn(|row| from_fn(|k| f64::from(u8::from(row == k))));
        under(&nowhere, turn, &plus(&self.offsets[0], root))
    }

    pub fn world<const ROWS: usize>(&self, q: &[Turn], root: &Vector, out: &mut [Place<ROWS>]) {
        out[0] = self.standing(q[0], root);
        for j in 1..self.joints() {
            out[j] = under(&out[self.parents[j] as usize], q[j], &self.offsets[j]);
        }
    }

    pub fn moved<const ROWS: usize>(&self, joints: &[usize], q: &[Turn], world: &mut [Place<ROWS>]) {
        for j in joints {
            world[*j] = under(&world[self.parents[*j] as usize], q[*j], &self.offsets[*j]);
        }
    }
}

const ROUNDED: f64 = 1e-6;
const SWEPT_FINELY: f64 = 1.0;
const REVOLUTION: usize = 180;
const HALVED: usize = 30;

fn within_turn(degrees: f64, [low, high]: [f64; 2]) -> f64 {
    let middle = if low.is_finite() && high.is_finite() { (low + high) / 2.0 } else { 0.0 };
    middle + wrapped(degrees - middle)
}

fn inside(angles: &[f64], ends: &[[f64; 2]]) -> bool {
    let least = ROUNDED.to_degrees();
    angles.iter().zip(ends).all(|(angle, [low, high])| low - least <= *angle && *angle <= high + least)
}

fn least_that_brings_inside(ends: &[[f64; 2]], ways: impl Fn(f64) -> ([Vector; 2], bool)) -> Option<(f64, usize)> {
    let brings = |degrees: f64, side: usize| {
        let (found, reachable) = ways(degrees);
        reachable && inside(&found[side], &ends[1..])
    };
    let mut best: Option<(f64, usize)> = None;
    for (sign, side) in [(1.0, 0), (-1.0, 0), (1.0, 1), (-1.0, 1)] {
        let [low, high] = ends[0];
        let steps = (1..).map(|k| sign * SWEPT_FINELY * f64::from(k)).take_while(|at| (low..=high).contains(at));
        let last = best.map_or(REVOLUTION, |(at, _)| (at.abs() / SWEPT_FINELY).ceil() as usize);
        let Some(mut enough) = steps.take(last).find(|at| brings(*at, side)) else { continue };
        let mut short = enough - sign * SWEPT_FINELY;
        for _ in 0..HALVED {
            let middle = (short + enough) / 2.0;
            *if brings(middle, side) { &mut enough } else { &mut short } = middle;
        }
        if best.is_none_or(|(least, _)| enough.abs() < least.abs() - ROUNDED) {
            best = Some((enough, side));
        }
    }
    best
}

pub fn read_back(axes: &[Vector], turn: Turn, ends: &[[f64; 2]], out: &mut [f64]) {
    read_many(axes, std::slice::from_ref(&turn), ends, out);
}

pub fn read_many(axes: &[Vector], turns: &[Turn], ends: &[[f64; 2]], out: &mut [f64]) {
    if axes.is_empty() {
        return;
    }
    let three = match axes {
        [.., a, b, c] => Some(Three::of([*a, *b, *c])),
        _ => None,
    };
    for (turn, result) in turns.iter().zip(out.chunks_exact_mut(axes.len())) {
        reading(axes, *turn, ends, three.as_ref(), result);
    }
}

fn reading(axes: &[Vector], turn: Turn, ends: &[[f64; 2]], three: Option<&Three>, out: &mut [f64]) {
    let size = turn.iter().fold(0.0, |sum, x| sum + x * x).sqrt();
    let turn @ [x, y, z, w] = turn.map(|x| x / size);
    let near = |radians: &[f64], out: &mut [f64]| {
        let ends = &ends[ends.len() - out.len()..];
        out.iter_mut().zip(radians).zip(ends).for_each(|((out, x), ends)| *out = within_turn(x.to_degrees(), *ends));
    };
    match axes {
        [] => {}
        [axis] => near(&[2.0 * dot(&[x, y, z], axis).atan2(w)], out),
        [a, b] => {
            let [first, second] = [a, b].map(|[x, y, z]| [*x, *y, *z, 0.0]);
            let alike = |one: Turn| (0..4).fold(0.0, |sum, k| sum + one[k] * turn[k]);
            let (none, last, ahead) = (alike(STILL), alike(second), alike(first));
            let both = alike(multiplied(first, second));
            let (sum, less) = ((last + ahead).atan2(none - both), (ahead - last).atan2(none + both));
            near(&[sum + less, sum - less], out);
        }
        [more @ .., _, _, _] => {
            let (three, last_ends) = (three.unwrap(), &ends[more.len()..]);
            let free = last_ends.as_flattened().iter().all(|end| end.is_infinite());
            let ways = |turn: Turn| {
                let (found, reachable) = three.readings(turn);
                if free {
                    return (found, reachable);
                }
                (found.map(|way| from_fn(|k| within_turn(way[k], last_ends[k]))), reachable)
            };
            let (found, reachable) = ways(turn);
            let (first, last) = out.split_at_mut(more.len());
            let turned = found.map(|way| way.iter().fold(0.0, |sum, x| sum + x.abs()));
            first.fill(0.0);
            last.copy_from_slice(&found[usize::from(turned[1] < turned[0] - ROUNDED)]);
            if reachable || more.is_empty() {
                if free {
                    return;
                }
                if let Some(way) = found.iter().find(|way| inside(&way[..], last_ends)) {
                    last.copy_from_slice(way);
                    return;
                }
            }
            if let [axis] = more {
                let ways = |degrees: f64| ways(multiplied(back(about(axis, degrees)), turn));
                if let Some((degrees, side)) = least_that_brings_inside(ends, ways) {
                    first[0] = degrees;
                    last.copy_from_slice(&ways(degrees).0[side]);
                }
            }
        }
    }
}

#[repr(C)]
pub struct Masses<'a> {
    pub joints: Given<'a, usize>,
    pub shares: Given<'a, f64>,
    pub offsets: Given<'a, [f64; 3]>,
}

impl Masses<'_> {
    pub fn centre<const ROWS: usize>(&self, world: &[Place<ROWS>]) -> Vector {
        let parts = self.joints.iter().zip(self.offsets.iter()).zip(self.shares.iter());
        parts.fold([0.0; 3], |sum, ((joint, offset), share)| {
            let at = put(&world[*joint], offset);
            from_fn(|k| share.mul_add(at[k], sum[k]))
        })
    }
}

#[repr(C)]
pub struct Rules<'a> {
    pub arms: Given<'a, usize>,
    pub arm_frames: Given<'a, [[f64; 3]; 2]>,
    pub arm_sides: Given<'a, f64>,
    pub ranged: Given<'a, usize>,
    pub ends: Given<'a, [[f64; 2]; 2]>,
    pub read_within: Given<'a, [f64; 2]>,
    pub first_term: Given<'a, usize>,
    pub term: Given<'a, usize>,
    pub weight: Given<'a, f64>,
    pub table_by: Given<'a, [usize; 2]>,
    pub table_grids: Given<'a, [usize; 3]>,
    pub table_values: Given<'a, [usize; 2]>,
    pub numbers: Given<'a, f64>,
    pub part_of: Given<'a, usize>,
    pub part_tables: Given<'a, [usize; 4]>,
    pub first_part: Given<'a, usize>,
    pub period: Given<'a, f64>,
    pub until: Given<'a, [f64; 2]>,
    pub needed: Given<'a, usize>,
    pub capsule_joints: Given<'a, usize>,
    pub capsule_ends: Given<'a, [[f64; 3]; 2]>,
    pub pairs: Given<'a, [usize; 2]>,
    pub near: Given<'a, f64>,
}

#[derive(Clone, Copy)]
pub struct Capsule {
    from: Vector,
    along: Vector,
    square: f64,
}

pub fn within(grid: &[f64], x: f64) -> (usize, f64) {
    let k = grid.partition_point(|at| *at <= x).clamp(1, grid.len() - 1) - 1;
    (k, ((x - grid[k]) / (grid[k + 1] - grid[k])).clamp(0.0, 1.0))
}

pub fn mixed(below: f64, above: f64, share: f64) -> f64 {
    (1.0 - share) * below + share * above
}

fn apart(a: &Capsule, b: &Capsule) -> f64 {
    let off = minus(&a.from, &b.from);
    let (aa, bb, ab) = (a.square, b.square, dot(&a.along, &b.along));
    let (ao, bo) = (dot(&a.along, &off), dot(&b.along, &off));
    let det = aa * bb - ab * ab;
    let s = if det < PARALLEL { 0.0 } else { ((ab * bo - ao * bb) / det).clamp(0.0, 1.0) };
    let t = (ab * s + bo) / bb;
    let s = if t < 0.0 {
        (-ao / aa).clamp(0.0, 1.0)
    } else if t > 1.0 {
        ((ab - ao) / aa).clamp(0.0, 1.0)
    } else {
        s
    };
    let t = t.clamp(0.0, 1.0);
    norm(&from_fn(|k| t.mul_add(-b.along[k], s.mul_add(a.along[k], off[k]))))
}

pub struct Three {
    axes: [Vector; 3],
    beside: Vector,
    along: f64,
    fixed: f64,
    size: f64,
    middle: f64,
    side_of_rest: f64,
}

impl Three {
    pub fn of([a, b, c]: [Vector; 3]) -> Self {
        let (beside, along) = (cross(&b, &c), dot(&b, &c));
        let fixed = dot(&a, &b) * along;
        let (x, y) = (dot(&a, &c) - fixed, dot(&a, &beside));
        let (size, middle) = (x.hypot(y), y.atan2(x));
        let side_of_rest = if middle > 0.0 { -1.0 } else { 1.0 };
        Self { axes: [a, b, c], beside, along, fixed, size, middle, side_of_rest }
    }

    pub fn ways(&self, turn: Turn) -> [Vector; 2] {
        self.readings(turn).0
    }

    fn readings(&self, turn: Turn) -> ([Vector; 2], bool) {
        let [a, b, c] = &self.axes;
        let turned = rotated(&rows(turn), c);
        let ahead = dot(&turned, a);
        let lean = self.side_of_rest * ((ahead - self.fixed) / self.size).clamp(-1.0, 1.0).acos();
        let ways = [lean, -lean].map(|lean| {
            let middle = self.middle + lean;
            let (sin, cos) = (middle / 2.0).sin_cos();
            let (up, less) = (2.0 * sin * cos, 2.0 * sin * sin);
            let v = from_fn(|k| (1.0 - less) * c[k] + up * self.beside[k] + less * self.along * b[k]);
            let outer = dot(&cross(&v, &turned), a).atan2(dot(&v, &turned) - dot(&v, a) * ahead);
            let inner = [b[0] * sin, b[1] * sin, b[2] * sin, cos];
            let [x, y, z, w] = multiplied(back(multiplied(by(a, outer), inner)), turn);
            let last = 2.0 * dot(&[x, y, z], c).atan2(w);
            [outer, middle, last].map(|radians| wrapped(radians.to_degrees()))
        });
        (ways, (ahead - self.fixed).abs() <= self.size)
    }
}

struct Best {
    off: f64,
    angles: [f64; 4],
}

pub struct Space {
    pub q: Vec<Turn>,
    pub world: Vec<Place<3>>,
    pub capsules: Vec<Capsule>,
}

impl Space {
    pub fn of(figure: &Figure) -> Self {
        Self { q: vec![STILL; figure.joints()], world: vec![[[0.0; 4]; 3]; figure.joints()], capsules: Vec::new() }
    }
}

impl Rules<'_> {
    pub fn terms(&self) -> usize {
        self.ranged.len() + self.period.len() + self.pairs.len()
    }

    pub fn columns(&self, figure: &Figure) -> usize {
        figure.columns() + 4 * self.arms.len()
    }

    pub fn measured(&self, figure: &Figure, k: usize, turn: Turn) -> [f64; 4] {
        let (turn, mirrored) = (rows(turn), |[x, y, z]: Vector| [x * self.arm_sides[k], y, z]);
        let [bone, fore] = self.arm_frames[k];
        let [u, f] = [bone, fore].map(|v| mirrored(rotated(&turn, &v)));
        let length = u[2].hypot(u[0]);
        let upright = length < UPRIGHT;
        let level = if upright { [0.0, 0.0, 1.0] } else { [u[2] / length, 0.0, -u[0] / length] };
        let lift = length.atan2(-u[1]);
        let plane = if upright { 0.0 } else { u[2].atan2(-u[0]) };
        let turn = dot(&f, &cross(&u, &level)).atan2(dot(&f, &level));
        let rhythm = if figure.arms.is_empty() { 0.0 } else { figure.rhythm(&mirrored(bone), &u) };
        [lift.to_degrees(), plane.to_degrees(), turn.to_degrees(), rhythm]
    }

    pub fn measure(&self, figure: &Figure, row: &mut [f64]) {
        for (k, joint) in self.arms.iter().enumerate() {
            let own = figure.columns() + 4 * k;
            let found = self.measured(figure, k, figure.composed(*joint, row));
            row[own..own + 4].copy_from_slice(&found);
        }
    }

    fn sum(&self, k: usize, row: &[f64]) -> f64 {
        let own = span(&self.first_term, k);
        self.term[own.clone()].iter().zip(&self.weight[own]).fold(0.0, |sum, (column, by)| sum + row[*column] * by)
    }

    fn table(&self, k: usize, row: &[f64], level: usize) -> f64 {
        let (values, [first, second]) = (&self.numbers[self.table_values[k][level]..], self.table_by[k]);
        let [from, middle, to] = self.table_grids[k];
        if first == NONE {
            return values[0];
        }
        let (i, s) = within(&self.numbers[from..middle], self.sum(first, row));
        if second == NONE {
            return mixed(values[i], values[i + 1], s);
        }
        let (j, t) = within(&self.numbers[middle..to], self.sum(second, row));
        let wide = to - middle;
        let [here, next] = [i, i + 1].map(|i| mixed(values[i * wide + j], values[i * wide + j + 1], t));
        mixed(here, next, s)
    }

    fn end(&self, [from, to]: [usize; 2], row: &[f64], level: usize) -> Option<f64> {
        let known = from < to && self.table_values[from][level] != NONE;
        known.then(|| (from..to).fold(0.0, |sum, k| sum + self.table(k, row, level)))
    }

    fn past_rule(&self, rule: usize, row: &[f64], level: usize) -> f64 {
        let (parts, mut outside) = (span(&self.first_part, rule), f64::NEG_INFINITY);
        let (oval, mut share, mut far) = (parts.len() > 1, 0.0_f64, 0.0_f64);
        for part in parts {
            let (mut value, [a, b, c, d]) = (self.sum(self.part_of[part], row), self.part_tables[part]);
            let ends = (self.end([a, b], row, level), self.end([c, d], row, level));
            if oval {
                let end = if value > 0.0 { ends.1 } else { ends.0 };
                share += (value / end.unwrap_or(f64::INFINITY)).powi(2);
                far += value * value;
                continue;
            }
            if let ((Some(low), Some(high)), true) = (ends, self.period[rule] > 0.0) {
                let (middle, half) = ((low + high) / 2.0, self.period[rule] / 2.0);
                value = middle + (value - middle + half).rem_euclid(self.period[rule]) - half;
            }
            outside = ends.0.map_or(outside, |low| outside.max(low - value));
            outside = ends.1.map_or(outside, |high| outside.max(value - high));
            if value >= self.until[rule][level] {
                outside = f64::NEG_INFINITY;
            }
        }
        if oval && share > 0.0 { far.sqrt() - far.sqrt() / share.sqrt() } else { outside }
    }

    pub fn past(&self, row: &[f64], level: usize, out: &mut [f64]) {
        let (ranges, rules) = out.split_at_mut(self.ranged.len());
        for ((out, column), ends) in ranges.iter_mut().zip(self.ranged.iter()).zip(self.ends.iter()) {
            let ([low, high], own) = (ends[level], row[*column]);
            *out = (low - own).max(own - high);
        }
        for (rule, out) in rules.iter_mut().take(self.period.len()).enumerate() {
            *out = self.past_rule(rule, row, level);
        }
    }

    pub fn overlaps<const ROWS: usize>(&self, world: &[Place<ROWS>], capsules: &mut Vec<Capsule>, out: &mut [f64]) {
        capsules.clear();
        capsules.extend(self.capsule_joints.iter().zip(self.capsule_ends.iter()).map(|(joint, ends)| {
            let [from, to] = ends.map(|end| put(&world[*joint], &end));
            let along = minus(&to, &from);
            Capsule { from, along, square: dot(&along, &along) }
        }));
        let out = &mut out[self.ranged.len() + self.period.len()..];
        for ((out, [a, b]), near) in out.iter_mut().zip(self.pairs.iter()).zip(self.near.iter()) {
            *out = near - apart(&capsules[*a], &capsules[*b]);
        }
    }

    fn turns(&self, figure: &Figure, row: &mut [f64], q: &mut [Turn]) {
        figure.bring(row);
        for (arm, _) in figure.arms.iter().enumerate() {
            figure.lift(arm, row[figure.columns() + 4 * arm + 3], row, |_, _| {});
        }
        for joint in self.needed.iter() {
            q[*joint] = figure.composed(*joint, row);
        }
        for (arm, joint) in figure.arms.iter().enumerate() {
            q[*joint] = multiplied(back(figure.carried(arm, q)), q[*joint]);
        }
    }

    fn overlaps_of(&self, figure: &Figure, q: &[Turn], space: (&mut [Place<3>], &mut Vec<Capsule>), out: &mut [f64]) {
        if let Some((_, others)) = self.needed.split_first() {
            space.0[0] = figure.standing(q[0], &[0.0; 3]);
            figure.moved(others, q, space.0);
            self.overlaps(space.0, space.1, out);
        }
    }

    pub fn excess(&self, figure: &Figure, row: &mut [f64], level: usize, space: &mut Space, out: &mut [f64]) {
        self.measure(figure, row);
        self.past(row, level, out);
        self.turns(figure, row, &mut space.q);
        self.overlaps_of(figure, &space.q, (&mut space.world, &mut space.capsules), out);
    }

    pub fn excess_of(&self, figure: &Figure, row: &[f64], q: &[Turn], space: &mut Space, out: &mut [f64]) {
        self.past(row, LIMIT, out);
        self.overlaps_of(figure, q, (&mut space.world, &mut space.capsules), out);
    }

    pub fn readings(&self, figure: &Figure) -> Vec<Option<Three>> {
        let three = |joint: usize| match figure.axes_of(joint) {
            [a, b] => Some(Three::of([*a, *b, unit(&cross(a, b))])),
            [a, b, c] | [_, a, b, c] => Some(Three::of([*a, *b, *c])),
            _ => None,
        };
        (0..figure.joints()).map(three).collect()
    }

    fn read(&self, figure: &Figure, joint: usize, reading: &Option<Three>, turn: Turn, out: &mut [f64]) {
        let own = span(&figure.first_axis, joint);
        let Some(three) = reading else {
            if let [axis] = figure.axes[own] {
                let [x, y, z, w] = turn;
                out[0] = wrapped((2.0 * dot(&[x, y, z], &axis).atan2(w)).to_degrees());
            }
            return;
        };
        let ends = &self.read_within[own];
        let mut best = Best { off: f64::INFINITY, angles: [0.0; 4] };
        let mut weigh = |angles: [f64; 4]| {
            let mut sums = [0.0; 2];
            for (angle, [low, high]) in angles.iter().zip(ends) {
                sums = [sums[0] + (low - angle).max(angle - high).max(0.0), sums[1] + angle.abs()];
            }
            let off = (sums[0] * 100.0).round_ties_even() / 100.0 * 1e4 + sums[1];
            if off < best.off {
                best = Best { off, angles };
            }
        };
        if out.len() < 4 {
            for [a, b, c] in three.ways(turn) {
                weigh([a, b, c, 0.0]);
            }
        } else {
            let (axis, [low, high]) = (&figure.axes[figure.first_axis[joint]], ends[0]);
            let steps = ((high + 1.0 - low) / SWEPT).ceil() as usize;
            let mut at: Vec<f64> = (0..steps).map(|k| low + SWEPT * k as f64).collect();
            if let Err(k) = at.binary_search_by(|at| at.total_cmp(&0.0)) {
                at.insert(k, 0.0);
            }
            for first in at {
                for [a, b, c] in three.ways(multiplied(back(about(axis, first)), turn)) {
                    weigh([first, a, b, c]);
                }
            }
        }
        out.copy_from_slice(&best.angles[..out.len()]);
    }

    pub fn named(&self, figure: &Figure, readings: &[Option<Three>], q: &[Turn], row: &mut [f64]) {
        let mut chest = [STILL; 2];
        for (arm, joint) in figure.arms.iter().enumerate() {
            chest[arm] = multiplied(figure.carried(arm, q), q[*joint]);
        }
        let against =
            |joint: usize| figure.arms.iter().position(|arm| *arm == joint).map_or(q[joint], |arm| chest[arm]);
        for (k, joint) in self.arms.iter().enumerate() {
            let own = figure.columns() + 4 * k;
            row[own..own + 4].copy_from_slice(&self.measured(figure, k, against(*joint)));
        }
        for (joint, reading) in readings.iter().enumerate() {
            self.read(figure, joint, reading, against(joint), &mut row[span(&figure.first_axis, joint)]);
        }
        for (arm, _) in figure.arms.iter().enumerate() {
            let rhythm = row[figure.columns() + 4 * arm + 3];
            figure.lift(arm, -rhythm, row, |_, _| {});
        }
        for ([_, to, from], share) in figure.brought.iter().zip(figure.brought_share.iter()) {
            row[*to] -= share * row[*from];
        }
    }
}
