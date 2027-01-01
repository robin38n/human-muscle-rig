mod figure;
mod handed;
mod morphs;
mod points;

use figure::{Figure, Place, Turn, Vector, dot, from_to, minus, multiplied, rotated, transposed};
use handed::{Filled, Given};
use points::{Points, unbound};
use std::array::from_fn;

const DOWN: Vector = [0.0, -1.0, 0.0];
const STEPS: usize = 30;
const STEP: f64 = 3.0;
const HALVINGS: usize = 5;

struct Grid {
    low: Vector,
    size: [usize; 3],
    first: Vec<usize>,
    points: Vec<Vector>,
    reach: f64,
}

impl Grid {
    fn of(points: &[Vector], reach: f64) -> Self {
        let low = points.iter().fold([f64::INFINITY; 3], |low, p| from_fn(|k| low[k].min(p[k])));
        let high = points.iter().fold([f64::NEG_INFINITY; 3], |high, p| from_fn(|k| high[k].max(p[k])));
        let size = from_fn(|k| if points.is_empty() { 0 } else { ((high[k] - low[k]) / (2.0 * reach)) as usize + 1 });
        let mut grid = Self { low, size, first: Vec::new(), points: points.to_vec(), reach };
        let cells: Vec<usize> = points.iter().map(|p| grid.cell(from_fn(|k| grid.along(p[k], k) as usize))).collect();
        grid.first = vec![0; size.iter().product::<usize>() + 1];
        cells.iter().for_each(|cell| grid.first[cell + 1] += 1);
        (1..grid.first.len()).for_each(|cell| grid.first[cell] += grid.first[cell - 1]);
        let mut next = grid.first.clone();
        for (point, cell) in points.iter().zip(cells) {
            grid.points[next[cell]] = *point;
            next[cell] += 1;
        }
        grid
    }

    fn along(&self, x: f64, k: usize) -> f64 {
        (x - self.low[k]) / (2.0 * self.reach)
    }

    fn cell(&self, [x, y, z]: [usize; 3]) -> usize {
        (x * self.size[1] + y) * self.size[2] + z
    }

    fn near(&self, p: &Vector) -> bool {
        let ends: [[f64; 2]; 3] = from_fn(|k| [p[k] - self.reach, p[k] + self.reach].map(|x| self.along(x, k)));
        if (0..3).any(|k| ends[k][1] < 0.0 || ends[k][0] >= self.size[k] as f64) {
            return false;
        }
        let [x, y, z] = from_fn(|k| ends[k][0] as usize..=(ends[k][1] as usize).min(self.size[k] - 1));
        x.flat_map(|x| y.clone().map(move |y| (x, y))).any(|(x, y)| {
            let [from, to] = [z.start(), z.end()].map(|z| self.cell([x, y, *z]));
            self.points[self.first[from]..self.first[to + 1]].iter().any(|at| {
                let off = minus(at, p);
                dot(&off, &off) < self.reach * self.reach
            })
        })
    }
}

struct Limb<'a> {
    figure: &'a Figure<'a>,
    body: &'a Points<'a>,
    moving: &'a [usize],
    joint: usize,
    given: Turn,
    bone: Vector,
    from_world: figure::Rows,
    out: Vector,
    probes: Vec<usize>,
}

struct Space {
    places: Vec<Vector>,
    q: Vec<Turn>,
    world: Vec<Place<3>>,
    skin: Vec<Place<3>>,
}

impl Space {
    fn pose(&mut self, figure: &Figure) {
        figure.eased(&mut self.q);
        figure.world(&self.q, &[0.0; 3], &mut self.world);
        unbound(figure, &self.world, &mut self.skin);
    }
}

impl Limb<'_> {
    fn swung(&self, tilt: f64) -> Turn {
        let (sin, cos) = tilt.to_radians().sin_cos();
        let direction = from_fn(|k| cos * DOWN[k] + sin * self.out[k]);
        multiplied(from_to(&self.bone, &rotated(&self.from_world, &direction)), self.given)
    }

    fn touches(&self, tilt: f64, q: &[Turn], blocked: &Grid, enough: usize, space: &mut Space) -> bool {
        space.q.copy_from_slice(q);
        space.q[self.joint] = self.swung(tilt);
        space.pose(self.figure);
        let body = self.body.shaped(&space.skin, &mut space.places);
        let mut met = 0;
        let mut left = Vec::new();
        for &probe in &self.probes {
            let p = body.posed(probe, &space.skin);
            if blocked.near(&p) {
                met += 1;
                if met >= enough {
                    return true;
                }
            } else if !self.moving.is_empty() {
                left.push(p);
            }
        }
        if left.len() < enough - met {
            return false;
        }
        let grid = Grid::of(&left, blocked.reach);
        let near: Vec<Vector> =
            self.moving.iter().map(|&i| body.posed(i, &space.skin)).filter(|p| grid.near(p)).collect();
        if near.is_empty() {
            return false;
        }
        let moved = Grid::of(&near, blocked.reach);
        left.iter().filter(|point| moved.near(point)).take(enough - met).count() == enough - met
    }

    fn tilt(&self, q: &[Turn], blocked: &Grid, enough: usize, space: &mut Space) -> f64 {
        let mut touches = |tilt: f64| self.touches(tilt, q, blocked, enough, space);
        let tilts = (0..=STEPS).map(|k| STEP * (STEPS - k) as f64);
        let Some(first) = tilts.clone().position(&mut touches).filter(|first| *first > 0) else { return 0.0 };
        let mut ends = [first, first - 1].map(|k| STEP * (STEPS - k) as f64);
        for _ in 0..HALVINGS {
            let middle = (ends[0] + ends[1]) / 2.0;
            ends[usize::from(!touches(middle))] = middle;
        }
        ends[1]
    }
}

fn led_by(body: &Points, n: usize) -> usize {
    body.joints[body.first[n]]
}

#[unsafe(no_mangle)]
pub extern "C" fn hung(
    figure: &Figure,
    body: &Points,
    joints: Given<usize>,
    twins: Given<usize>,
    bones: Given<[f64; 3]>,
    reach: f64,
    enough: usize,
    probes: usize,
    mut q: Filled<[f64; 4]>,
) {
    let nowhere = vec![[[0.0; 4]; 3]; figure.joints()];
    let mut space = Space { q: q.to_vec(), world: nowhere.clone(), skin: nowhere.clone(), places: Vec::new() };
    let mut world = nowhere;
    figure.world(&q, &[0.0; 3], &mut world);
    let mut hanging = vec![false; figure.joints()];
    for joint in joints.iter().chain(twins.iter()) {
        figure.below(*joint).iter().chain(figure.helpers_of(*joint)).for_each(|j| hanging[*j] = true);
    }
    space.pose(figure);
    let others = (0..body.places.len()).filter(|n| !hanging[led_by(body, *n)]);
    let mut changes = vec![false; body.places.len()];
    body.forms.spans.iter().for_each(|&[i, ..]| changes[i] = true);
    let (moving, still): (Vec<usize>, Vec<usize>) =
        others.partition(|&n| changes[n] || body.joints[body.first[n]..body.first[n + 1]].iter().any(|&j| hanging[j]));
    let others: Vec<Vector> = still.iter().map(|&n| body.posed(n, &space.skin)).collect();
    let blocked = Grid::of(&others, reach);
    for ((joint, twin), bone) in joints.iter().zip(twins.iter()).zip(bones.iter()) {
        let at = |j: usize| world[j].map(|row| row[3]);
        let [x, _, z] = minus(&at(*joint), &at(*twin));
        let above = world[figure.parents[*joint] as usize].map(|[x, y, z, _]| [x, y, z]);
        let length = x.hypot(z).max(1e-9);
        let mut own = vec![false; figure.joints()];
        figure.below(*joint).iter().for_each(|j| own[*j] = true);
        own[*joint] = false;
        figure.riders.iter().filter(|rider| figure.parents[**rider] as usize == *joint).for_each(|j| own[*j] = false);
        let mut limb = Limb {
            figure,
            body,
            moving: &moving,
            joint: *joint,
            given: q[*joint],
            bone: *bone,
            from_world: transposed(&above),
            out: [x / length, 0.0, z / length],
            probes: (0..body.places.len()).filter(|n| own[led_by(body, *n)]).collect(),
        };
        let every = (limb.probes.len() / probes).max(1);
        limb.probes = limb.probes.into_iter().step_by(every).collect();
        let tilt = if joint == twin || others.is_empty() && moving.is_empty() {
            0.0
        } else {
            limb.tilt(&q, &blocked, enough, &mut space)
        };
        q[*joint] = limb.swung(tilt);
    }
}
