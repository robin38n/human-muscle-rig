use crate::figure::{Rows, Turn, Vector, about, cross, dot, minus, norm, plus, rotated, rows, times, transposed};
use crate::holding::{Body, Held, Scratch, axis};
use crate::shapes::{Spot, hull};
use std::array::from_fn;

const TOUCH: f64 = 1e-6;
const STEPS: usize = 100;
const TURNED: f64 = 1e-6;
const BEYOND: f64 = 1e-12;
const CLOSER: f64 = 1e-13;
const SWEEPS: usize = 40;

struct Tip {
    at: Spot,
    along: Option<Spot>,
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

fn tip(corners: &[Spot], over: Spot) -> Option<Tip> {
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

impl Body<'_> {
    fn swept(
        &self,
        region: usize,
        now: &Move,
        (at, out): (&Vector, &Vector),
        among: impl Fn(usize) -> bool,
        (skin, bones, lowest): (&crate::tiles::Skin, &[crate::figure::Place<3>], &mut crate::regions::Lowest),
    ) -> Option<f64> {
        let (up, far) = (now.turn[1], rotated(&transposed(&now.turn), out));
        let mut found = None;
        for _ in 0..SWEEPS {
            let angle = found.unwrap_or(std::f64::consts::FRAC_PI_2);
            let (sin, cos) = angle.sin_cos();
            let way = from_fn(|k| cos * up[k] - sin * far[k]);
            let point = self.regions.lowest(skin, region, (&way, bones), 0.0, &among, lowest).point;
            let off = minus(&now.put(&skin.posed(point, bones)), at);
            let (ahead, above) = (dot(&off, out), off[1]);
            if ahead <= BEYOND || above.atan2(ahead) >= angle - CLOSER {
                break;
            }
            found = Some(above.atan2(ahead));
        }
        found
    }

    pub fn rest(&self, q: &[Turn], held: &Held, near: &Vector, scratch: &mut Scratch) -> (Turn, Vector) {
        self.stand(q, near, scratch);
        self.unbind(scratch);
        let (centre, height, region) = (self.masses.centre(&scratch.world), held.target.point[1], held.anchor);
        let bones = &scratch.bones;
        let skin = &self.skin.changed(&scratch.changes);
        let over = |point: usize| held.target.over(&skin.posed(point, bones));
        let bounded = held.target.half.iter().any(|half| half.is_finite());
        let bounded = bounded && self.regions.points_of(region).any(over);
        let among = |point: usize| !bounded || over(point);
        let mut now = Move { turn: from_fn(axis), shift: [0.0; 3] };
        for step in 0..=STEPS {
            let lowest = &mut scratch.lowest;
            let low = self.regions.lowest(skin, region, (&now.turn[1], bones), TOUCH, among, lowest);
            now.shift[1] = height - low.high;
            if step == STEPS {
                break;
            }
            let touching = lowest.points().map(|point| now.put(&skin.posed(point, bones)));
            let (mut touching, mut corners) = (touching.map(|p| [p[0], p[2]]).collect::<Vec<Spot>>(), Vec::new());
            hull(&mut touching, &mut corners);
            let centre = now.put(&centre);
            let Some(Tip { at, along }) = tip(&corners, [centre[0], centre[2]]) else { break };
            let at = [at[0], height, at[1]];
            let mut out = [centre[0] - at[0], 0.0, centre[2] - at[2]];
            if let Some([x, z]) = along {
                let much = out[0] * x + out[2] * z;
                out = [out[0] - much * x, 0.0, out[2] - much * z];
            }
            let size = norm(&out);
            if size <= BEYOND {
                break;
            }
            let out = out.map(|x| x / size);
            let Some(angle) = self.swept(region, &now, (&at, &out), among, (skin, bones, lowest)) else { break };
            let turn = rows(about(&cross(&[0.0, 1.0, 0.0], &out), angle.to_degrees()));
            let shift = plus(&rotated(&turn, &minus(&now.shift, &at)), &at);
            now = Move { turn: times(&turn, &now.turn), shift };
        }
        let pivot = plus(&self.figure.offsets[0], near);
        let root = plus(near, &minus(&now.put(&pivot), &pivot));
        (turn_of(&now.turn), [near[0], root[1], near[2]])
    }
}
