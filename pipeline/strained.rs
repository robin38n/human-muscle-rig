mod figure;
mod handed;

use figure::{Figure, Place, Rows, STILL, Turn, Vector, between, dot, minus, norm, plus, put, rotated, rows, span};
use handed::{Filled, Given, higher, lower};
use std::array::from_fn;

const BLEND: f64 = 0.1;
const AT_CENTRE: f64 = 1e-9;
const APART: f64 = 1e-12;

#[repr(C)]
pub struct Paths<'a> {
    pub first: Given<'a, usize>,
    pub joints: Given<'a, usize>,
    pub offsets: Given<'a, [f64; 3]>,
    pub first_wrap: Given<'a, usize>,
    pub wraps: Given<'a, usize>,
    pub radii: Given<'a, f64>,
    pub sides: Given<'a, [f64; 3]>,
}

fn angle(a: &Vector, b: &Vector) -> f64 {
    dot(a, b).clamp(-1.0, 1.0).acos()
}

fn detour(before: &Vector, here: &Vector, straight: f64, centre: &Vector, radius: f64, side: &Vector) -> f64 {
    let (p, q) = (minus(before, centre), minus(here, centre));
    let (a, b) = (norm(&p), norm(&q));
    if lower(a, b) < AT_CENTRE {
        return 0.0;
    }
    let (u, v, radius) = (p.map(|x| x / a), q.map(|x| x / b), lower(radius, lower(a, b)));
    let both = plus(&u, &v);
    let middle = norm(&both);
    let towards = if middle <= APART { 0.0 } else { dot(&both, side) / middle };
    let held = ((BLEND - towards) / (2.0 * BLEND)).clamp(0.0, 1.0);
    let (short, touching) = (angle(&u, &v), (radius / a).acos() + (radius / b).acos());
    if held == 0.0 && short <= touching {
        return 0.0;
    }
    let round = short + if held > 0.0 { held * (angle(&u, side) + angle(side, &v) - short) } else { 0.0 };
    let along = if round <= touching {
        higher(a * a + b * b - 2.0 * a * b * round.cos(), 0.0).sqrt()
    } else {
        let tangent = |far: f64| higher(far * far - radius * radius, 0.0).sqrt();
        tangent(a) + tangent(b) + radius * (round - touching)
    };
    along - straight
}

impl Paths<'_> {
    fn turned(&self, figure: &Figure, q: &[Turn], world: &[Place<3>], turned: &mut [Rows]) {
        let mut known = vec![false; q.len()];
        for joint in self.wraps.iter().filter(|joint| !std::mem::replace(&mut known[**joint], true)) {
            let (above, half) = (&world[figure.parents[*joint] as usize], rows(between(STILL, q[*joint], 0.5)));
            turned[*joint] = from_fn(|r| from_fn(|c| (0..3).fold(0.0, |sum, n| above[r][n].mul_add(half[n][c], sum))));
        }
    }

    fn length(&self, path: usize, world: &[Place<3>], turned: &[Rows]) -> f64 {
        let at = |point: usize| put(&world[self.joints[point]], &self.offsets[point]);
        let points = span(&self.first, path);
        let (mut total, mut before) = (0.0, None);
        for point in points {
            let here = at(point);
            if let Some(before) = &before {
                let straight = norm(&minus(&here, before));
                total += straight;
                for wrap in span(&self.first_wrap, point) {
                    let joint = self.wraps[wrap];
                    let centre: Vector = from_fn(|k| world[joint][k][3]);
                    let side = rotated(&turned[joint], &self.sides[wrap]);
                    total += detour(before, &here, straight, &centre, self.radii[wrap], &side);
                }
            }
            before = Some(here);
        }
        total
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn lengths(
    figure: &Figure,
    paths: &Paths,
    q: Given<[f64; 4]>,
    pairs: Given<[usize; 2]>,
    mut out: Filled<f64>,
) {
    let (joints, many) = (figure.joints(), paths.first.len() - 1);
    let (mut world, mut turned) = (vec![[[0.0; 4]; 3]; joints], vec![[[0.0; 3]; 3]; joints]);
    let mut pair = 0;
    for (frame, q) in q.chunks_exact(joints).enumerate() {
        figure.world(q, &[0.0; 3], &mut world);
        paths.turned(figure, q, &world, &mut turned);
        if pairs.is_empty() {
            let own = out[frame * many..][..many].iter_mut().enumerate();
            own.for_each(|(path, out)| *out = paths.length(path, &world, &turned));
        }
        while pair < pairs.len() && pairs[pair][0] == frame {
            out[pair] = paths.length(pairs[pair][1], &world, &turned);
            pair += 1;
        }
    }
}
