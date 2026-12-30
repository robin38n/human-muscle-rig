#![allow(dead_code)]

use std::array::from_fn;

const BLOCK: usize = 512;
const FAR: i32 = i32::MAX / 2;

pub type Reach = [i32; 4];

pub const EVERYWHERE: Reach = [FAR; 4];

pub struct Points<'a> {
    u: &'a [f64],
    w: &'a [f64],
    z: &'a [f64],
    lines: Vec<Reach>,
}

pub struct Crossing {
    pub face: usize,
    pub i: i32,
    pub j: i32,
    pub first: bool,
    pub depth: i64,
    pub behind: bool,
}

fn sides([u0, u1, u2]: [f64; 3], [w0, w1, w2]: [f64; 3]) -> ([f64; 4], f64) {
    let (e0u, e0w, e1u, e1w) = (u1 - u0, w1 - w0, u2 - u0, w2 - w0);
    let area = e0u * e1w - e0w * e1u;
    ([e0u, e0w, e1u, e1w], if area.abs() > 1e-12 { area } else { 0.0 })
}

fn wider(a: Reach, b: Reach) -> Reach {
    from_fn(|k| a[k].max(b[k]))
}

impl<'a> Points<'a> {
    pub fn of(across: &'a [f64]) -> Self {
        let points = across.len() / 3;
        let (u, w, z) = (&across[..points], &across[points..][..points], &across[2 * points..][..points]);
        let last = |at: &f64| at.floor() as i64 as i32;
        let before = |at: &f64| -(at.ceil() as i64 as i32);
        let lines = u.iter().zip(w).map(|(u, w)| [last(u), last(w), before(u), before(w)]).collect();
        Self { u, w, z, lines }
    }

    pub fn reach_of_fronts(&self, faces: &[[usize; 3]]) -> Reach {
        let of = |row: &[f64], face: &[usize; 3]| face.map(|corner| row[corner]);
        let fronts = faces.iter().filter(|face| sides(of(self.u, face), of(self.w, face)).1 < 0.0);
        fronts.flatten().fold([-FAR; 4], |all, corner| wider(all, self.lines[*corner]))
    }

    pub fn each(
        &self,
        faces: &[[usize; 3]],
        within: Reach,
        backs: bool,
        wanted: impl Fn(i32, i32) -> bool,
        mut found: impl FnMut(Crossing),
    ) {
        let Self { u, w, z, lines } = self;
        let (mut met, mut reach) = ([0; BLOCK], [[0; 4]; BLOCK]);
        for (block, faces) in faces.chunks(BLOCK).enumerate() {
            let mut count = 0;
            for (n, corners) in faces.iter().enumerate() {
                let [a, b, c] = corners.map(|corner| lines[corner]);
                let far = wider(wider(a, b), c);
                let far: Reach = from_fn(|k| far[k].min(within[k]));
                (met[count], reach[count]) = (n, far);
                count += usize::from((far[0] + far[2]) | (far[1] + far[3]) >= 0);
            }
            for (n, [i1, j1, i0, j0]) in met[..count].iter().zip(&reach) {
                let (face, corners) = (block * BLOCK + n, faces[*n]);
                let (u, w) = (corners.map(|corner| u[corner]), corners.map(|corner| w[corner]));
                let ([e0u, e0w, e1u, e1w], area) = sides(u, w);
                let behind = area > 0.0;
                if area == 0.0 || behind && !backs {
                    continue;
                }
                let z = corners.map(|corner| z[corner]);
                for i in -i0..i1 + 1 {
                    for j in (-j0..j1 + 1).filter(|j| wanted(i, *j)) {
                        let (qu, qw) = (f64::from(i) - u[0], f64::from(j) - w[0]);
                        let (b, c) = ((qu * e1w - qw * e1u) / area, (e0u * qw - e0w * qu) / area);
                        if (b >= -1e-9) & (c >= -1e-9) & (b + c <= 1.0 + 1e-9) {
                            let depth = (z[0] + b * (z[1] - z[0]) + c * (z[2] - z[0])) * 1e7;
                            let (first, depth) = ((i, j) == (-i0, -j0), depth.round_ties_even() as i64);
                            found(Crossing { face, i, j, first, depth, behind });
                        }
                    }
                }
            }
        }
    }
}
