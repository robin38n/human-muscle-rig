mod algebra;
mod factored;
mod handed;

use algebra::{add, backward, dot, forward};
use factored::cholesky;
use handed::{Filled, Given, higher};
use std::array::from_fn;

const LANES: usize = 8;
const FLAT: f64 = 1e-12;

struct Centres([Vec<f64>; 3]);

impl Centres {
    fn of(points: &[[f64; 3]]) -> Self {
        Self(from_fn(|k| points.iter().map(|point| point[k]).collect()))
    }

    #[inline(always)]
    fn felt_at(&self, at: &[f64; 3], thin: bool, out: &mut [f64]) {
        let [x, y, z] = &self.0;
        let apart = out.iter_mut().zip(x.iter().zip(y).zip(z));
        let long = |((x, y), z): ((&f64, &f64), &f64)| {
            let (u, v, w) = (at[0] - x, at[1] - y, at[2] - z);
            (u * u + v * v + w * w).sqrt()
        };
        if thin {
            for (out, from) in apart {
                let r = long(from);
                *out = if r > 0.0 { r * r * r.ln() } else { 0.0 };
            }
        } else {
            apart.for_each(|(out, from)| *out = -long(from));
        }
    }
}

struct Mirror {
    way: Vec<f64>,
    share: f64,
}

impl Mirror {
    fn clearing(column: &mut [f64], k: usize) -> Self {
        let mut way = column.to_vec();
        way[..k].fill(0.0);
        let length = dot(&way, &way).sqrt();
        let lands = -length.copysign(way[k]);
        way[k] -= lands;
        let square = dot(&way, &way);
        column[k..].fill(0.0);
        column[k] = lands;
        Self { way, share: if square > 0.0 { 2.0 / square } else { 0.0 } }
    }

    fn turn(&self, x: &mut [f64]) {
        let much = self.share * dot(&self.way, x);
        add(x, -much, &self.way);
    }

    fn turn_both_sides(&self, a: &mut [f64]) {
        let mut moved: Vec<f64> =
            a.chunks_exact(self.way.len()).map(|column| self.share * dot(column, &self.way)).collect();
        let back = self.share / 2.0 * dot(&self.way, &moved);
        add(&mut moved, -back, &self.way);
        for (column, j) in a.chunks_exact_mut(self.way.len()).zip(0..) {
            add(column, -moved[j], &self.way);
            add(column, -self.way[j], &moved);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fitted(
    centres: Given<[f64; 3]>,
    axes: usize,
    values: Given<f64>,
    shift: &[f64; 3],
    scale: &[f64; 3],
    smoothing: f64,
    thin: bool,
    mut out: Filled<f64>,
) -> bool {
    let (many, flat) = (centres.len(), axes + 1);
    if many < flat {
        return false;
    }
    let wide = values.len() / many;
    let soa = Centres::of(&centres);
    let mut a = vec![0.0; many * many];
    for (j, (column, at)) in a.chunks_exact_mut(many).zip(centres.iter()).enumerate() {
        soa.felt_at(at, thin, column);
        column[j] += smoothing;
    }
    let mut level: Vec<Vec<f64>> = vec![vec![1.0; many]];
    level.extend((0..axes).map(|k| centres.iter().map(|at| (at[k] - shift[k]) / scale[k]).collect()));
    let mut right: Vec<Vec<f64>> = (0..wide).map(|c| values.iter().skip(c).step_by(wide).copied().collect()).collect();
    let mut mirrors = Vec::with_capacity(flat);
    for k in 0..flat {
        let (done, rest) = level.split_at_mut(k + 1);
        let mirror = Mirror::clearing(&mut done[k], k);
        rest.iter_mut().chain(&mut right).for_each(|x| mirror.turn(x));
        mirror.turn_both_sides(&mut a);
        mirrors.push(mirror);
    }
    let longest = (0..flat).fold(0.0, |most, k| higher(most, level[k][k].abs()));
    if (0..flat).any(|k| level[k][k].abs() <= FLAT * longest) {
        return false;
    }
    let left = many - flat;
    let mut inner = Vec::with_capacity(left * left);
    for column in a.chunks_exact(many).skip(flat) {
        inner.extend_from_slice(&column[flat..]);
    }
    if !cholesky(&mut inner, left) {
        return false;
    }
    for (right, out) in right.iter().zip(out.chunks_exact_mut(many + flat)) {
        let (weights, plane) = out.split_at_mut(many);
        weights.fill(0.0);
        let solved = &mut weights[flat..];
        solved.copy_from_slice(&right[flat..]);
        if left > 0 {
            forward(&inner, solved);
            backward(&inner, solved);
        }
        for k in (0..flat).rev() {
            let rest = dot(&a[k * many + flat..][..left], solved);
            let above: f64 = (k + 1..flat).map(|j| level[j][k] * plane[j]).sum();
            plane[k] = (right[k] - rest - above) / level[k][k];
        }
        mirrors.iter().rev().for_each(|mirror| mirror.turn(weights));
    }
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn evaluated(
    centres: Given<[f64; 3]>,
    axes: usize,
    weights: Given<f64>,
    shift: &[f64; 3],
    scale: &[f64; 3],
    thin: bool,
    points: Given<[f64; 3]>,
    mut out: Filled<f64>,
) {
    let (many, flat) = (centres.len(), axes + 1);
    let soa = Centres::of(&centres);
    let wide = weights.len() / (many + flat);
    let mut felt = vec![0.0; many.next_multiple_of(LANES)];
    for (at, out) in points.iter().zip(out.chunks_exact_mut(wide)) {
        soa.felt_at(at, thin, &mut felt[..many]);
        for (out, weights) in out.iter_mut().zip(weights.chunks_exact(many + flat)) {
            let (weights, plane) = weights.split_at(many);
            let level: f64 = (0..axes).map(|k| plane[k + 1] * ((at[k] - shift[k]) / scale[k])).sum();
            *out = dot(&felt[..many], weights) + (plane[0] + level);
        }
    }
}
