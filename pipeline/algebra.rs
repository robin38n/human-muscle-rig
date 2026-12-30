#![allow(dead_code)]

use crate::handed::{higher, lower};
use std::array::from_fn;

const LANES: usize = 8;
const SWEEPS: usize = 60;
const UPRIGHT: f64 = 1e-15;
const NOTHING: f64 = 1e-34;
const LOST: f64 = 0.1;

pub type Square<const N: usize> = [[f64; N]; N];

#[inline(always)]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let mut sum = [0.0; LANES];
    for (a, b) in a.iter().zip(b) {
        sum = from_fn(|k| a[k].mul_add(b[k], sum[k]));
    }
    for (sum, (a, b)) in sum.iter_mut().zip(a_rest.iter().zip(b_rest)) {
        *sum = a.mul_add(*b, *sum);
    }
    let four: [f64; LANES / 2] = from_fn(|k| sum[k] + sum[k + LANES / 2]);
    (four[0] + four[2]) + (four[1] + four[3])
}

#[inline(always)]
pub fn add(out: &mut [f64], much: f64, way: &[f64]) {
    for (out, way) in out.iter_mut().zip(way) {
        *out = much.mul_add(*way, *out);
    }
}

fn unit<const N: usize>() -> Square<N> {
    from_fn(|r| from_fn(|c| if r == c { 1.0 } else { 0.0 }))
}

fn turn_that_parts(aa: f64, ab: f64, bb: f64) -> [f64; 3] {
    let lean = (bb - aa) / (2.0 * ab);
    let slope = 1.0_f64.copysign(lean) / (lean.abs() + lean.mul_add(lean, 1.0).sqrt());
    let cos = 1.0 / slope.mul_add(slope, 1.0).sqrt();
    [slope, cos, slope * cos]
}

pub struct Eigen<const N: usize> {
    pub values: [f64; N],
    pub ways: Square<N>,
}

pub fn symmetric<const N: usize>(mut a: Square<N>) -> Eigen<N> {
    let mut ways = unit::<N>();
    for _ in 0..SWEEPS {
        let mut still = true;
        for p in 0..N {
            for q in p + 1..N {
                let (aa, ab, bb) = (a[p][p], a[p][q], a[q][q]);
                if aa.abs() + ab.abs() == aa.abs() && bb.abs() + ab.abs() == bb.abs() {
                    continue;
                }
                still = false;
                let [slope, cos, sin] = turn_that_parts(aa, ab, bb);
                for k in (0..N).filter(|k| *k != p && *k != q) {
                    let (one, other) = (a[k][p], a[k][q]);
                    (a[k][p], a[k][q]) = (cos * one - sin * other, sin * one + cos * other);
                    (a[p][k], a[q][k]) = (a[k][p], a[k][q]);
                }
                (a[p][p], a[q][q]) = (aa - slope * ab, bb + slope * ab);
                (a[p][q], a[q][p]) = (0.0, 0.0);
                let (one, other) = (ways[p], ways[q]);
                ways[p] = from_fn(|k| cos * one[k] - sin * other[k]);
                ways[q] = from_fn(|k| sin * one[k] + cos * other[k]);
            }
        }
        if still {
            break;
        }
    }
    let mut order: [usize; N] = from_fn(|k| k);
    order.sort_by(|i, j| a[*i][*i].total_cmp(&a[*j][*j]));
    Eigen { values: order.map(|k| a[k][k]), ways: order.map(|k| ways[k]) }
}

pub fn inverse_where_it_holds<const N: usize>(a: Square<N>, cut: f64) -> Square<N> {
    let Eigen { values, ways } = symmetric(a);
    let least = cut * values.iter().fold(0.0, |most: f64, value| most.max(value.abs()));
    let mut out = [[0.0; N]; N];
    for (value, way) in values.iter().zip(&ways).filter(|(value, _)| value.abs() > least) {
        for (out, much) in out.iter_mut().zip(way) {
            add(out, much / value, way);
        }
    }
    out
}

pub fn turn_onto(from_by_to: &Square<3>) -> [f64; 4] {
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = *from_by_to;
    let found = symmetric([
        [xx - yy - zz, xy + yx, zx + xz, yz - zy],
        [xy + yx, yy - xx - zz, yz + zy, zx - xz],
        [zx + xz, yz + zy, zz - xx - yy, xy - yx],
        [yz - zy, zx - xz, xy - yx, xx + yy + zz],
    ]);
    let turn = found.ways[3];
    if turn[3] < 0.0 { turn.map(|x| -x) } else { turn }
}

pub fn cholesky(a: &mut [f64], many: usize) -> bool {
    for k in 0..many {
        let (done, rest) = a.split_at_mut((k + 1) * many);
        let own = &mut done[k * many + k..];
        let root = own[0].sqrt();
        if root.is_nan() || root <= 0.0 {
            return false;
        }
        own.iter_mut().for_each(|own| *own /= root);
        for (column, j) in rest.chunks_exact_mut(many).zip(1..).filter(|(_, j)| own[*j] != 0.0) {
            add(&mut column[k + j..], -own[j], &own[j..]);
        }
    }
    true
}

pub fn forward(root: &[f64], x: &mut [f64]) {
    let many = x.len();
    for (k, column) in root.chunks_exact(many).enumerate() {
        let (own, rest) = x[k..].split_first_mut().unwrap();
        *own /= column[k];
        add(rest, -*own, &column[k + 1..]);
    }
}

pub fn backward(root: &[f64], x: &mut [f64]) {
    let many = x.len();
    for (k, column) in root.chunks_exact(many).enumerate().rev() {
        let (own, rest) = x[k..].split_first_mut().unwrap();
        *own = (*own - dot(&column[k + 1..], rest)) / column[k];
    }
}

pub fn solve(root: &[f64], x: &mut [f64]) {
    forward(root, x);
    backward(root, x);
}

fn both(columns: &mut [f64], tall: usize, p: usize, q: usize) -> (&mut [f64], &mut [f64]) {
    let (before, from) = columns.split_at_mut(q * tall);
    (&mut before[p * tall..][..tall], &mut from[..tall])
}

fn turned(one: &mut [f64], other: &mut [f64], cos: f64, sin: f64, larger_last: bool) {
    let ((a, b), (c, d)) = if larger_last { ((sin, cos), (cos, -sin)) } else { ((cos, -sin), (sin, cos)) };
    for (one, other) in one.iter_mut().zip(other) {
        (*one, *other) = (a.mul_add(*one, b * *other), c.mul_add(*one, d * *other));
    }
}

#[derive(Default)]
pub struct Singular {
    tall: usize,
    high: usize,
    wide: usize,
    mirrors: Vec<f64>,
    columns: Vec<f64>,
    ways: Vec<f64>,
    squares: Vec<f64>,
    sizes: Vec<f64>,
    order: Vec<usize>,
    seen: Vec<f64>,
}

impl Singular {
    pub fn of(&mut self, columns: &[f64], tall: usize) {
        self.tall = tall;
        self.wide = columns.len().checked_div(tall).unwrap_or(0);
        let mirrored = tall > 2 * self.wide;
        self.high = if mirrored { self.wide } else { tall };
        self.mirrors.clear();
        self.columns.clear();
        if mirrored {
            self.mirrors.extend_from_slice(columns);
            self.mirror();
        } else {
            self.columns.extend_from_slice(columns);
        }
        self.part();
        let (high, order) = (self.high.max(1), &mut self.order);
        self.sizes.clear();
        self.sizes.extend(self.columns.chunks_exact(high).map(|column| dot(column, column).sqrt()));
        self.sizes.resize(self.wide, 0.0);
        order.clear();
        order.extend(0..self.wide);
        order.sort_by(|i, j| self.sizes[*j].total_cmp(&self.sizes[*i]));
        self.seen.resize(self.tall, 0.0);
    }

    fn mirror(&mut self) {
        let (tall, wide) = (self.tall, self.wide);
        self.columns.resize(wide * wide, 0.0);
        for k in 0..wide {
            let (done, rest) = self.mirrors.split_at_mut((k + 1) * tall);
            let (above, own) = done[k * tall..].split_at_mut(k);
            self.columns[k * wide..][..k].copy_from_slice(above);
            let size = dot(own, own).sqrt();
            self.columns[k * wide + k] = -size.copysign(own[0]);
            if size > 0.0 {
                let scale = 1.0 / (size * (size + own[0].abs())).sqrt();
                own[0] += size.copysign(own[0]);
                own.iter_mut().for_each(|own| *own *= scale);
            }
            for column in rest.chunks_exact_mut(tall) {
                let much = dot(own, &column[k..]);
                add(&mut column[k..], -much, own);
            }
        }
    }

    fn part(&mut self) {
        let Self { high, wide, columns, ways, squares, .. } = self;
        let (high, wide) = (*high, *wide);
        ways.clear();
        ways.resize(wide * wide, 0.0);
        (0..wide).for_each(|k| ways[k * wide + k] = 1.0);
        for _ in 0..SWEEPS {
            squares.clear();
            squares.extend(columns.chunks_exact(high.max(1)).map(|column| dot(column, column)));
            let (mut still, nothing) = (true, NOTHING * squares.iter().fold(0.0, |most, square| higher(most, *square)));
            for p in 0..wide {
                for q in p + 1..wide {
                    if lower(squares[p], squares[q]) <= nothing {
                        continue;
                    }
                    let (one, other) = both(columns, high, p, q);
                    let (aa, ab, bb) = (squares[p], dot(one, other), squares[q]);
                    if ab.abs() <= UPRIGHT * (aa * bb).sqrt() {
                        continue;
                    }
                    still = false;
                    let [slope, cos, sin] = turn_that_parts(aa, ab, bb);
                    let larger_last = aa < bb;
                    turned(one, other, cos, sin, larger_last);
                    let (mut large, mut small) = (aa - slope * ab, bb + slope * ab);
                    if larger_last {
                        (large, small) = (small, large);
                    }
                    if small < LOST * lower(aa, bb) {
                        small = dot(other, other);
                    }
                    (squares[p], squares[q]) = (large, small);
                    let (one, other) = both(ways, wide, p, q);
                    turned(one, other, cos, sin, larger_last);
                }
            }
            if still {
                break;
            }
        }
    }

    pub fn wide(&self) -> usize {
        self.wide
    }

    pub fn size(&self, k: usize) -> f64 {
        self.sizes[self.order[k]]
    }

    pub fn way(&self, k: usize) -> &[f64] {
        &self.ways[self.order[k] * self.wide..][..self.wide]
    }

    pub fn rank(&self, least: f64) -> usize {
        (0..self.wide).take_while(|k| self.size(*k) > least).count()
    }

    fn see(&mut self, right: &[f64]) {
        self.seen.copy_from_slice(right);
        for (k, mirror) in self.mirrors.chunks_exact(self.tall.max(1)).enumerate() {
            let much = dot(&mirror[k..], &self.seen[k..]);
            add(&mut self.seen[k..], -much, &mirror[k..]);
        }
    }

    pub fn least(&mut self, right: &[f64], cut: f64, out: &mut [f64]) {
        out.fill(0.0);
        self.see(right);
        for k in 0..if self.wide > 0 { self.rank(cut * self.size(0)) } else { 0 } {
            let column = &self.columns[self.order[k] * self.high..][..self.high];
            let much = dot(column, &self.seen[..self.high]) / self.size(k) / self.size(k);
            add(out, much, self.way(k));
        }
    }
}
