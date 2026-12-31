mod handed;

use handed::{Filled, Given};
use std::array::from_fn;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

const WIDTH: usize = 8;

type Point = [f64; 3];

#[derive(Clone, Copy)]
#[repr(align(64))]
struct Lane([f64; WIDTH]);

#[derive(Clone, Copy)]
struct Mask([bool; WIDTH]);

impl Mask {
    #[inline(always)]
    fn select(self, yes: Lane, no: Lane) -> Lane {
        Lane(from_fn(|i| if self.0[i] { yes.0[i] } else { no.0[i] }))
    }
}

impl Lane {
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.map(f64::sqrt))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Self(self.0.map(f64::abs))
    }
}

macro_rules! op {
    ($trait:ident, $method:ident, $sign:tt) => {
        impl $trait for Lane {
            type Output = Lane;
            #[inline(always)]
            fn $method(self, other: Lane) -> Lane {
                Lane(from_fn(|i| self.0[i] $sign other.0[i]))
            }
        }
        impl $trait<f64> for Lane {
            type Output = Lane;
            #[inline(always)]
            fn $method(self, other: f64) -> Lane {
                self $sign Lane([other; WIDTH])
            }
        }
        impl $trait<Lane> for f64 {
            type Output = Lane;
            #[inline(always)]
            fn $method(self, other: Lane) -> Lane {
                Lane([self; WIDTH]) $sign other
            }
        }
    };
}
op!(Add, add, +);
op!(Sub, sub, -);
op!(Mul, mul, *);
op!(Div, div, /);

impl AddAssign for Lane {
    #[inline(always)]
    fn add_assign(&mut self, other: Lane) {
        *self = *self + other
    }
}

impl Neg for Lane {
    type Output = Lane;
    #[inline(always)]
    fn neg(self) -> Lane {
        Lane(self.0.map(|x| -x))
    }
}

#[inline(always)]
fn paired(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[2] * b[2] + a[1] * b[1]
}

#[inline(always)]
fn difference(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}

#[inline(always)]
fn cross(a: Point, b: Point) -> Point {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
fn angle(y: Lane, x: Lane) -> Lane {
    const C: [f64; 13] = [
        0.99999999999,
        -0.333333329951,
        0.199999803537,
        -0.142852624925,
        0.111056561898,
        -0.0905113725117,
        0.0750223136191,
        -0.0603854842686,
        0.0439028681509,
        -0.0262715738659,
        0.0116023227962,
        -0.00326148581319,
        0.000430164748343,
    ];
    let (wide, high) = (x.abs(), y.abs());
    let steep = Mask(from_fn(|i| high.0[i] > wide.0[i]));
    let t = steep.select(wide, high) / (steep.select(high, wide) + 1e-300);
    let q = t * t;
    let mut s = Lane([C[12]; WIDTH]);
    for i in (0..12).rev() {
        s = s * q + C[i]
    }
    s = s * t;
    s = steep.select(FRAC_PI_2 - s, s);
    s = Mask(x.0.map(|a| a < 0.0)).select(PI - s, s);
    Mask(y.0.map(|a| a < 0.0)).select(-s, s)
}

#[unsafe(no_mangle)]
pub extern "C" fn winding(points: Given<[f64; 3]>, corners: Given<[[f64; 8]; 9]>, mut out: Filled<f64>) {
    let product = |a: [Lane; 3], b: [Lane; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    for (p, point) in points.iter().enumerate() {
        let mut sum = Lane([0.0; WIDTH]);
        for group in corners.iter() {
            let [a, b, c]: [[Lane; 3]; 3] = from_fn(|k| from_fn(|i| Lane(group[3 * k + i]) - point[i]));
            let (la, lb, lc) = (product(a, a).sqrt(), product(b, b).sqrt(), product(c, c).sqrt());
            let n = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
            sum += angle(product(a, n), la * lb * lc + product(a, b) * lc + product(b, c) * la + product(c, a) * lb);
        }
        out[p] = sum.0.into_iter().fold(0.0, |s, v| s + v) / TAU;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn crossings(
    x: Given<[f64; 3]>,
    edges: Given<[usize; 2]>,
    faces: Given<[usize; 3]>,
    pairs: Given<[usize; 2]>,
    plane: f64,
    mut out: Filled<[usize; 2]>,
) -> usize {
    let mut count = 0;
    for &[i, j] in pairs.iter() {
        let [p, q] = edges[i].map(|k| x[k]);
        let [a, b, c] = faces[j].map(|k| x[k]);
        let way = difference(q, p);
        let u = difference(b, a);
        let v = difference(c, a);
        let across = cross(way, v);
        let size = paired(u, across);
        let off = difference(p, a);
        let s = paired(off, across) / size;
        if !(0.0..=1.0).contains(&s) {
            continue;
        }
        let beside = cross(off, u);
        let t = paired(way, beside) / size;
        if !(t >= 0.0 && s + t <= 1.0) {
            continue;
        }
        let r = paired(v, beside) / size;
        if (0.0..=1.0).contains(&r) && size.abs() > plane * (paired(way, way) * paired(u, u) * paired(v, v)).sqrt() {
            out[count] = [i, j];
            count += 1;
        }
    }
    count
}
