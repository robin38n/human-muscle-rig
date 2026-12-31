mod handed;
mod wide;

use handed::{Filled, Given, higher, lower};
use std::array::from_fn;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use wide::{Lane, Mask, Tangent, WIDTH, ZERO, definite, project};

type Point = [f64; 3];
type Four = [Point; 4];
type Pair = [usize; 4];
type Directions = [[usize; 2]; 3];
type Matrix = [[f64; 9]; 9];
type Stiffness = [[f64; 12]; 12];

const FORM: [[usize; 9]; 2] = [[0, 0, 0, 1, 1, 1, 2, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1, 2]];

const WAY: [[Directions; 9]; 2] = [
    [
        [[0, 0], [0, 0], [0, 1]],
        [[0, 0], [0, 0], [0, 2]],
        [[0, 0], [0, 0], [0, 3]],
        [[2, 1], [0, 0], [0, 1]],
        [[3, 2], [0, 0], [0, 2]],
        [[1, 3], [0, 0], [0, 3]],
        [[2, 1], [3, 1], [0, 1]],
        [[0, 0], [0, 0], [0, 0]],
        [[0, 0], [0, 0], [0, 0]],
    ],
    [
        [[0, 0], [0, 0], [0, 2]],
        [[0, 0], [0, 0], [0, 3]],
        [[0, 0], [0, 0], [1, 2]],
        [[0, 0], [0, 0], [1, 3]],
        [[3, 2], [0, 0], [0, 2]],
        [[3, 2], [0, 0], [1, 2]],
        [[1, 0], [0, 0], [2, 0]],
        [[1, 0], [0, 0], [3, 0]],
        [[1, 0], [3, 2], [2, 0]],
    ],
];

const EDGES: [[usize; 2]; 2] = [[1, 0], [3, 2]];

#[inline(always)]
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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
fn way(x: &Four, [a, b]: [usize; 2]) -> Point {
    difference(x[a], x[b])
}

#[inline(always)]
fn nearest(kind: usize, x: &Four, product: impl Fn(Point, Point) -> f64) -> (f64, usize) {
    let which = if kind == 0 {
        let u = way(x, [2, 1]);
        let v = way(x, [3, 1]);
        let a = way(x, [0, 1]);
        let b = way(x, [0, 2]);
        let c = way(x, [0, 3]);
        let (d1, d2, d3, d4, d5, d6) =
            (product(u, a), product(v, a), product(u, b), product(v, b), product(u, c), product(v, c));
        let (vc, vb, va) = (d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4);
        if d1 <= 0.0 && d2 <= 0.0 {
            0
        } else if d3 >= 0.0 && d4 <= d3 {
            1
        } else if d6 >= 0.0 && d5 <= d6 {
            2
        } else if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            3
        } else if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
            4
        } else if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            5
        } else {
            6
        }
    } else {
        let (u, v, w) = (way(x, [1, 0]), way(x, [3, 2]), way(x, [0, 2]));
        let (a, e, f, c, b) = (product(u, u), product(v, v), product(v, w), product(u, w), product(u, v));
        let across = a * e - b * b;
        let mut s = if across > 1e-12 * a * e { ((b * f - c * e) / across).clamp(0.0, 1.0) } else { 0.0 };
        let mut t = (b * s + f) / e;
        if t < 0.0 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0)
        } else if t > 1.0 {
            t = 1.0;
            s = ((b - c) / a).clamp(0.0, 1.0)
        }
        let end = |v: f64| {
            if v <= 0.0 {
                0
            } else if v >= 1.0 {
                1
            } else {
                2
            }
        };
        match (end(s), end(t)) {
            (2, 2) => 8,
            (2, j) => 6 + j,
            (i, 2) => 4 + i,
            (i, j) => 2 * i + j,
        }
    };
    let own = WAY[kind][which];
    let w = way(x, own[2]);
    let square = match FORM[kind][which] {
        0 => product(w, w),
        1 => {
            let u = way(x, own[0]);
            let v = cross(u, w);
            product(v, v) / product(u, u)
        }
        _ => {
            let n = cross(way(x, own[0]), way(x, own[1]));
            let s = product(w, n);
            s * s / product(n, n)
        }
    };
    (square, which)
}

#[unsafe(no_mangle)]
pub extern "C" fn distances(kind: usize, x: Given<[f64; 3]>, pairs: Given<[usize; 4]>, mut out: Filled<f64>) {
    for (p, pair) in pairs.iter().enumerate() {
        out[p] = nearest(kind, &pair.map(|i| x[i]), dot).0.sqrt();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn pulls(
    x: Given<[f64; 3]>,
    pairs: Given<[usize; 4]>,
    faces: Given<[[f64; 3]; 3]>,
    size: Given<f64>,
    least: Given<f64>,
    comes: f64,
    mode: i32,
    mut value: Filled<f64>,
    mut force: Filled<f64>,
    mut stiffness: Filled<f64>,
) {
    for p in 0..pairs.len() {
        let [a, b, c] = faces[p];
        let at = [x[pairs[p][0]], a, b, c];
        let (square, which) = nearest(0, &at, paired);
        let d = square.sqrt();
        if mode < 0 {
            value[p] = d;
            continue;
        }
        let off = d - least[p];
        value[p] = 0.0;
        if off <= 0.0 {
            continue;
        }
        value[p] = size[p] * if off < comes { off * off / (2.0 * comes) } else { off - comes / 2.0 };
        let own = WAY[0][which];
        let mut w = way(&at, own[2]);
        let (trace, scale, flat) = match FORM[0][which] {
            1 => {
                let u = way(&at, own[0]);
                let m = paired(u, u);
                let along = paired(u, w) / m;
                for i in 0..3 {
                    w[i] -= along * u[i]
                }
                (1.0, -1.0 / m, u)
            }
            2 => {
                let flat = cross(way(&at, own[0]), way(&at, own[1]));
                let m = paired(flat, flat);
                let along = paired(w, flat) / m;
                w = flat.map(|v| along * v);
                (0.0, 1.0 / m, flat)
            }
            _ => (1.0, 0.0, [0.0; 3]),
        };
        let slope = size[p] * (off / comes).min(1.0) / d;
        for i in 0..3 {
            force[12 * p + i] = slope * w[i]
        }
        if mode == 0 {
            continue;
        }
        let rising = if off < comes { 1.0 } else { 0.0 };
        let radial = (size[p] * (rising / comes) - slope) / (d * d);
        for i in 0..3 {
            for j in 0..3 {
                stiffness[144 * p + 12 * i + j] =
                    radial * w[i] * w[j] + slope * (if i == j { trace } else { 0.0 } + scale * flat[i] * flat[j]);
            }
        }
    }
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
        let mut sum = ZERO;
        for group in corners.iter() {
            let [a, b, c]: [[Lane; 3]; 3] = from_fn(|k| from_fn(|i| Lane(group[3 * k + i]) - point[i]));
            let (la, lb, lc) = (product(a, a).sqrt(), product(b, b).sqrt(), product(c, c).sqrt());
            let n = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
            sum += angle(product(a, n), la * lb * lc + product(a, b) * lc + product(b, c) * la + product(c, a) * lb);
        }
        out[p] = sum.0.into_iter().fold(0.0, |s, v| s + v) / TAU;
    }
}

#[inline(always)]
fn beyond(kind: usize, x: &Four, limit: f64) -> bool {
    let (u, v, w) = if kind == 0 {
        (way(x, [2, 1]), way(x, [3, 1]), way(x, [0, 1]))
    } else {
        (way(x, [1, 0]), way(x, [3, 2]), way(x, [0, 2]))
    };
    let n = cross(u, v);
    let along = dot(w, n);
    let square = dot(n, n);
    along * along > square * limit * limit && square > 1e-12 * dot(u, u) * dot(v, v)
}

#[inline(always)]
fn relative(by: Four) -> Four {
    let mut mean = [0.0; 3];
    for point in &by {
        for k in 0..3 {
            mean[k] += point[k] / 4.0
        }
    }
    by.map(|p| difference(p, mean))
}

#[inline(always)]
fn clearance(pair: Pair, by: Four, squares: [f64; 4], rigid: &[i64], bow: &[f64]) -> f64 {
    if rigid[pair[0]] == 0 && rigid[pair[2]] == 0 {
        return 0.0;
    }
    let far = by.into_iter().map(|u| dot(u, u)).fold(0.0, f64::max);
    if far == 0.0 {
        return 0.0;
    }
    let off = squares.into_iter().fold(0.0, f64::max);
    let most = pair.iter().map(|&i| bow[i]).fold(0.0, f64::max);
    most * (2.0 * (off / far).sqrt()).min(1.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn advance(
    kind: usize,
    x: Given<[f64; 3]>,
    motion: Given<[f64; 3]>,
    pairs: Given<[usize; 4]>,
    apart: Given<f64>,
    rigid: Given<i64>,
    bow: Given<f64>,
    slack: f64,
    run: usize,
    mut out: Filled<f64>,
) {
    let mut least = 1.0;
    let mut next = run;
    for (p, pair) in pairs.iter().enumerate() {
        if p == next {
            least = 1.0;
            next += run;
        }
        let at = pair.map(|i| x[i]);
        let raw = pair.map(|i| motion[i]);
        let by = relative(raw);
        let squares = by.map(|v| dot(v, v));
        let gap = if !bow.is_empty() {
            clearance(*pair, raw, squares, &rigid, &bow)
        } else if apart.is_empty() {
            0.0
        } else {
            apart[p]
        };
        let speed = (2.0 * (squares[0] + squares[1] + squares[2] + squares[3])).sqrt();
        out[p] = 1.0;
        if slack < 1.0 && beyond(kind, &at, gap + 1e-10 + speed / (1.0 - slack)) {
            continue;
        }
        let [a, b, c, d] = squares.map(f64::sqrt);
        let fast = if kind == 0 { a + b.max(c.max(d)) } else { a.max(b) + c.max(d) };
        let mut left = nearest(kind, &at, dot).0.sqrt() - gap;
        let keep = slack * left;
        if left <= 0.0 {
            out[p] = 0.0;
            least = 0.0;
            continue;
        }
        if fast <= (1.0 - slack) * left {
            continue;
        }
        let mut step = (1.0 - slack) * left / fast;
        let mut t = 0.0;
        for _ in 0..10002 {
            let next = from_fn(|i| from_fn(|j| at[i][j] + (t + step) * by[i][j]));
            left = nearest(kind, &next, dot).0.sqrt() - gap;
            if left < keep && t > 0.0 {
                break;
            }
            t += step;
            if t >= least {
                t = least;
                break;
            }
            step = 0.9 * left / fast;
            if step < 1e-7 {
                break;
            }
        }
        out[p] = t;
        if t < least {
            least = t
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn leeway(
    motion: Given<[f64; 3]>,
    pairs: Given<[usize; 4]>,
    rigid: Given<i64>,
    bow: Given<f64>,
    mut out: Filled<f64>,
) {
    for (p, pair) in pairs.iter().enumerate() {
        let by = pair.map(|i| motion[i]);
        out[p] = clearance(*pair, by, relative(by).map(|u| dot(u, u)), &rigid, &bow);
    }
}

#[inline(always)]
fn close(kind: usize, [a, b, c, d]: &Four, far: f64) -> bool {
    let mut out = false;
    for i in 0..3 {
        let (l, h) = (lower(c[i], d[i]), higher(c[i], d[i]));
        let (low, high, l, h) = if kind == 0 {
            (a[i], a[i], lower(b[i], l), higher(b[i], h))
        } else {
            (lower(a[i], b[i]), higher(a[i], b[i]), l, h)
        };
        out |= (l - high >= far) | (low - h >= far);
    }
    !out
}

#[inline(always)]
fn least(reach: &[f64], [a, b, c, d]: Pair) -> f64 {
    lower(lower(reach[a], reach[b]), lower(reach[c], reach[d]))
}

fn divided(kind: usize, at: &Four, which: usize, threshold: f64) -> bool {
    let own = WAY[kind][which];
    let w = way(at, own[2]);
    let n = match FORM[kind][which] {
        0 => w,
        1 => {
            let u = way(at, own[0]);
            cross(cross(u, w), u)
        }
        _ => cross(way(at, own[0]), way(at, own[1])),
    };
    let (mut lo, mut l) = (dot(n, at[0]), dot(n, at[3]));
    let (mut hi, mut h) = (lo, l);
    for &p in &at[1..kind + 1] {
        let d = dot(n, p);
        lo = lower(d, lo);
        hi = higher(d, hi);
    }
    for &p in &at[kind + 1..3] {
        let d = dot(n, p);
        l = lower(d, l);
        h = higher(d, h);
    }
    let pad = 1e-12 * (lo.abs() + hi.abs() + l.abs() + h.abs());
    higher(l - hi, lo - h) > threshold * dot(n, n).sqrt() + pad
}

#[unsafe(no_mangle)]
pub extern "C" fn possible(
    kind: usize,
    x: Given<[f64; 3]>,
    pairs: Given<[usize; 4]>,
    reach: Given<f64>,
    extra: f64,
    mut out: Filled<usize>,
) -> usize {
    let mut count = 0;
    for (i, &pair) in pairs.iter().enumerate() {
        let far = least(&reach, pair) + extra;
        let at = pair.map(|j| x[j]);
        if !close(kind, &at, far) {
            continue;
        }
        let (square, which) = nearest(kind, &at, dot);
        if square > far * far && divided(kind, &at, which, far) {
            continue;
        }
        out[count] = i;
        count += 1;
    }
    count
}

struct Derivatives {
    g: [f64; 9],
    h: Matrix,
}

const ZERO_D: Derivatives = Derivatives { g: [0.0; 9], h: [[0.0; 9]; 9] };

#[inline(always)]
fn unit(i: usize, j: usize) -> f64 {
    if i == j { 1.0 } else { 0.0 }
}

fn spread<const FULL: bool>(u: Point, v: Point) -> (f64, Derivatives) {
    let (uu, vv, uv) = (dot(u, u), dot(v, v), dot(u, v));
    let mut d = ZERO_D;
    for i in 0..3 {
        d.g[i] = 2.0 * (vv * u[i] - uv * v[i]);
        d.g[3 + i] = 2.0 * (uu * v[i] - uv * u[i]);
        if FULL {
            for j in 0..3 {
                d.h[i][j] = 2.0 * (vv * unit(i, j) - v[i] * v[j]);
                d.h[3 + i][3 + j] = 2.0 * (uu * unit(i, j) - u[i] * u[j]);
                d.h[i][3 + j] = 4.0 * u[i] * v[j] - 2.0 * v[i] * u[j] - 2.0 * uv * unit(i, j);
                d.h[3 + j][i] = d.h[i][3 + j];
            }
        }
    }
    let n = cross(u, v);
    (dot(n, n), d)
}

fn squared<const FULL: bool>(form: usize, [u, v, w]: [Point; 3]) -> Derivatives {
    let mut d = ZERO_D;
    if form == 0 {
        for i in 0..3 {
            d.g[6 + i] = 2.0 * w[i];
            if FULL {
                d.h[6 + i][6 + i] = 2.0
            }
        }
        return d;
    }
    if form == 1 {
        let m = dot(u, u);
        let p = dot(u, w) / m;
        for i in 0..3 {
            d.g[6 + i] = 2.0 * (w[i] - p * u[i]);
            d.g[i] = 2.0 * p * (p * u[i] - w[i]);
            if FULL {
                for j in 0..3 {
                    d.h[6 + i][6 + j] = 2.0 * unit(i, j) - 2.0 / m * u[i] * u[j];
                    d.h[6 + i][j] = -2.0 * (u[i] * (w[j] - 2.0 * p * u[j]) / m + p * unit(i, j));
                    d.h[j][6 + i] = d.h[6 + i][j];
                    d.h[i][j] =
                        (-2.0 * w[i] * w[j] + 4.0 * p * (w[i] * u[j] + u[i] * w[j]) - 8.0 * p * p * u[i] * u[j]) / m
                            + 2.0 * p * p * unit(i, j);
                }
            }
        }
        return d;
    }
    let n = cross(u, v);
    let deriv = [cross(v, w), cross(w, u), n];
    let ds = deriv.as_flattened();
    let (m, by) = spread::<FULL>(u, v);
    let dm = by.g;
    let p = dot(w, n) / m;
    for i in 0..9 {
        d.g[i] = 2.0 * p * ds[i] - p * p * dm[i]
    }
    if FULL {
        for i in 0..9 {
            for j in 0..9 {
                d.h[i][j] = 2.0 / m * (ds[i] * ds[j] - p * (ds[i] * dm[j] + dm[i] * ds[j]) + p * p * dm[i] * dm[j])
                    - p * p * by.h[i][j];
            }
        }
        for (b, [x, y, z]) in [w, u, v].into_iter().enumerate() {
            let at = [[0.0, z, -y], [-z, 0.0, x], [y, -x, 0.0]];
            for i in 0..3 {
                for j in 0..3 {
                    let (r, c) = (3 * b + i, 3 * ((b + 1) % 3) + j);
                    let a = 2.0 * p * at[i][j];
                    d.h[r][c] += a;
                    d.h[c][r] += a;
                }
            }
        }
    }
    d
}

fn carry<const FULL: bool>(own: &[[usize; 2]], d: &Derivatives) -> Derivatives {
    let mut out = ZERO_D;
    for (a, row) in own.iter().enumerate() {
        for (p, &i) in row.iter().enumerate() {
            if i == 0 || row[0] == row[1] {
                continue;
            }
            let sign = if p == 0 { 1.0 } else { -1.0 };
            let r = 3 * (i - 1);
            for k in 0..3 {
                out.g[r + k] += sign * d.g[3 * a + k]
            }
            if !FULL {
                continue;
            }
            for (b, column) in own.iter().enumerate() {
                for (q, &j) in column.iter().enumerate() {
                    if j == 0 || column[0] == column[1] {
                        continue;
                    }
                    let by = if q == 0 { sign } else { -sign };
                    let c = 3 * (j - 1);
                    for k in 0..3 {
                        for l in 0..3 {
                            out.h[r + k][c + l] += by * d.h[3 * a + k][3 * b + l]
                        }
                    }
                }
            }
        }
    }
    out
}

fn put(out: &mut Stiffness, k: &Matrix) {
    for i in 0..9 {
        out[i + 3][3..].copy_from_slice(&k[i]);
        for j in 0..3 {
            out[i + 3][j] = -(k[i][j] + k[i][3 + j] + k[i][6 + j]);
            out[j][i + 3] = out[i + 3][j];
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = -(out[i][3 + j] + out[i][6 + j] + out[i][9 + j])
        }
    }
}

fn positives(matrices: &mut [Matrix]) {
    let mut a: Tangent =
        from_fn(|i| from_fn(|j| Lane(from_fn(|k| matrices[if k < matrices.len() { k } else { 0 }][i][j]))));
    let good = definite(&a);
    if good.0.iter().all(|v| *v) {
        return;
    }
    project(&mut a, good);
    for (k, m) in matrices.iter_mut().enumerate() {
        if good.0[k] {
            continue;
        }
        for i in 0..9 {
            for j in 0..9 {
                m[i][j] = a[i][j].0[k]
            }
        }
    }
}

struct Contact {
    at: Four,
    which: usize,
    square: f64,
    reach: f64,
    kind: usize,
}

impl Contact {
    fn press<const FULL: bool>(&self, weight: f64, parallel: f64, force: &mut [f64; 12], matrix: &mut Matrix) -> f64 {
        let Self { at, which, square, reach, kind } = *self;
        let d = square.sqrt();
        let z = d / reach;
        if z >= 1.0 {
            return 0.0;
        }
        if !(square > 0.0) {
            return f64::INFINITY;
        }
        let (l, o) = (z.ln(), 1.0 - z);
        let barrier = -o * o * l * weight;
        let first = weight * (2.0 * o * l - o * o / z);
        let second = weight * (-2.0 * l + 4.0 * o / z + o * o / (z * z));
        let b1 = first / (2.0 * reach * d);
        let b2 = (second / reach - first / d) / (4.0 * reach * square);
        let (mut part, mut part1, mut part2) = (1.0, 0.0, 0.0);
        let mut m = ZERO_D;
        if kind == 1 {
            let [u, v] = EDGES.map(|e| way(&at, e));
            let (c, by) = spread::<FULL>(u, v);
            if c < parallel {
                let q = c / parallel;
                part = q * (2.0 - q);
                part1 = 2.0 * (1.0 - q) / parallel;
                part2 = -2.0 / (parallel * parallel);
                if part1 != 0.0 || part2 != 0.0 {
                    m = carry::<FULL>(&EDGES, &by)
                }
            }
        }
        let own = WAY[kind][which];
        let by = squared::<FULL>(FORM[kind][which], own.map(|p| way(&at, p)));
        let mut k = carry::<FULL>(&own, &by);
        let g = k.g;
        if FULL {
            for i in 0..9 {
                for j in 0..9 {
                    matrix[i][j] = part * (b2 * g[i] * g[j] + b1 * k.h[i][j])
                        + part2 * barrier * m.g[i] * m.g[j]
                        + part1 * (barrier * m.h[i][j] + b1 * (m.g[i] * g[j] + g[i] * m.g[j]));
                }
            }
        }
        for i in 0..9 {
            k.g[i] = part * b1 * g[i] + part1 * barrier * m.g[i]
        }
        for i in 0..3 {
            force[i] = -(k.g[i] + k.g[3 + i] + k.g[6 + i])
        }
        force[3..].copy_from_slice(&k.g);
        part * barrier
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn press(
    kind: usize,
    x: Given<[f64; 3]>,
    pairs: Given<[usize; 4]>,
    reach: Given<f64>,
    weight: Given<f64>,
    below: Given<f64>,
    mode: i32,
    mut energy: Filled<f64>,
    mut force: Filled<[f64; 12]>,
    mut stiffness: Filled<[[f64; 12]; 12]>,
) {
    for (i, pair) in pairs.iter().enumerate() {
        let at = pair.map(|j| x[j]);
        let (square, which) = nearest(kind, &at, dot);
        let c = Contact { at, which, square, reach: reach[i], kind };
        let mut matrix = [[0.0; 9]; 9];
        if mode == 0 {
            energy[i] = c.press::<false>(weight[i], below[i], &mut force[i], &mut matrix);
        } else {
            energy[i] = c.press::<true>(weight[i], below[i], &mut force[i], &mut matrix);
            if mode == 2 {
                positives(std::slice::from_mut(&mut matrix))
            }
            put(&mut stiffness[i], &matrix);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn contacts(
    x: Given<[f64; 3]>,
    faces: Given<[usize; 4]>,
    edges: Given<[usize; 4]>,
    of: Given<[usize; 2]>,
    reach: Given<f64>,
    area: Given<f64>,
    edge_area: Given<f64>,
    length: Given<f64>,
    size: f64,
    flat: f64,
    stiffness: bool,
    mut chosen: Filled<usize>,
    mut energy: Filled<f64>,
    mut force: Filled<[f64; 12]>,
    mut soft: Filled<[[f64; 12]; 12]>,
    mut exact: Filled<[[f64; 12]; 12]>,
) -> i64 {
    let mut total = 0;
    let mut active = Vec::new();
    if active.try_reserve_exact(chosen.len().min(faces.len() + edges.len())).is_err() {
        return -1;
    }
    for (kind, pairs) in [&faces[..], &edges[..]].into_iter().enumerate() {
        for (i, &pair) in pairs.iter().enumerate() {
            let at = pair.map(|j| x[j]);
            let reach = least(&reach, pair);
            if !close(kind, &at, reach) {
                continue;
            }
            let (square, which) = nearest(kind, &at, dot);
            if square.sqrt() < reach {
                if total < chosen.len() {
                    chosen[total] = i + kind * faces.len();
                    active.push(Contact { at, which, square, reach, kind });
                }
                total += 1;
            }
        }
    }
    if total > chosen.len() {
        return total as i64;
    }
    for (group, chunk) in active.chunks(WIDTH).enumerate() {
        let start = group * WIDTH;
        let mut matrices = [[[0.0; 9]; 9]; WIDTH];
        for (k, c) in chunk.iter().enumerate() {
            let p = start + k;
            let n = chosen[p];
            let (weight, below) = if c.kind == 0 {
                (size * (area[faces[n][0]] / 2.0) * c.reach, 0.0)
            } else {
                let [a, b] = of[n - faces.len()];
                let product = length[a] * length[b];
                (size * ((edge_area[a] + edge_area[b]) / 4.0) * c.reach, flat * (product * product))
            };
            if stiffness {
                energy[p] = c.press::<true>(weight, below, &mut force[p], &mut matrices[k]);
                put(&mut exact[p], &matrices[k]);
            } else {
                energy[p] = c.press::<false>(weight, below, &mut force[p], &mut matrices[k]);
            }
        }
        if stiffness {
            positives(&mut matrices[..chunk.len()]);
            for k in 0..chunk.len() {
                put(&mut soft[start + k], &matrices[k])
            }
        }
    }
    total as i64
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
