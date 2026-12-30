mod handed;

use handed::{Filled, Given};
use std::array::from_fn;

type Point = [f64; 3];
type Matrix = [Point; 3];

#[inline(always)]
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn cross(a: Point, b: Point) -> Point {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
fn edges(x: &[Point], [a, b, c, d]: [usize; 4]) -> Matrix {
    [b, c, d].map(|v| from_fn(|k| x[v][k] - x[a][k]))
}

#[inline(always)]
fn gradient(x: &[Point], nodes: [usize; 4], inverse: Matrix) -> Matrix {
    let [u, v, w] = edges(x, nodes);
    from_fn(|i| from_fn(|j| u[i] * inverse[0][j] + v[i] * inverse[1][j] + w[i] * inverse[2][j]))
}

#[unsafe(no_mangle)]
pub extern "C" fn contained(
    count: usize,
    corners: Given<[usize; 8]>,
    tets: Given<[usize; 4]>,
    which: Given<i64>,
    x: Given<[f64; 3]>,
    share: Given<[f64; 6]>,
    size: usize,
    mut total: Filled<f64>,
    mut slope: Filled<f64>,
    stiffness: i32,
) {
    for c in 0..count {
        if which[c] < 0 {
            continue;
        }
        let m = which[c] as usize;
        for t in 0..6 {
            let v = share[c][t];
            if v == 0.0 {
                continue;
            }
            let nodes = tets[t].map(|k| corners[c][k]);
            let edge = edges(&x, nodes);
            let mut normal = cross(edge[1], edge[2]);
            total[m] += v * dot(normal, edge[0]);
            if stiffness == 0 {
                continue;
            }
            let g = &mut slope[3 * m * size..][..3 * size];
            for i in 0..3 {
                if i != 0 {
                    normal = cross(edge[(i + 1) % 3], edge[(i + 2) % 3])
                }
                for j in 0..3 {
                    let component = normal[j] * v;
                    g[3 * nodes[i + 1] + j] += component;
                    g[3 * nodes[0] + j] -= component;
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn straying(
    x: Given<[f64; 3]>,
    corners: Given<[usize; 8]>,
    tets: Given<[usize; 4]>,
    inverse: Given<[[[f64; 3]; 3]; 6]>,
    volume: Given<[f64; 6]>,
    firm: Given<f64>,
    bulk: Given<f64>,
    spare: f64,
    toe: f64,
    flat: f64,
    count: usize,
    mut out: Filled<[f64; 6]>,
) {
    for c in 0..count {
        for t in 0..6 {
            out[c][t] = 0.0;
            if volume[c][t] <= 0.0 {
                continue;
            }
            let nodes = tets[t].map(|k| corners[c][k]);
            let [a, b, d] = gradient(&x, nodes, inverse[c][t]);
            let j = dot(a, cross(b, d));
            let over = (j - 1.0).abs() - spare;
            let mut cost = 0.0;
            if over > 0.0 {
                cost = firm[c]
                    * if over < toe {
                        over * over * over / (6.0 * toe)
                    } else {
                        over * over / 2.0 - toe * over / 2.0 + toe * toe / 6.0
                    };
            }
            if j < flat {
                let z = j.max(1e-6) / flat;
                cost -= bulk[c] * (1.0 - z) * (1.0 - z) * z.ln();
            }
            out[c][t] = cost * volume[c][t];
        }
    }
}

#[inline(always)]
fn terms(a: Matrix, b: Matrix) -> (f64, f64) {
    let mut along = 0.0;
    let mut end = 0.0;
    for i in 0..3 {
        let cof = cross(a[(i + 1) % 3], a[(i + 2) % 3]);
        if i == 0 {
            end = dot(a[0], cof)
        }
        for j in 0..3 {
            along += cof[j] * b[i][j]
        }
    }
    (end, along)
}

#[unsafe(no_mangle)]
pub extern "C" fn keeps(
    x: Given<[f64; 3]>,
    movement: Given<[f64; 3]>,
    corners: Given<[usize; 8]>,
    tets: Given<[usize; 4]>,
    inverse: Given<[[[f64; 3]; 3]; 6]>,
    volume: Given<[f64; 6]>,
    keep: f64,
    from: usize,
    to: usize,
) -> f64 {
    let mut least = 1.0f64;
    for c in from..to {
        for t in 0..6 {
            if volume[c][t] <= 0.0 {
                continue;
            }
            let nodes = tets[t].map(|k| corners[c][k]);
            let a = gradient(&x, nodes, inverse[c][t]);
            let b = gradient(&movement, nodes, inverse[c][t]);
            let (c0, c1) = terms(a, b);
            let (c3, c2) = terms(b, a);
            let slope = c1.abs() + 2.0 * c2.abs() + 3.0 * c3.abs();
            if (1.0 - keep) * c0 >= slope {
                continue;
            }
            let mut at = 0.0;
            for _ in 0..60 {
                let left = c0 * (1.0 - keep) + at * (c1 + at * (c2 + at * c3));
                let ahead = (at + left.max(0.0) / slope).min(1.0);
                let gain = ahead - at;
                at = ahead;
                if ahead >= 1.0 || gain <= 1e-6 * ahead {
                    break;
                }
            }
            least = least.min(at);
        }
    }
    least
}

#[unsafe(no_mangle)]
pub extern "C" fn pushes(a: Given<f64>, b: Given<f64>, mut f: Filled<f64>, count: usize, rounds: usize, tight: f64) {
    for _ in 0..rounds {
        let mut most = 0.0f64;
        for k in 0..count {
            let row = &a[k * count..][..count];
            let mut left = b[k];
            for j in 0..count {
                left -= row[j] * f[j]
            }
            let now = (f[k] + left / row[k]).max(0.0);
            most = most.max((now - f[k]).abs() * row[k]);
            f[k] = now;
        }
        if most < tight {
            break;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nearby(
    member: Given<i32>,
    shape: &[i64; 3],
    offsets: Given<[i64; 3]>,
    length: usize,
    near: Given<[i64; 3]>,
    count: usize,
    mut out: Filled<[i64; 3]>,
) -> bool {
    'points: for p in 0..count {
        for offset in &offsets[..length] {
            let q: [i64; 3] = from_fn(|k| near[p][k] + offset[k]);
            if (0..3).any(|k| q[k] < 0 || q[k] >= shape[k]) {
                continue;
            }
            if member[((q[0] * shape[1] + q[1]) * shape[2] + q[2]) as usize] >= 0 {
                out[p] = q;
                continue 'points;
            }
        }
        return false;
    }
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn pressure_turns(
    x: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    count: usize,
    middle: &[f64; 3],
    push: f64,
    mut h: Filled<[[f64; 9]; 9]>,
) {
    for f in 0..count {
        for i in 0..3 {
            let j = (i + 1) % 3;
            let v = x[faces[f][(i + 2) % 3]];
            for a in 0..3 {
                let (b, c) = ((a + 1) % 3, (a + 2) % 3);
                let z = push * ((v[c] - middle[c]) / 6.0);
                h[f][3 * i + a][3 * j + b] = z;
                h[f][3 * i + b][3 * j + a] = -z;
                h[f][3 * j + a][3 * i + b] = -z;
                h[f][3 * j + b][3 * i + a] = z;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn enclosed(
    x: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    count: usize,
    middle: &[f64; 3],
    mut slope: Filled<[f64; 3]>,
) -> f64 {
    let mut volume = 0.0;
    for face in &faces[..count] {
        let v: Matrix = face.map(|i| from_fn(|k| x[i][k] - middle[k]));
        for k in 0..3 {
            let g = cross(v[(k + 1) % 3], v[(k + 2) % 3]);
            if k == 0 {
                volume += dot(v[0], g) / 6.0
            }
            for i in 0..3 {
                slope[face[k]][i] += g[i] / 6.0
            }
        }
    }
    volume
}
