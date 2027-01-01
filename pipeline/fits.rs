mod algebra;
mod handed;

use algebra::{Singular, symmetric, turn_onto};
use handed::{Filled, Given};

#[unsafe(no_mangle)]
pub extern "C" fn principal(columns: Given<f64>, mut ways: Filled<[f64; 3]>) {
    let mut parts = Singular::default();
    parts.of(&columns, columns.len() / 3);
    for (k, way) in ways.iter_mut().enumerate() {
        way.copy_from_slice(parts.way(k));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn least(columns: Given<f64>, right: Given<f64>, cut: f64, mut out: Filled<f64>) {
    let mut parts = Singular::default();
    parts.of(&columns, right.len());
    parts.least(&right, cut, &mut out);
}

#[unsafe(no_mangle)]
pub extern "C" fn ways_of_symmetric(
    matrices: Given<[[f64; 3]; 3]>,
    mut values: Filled<[f64; 3]>,
    mut ways: Filled<[[f64; 3]; 3]>,
) {
    for ((matrix, values), ways) in matrices.iter().zip(values.iter_mut()).zip(ways.iter_mut()) {
        let found = symmetric(*matrix);
        (*values, *ways) = (found.values, found.ways);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn turned(from_by_to: Given<[f64; 3]>, mut out: Filled<[f64; 3]>) {
    let [x, y, z, w] = turn_onto(&[from_by_to[0], from_by_to[1], from_by_to[2]]);
    let rows = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ];
    out.copy_from_slice(&rows);
}

#[unsafe(no_mangle)]
pub extern "C" fn circle_axis(
    points: Given<[f64; 2]>,
    section: Given<usize>,
    scale: f64,
    mut centre: Filled<f64>,
    mut radius: Filled<f64>,
) -> bool {
    let mut along = vec![[0.0; 4]; radius.len()];
    for _ in 0..256 {
        along.fill([0.0; 4]);
        let (mut a, mut b, mut c, mut x, mut y) = (0., 0., 0., 0., 0.);
        for (&[u, v], &i) in points.iter().zip(section.iter()) {
            let (u, v) = (u - centre[0], v - centre[1]);
            let length = (u * u + v * v).sqrt();
            if length == 0. {
                return false;
            }
            let (u, v, r) = (u / length, v / length, length - radius[i]);
            let w = scale / (scale * scale + r * r).sqrt();
            let [du, dv, dr, dw] = &mut along[i];
            *du += w * u;
            *dv += w * v;
            *dr += w * r;
            *dw += w;
            a += w * u * u;
            b += w * v * u;
            c += w * v * v;
            x += w * u * r;
            y += w * v * r;
        }
        for &[u, v, r, w] in &along {
            if w == 0. {
                return false;
            }
            a -= u * u / w;
            b -= u * v / w;
            c -= v * v / w;
            x -= u * r / w;
            y -= v * r / w;
        }
        let det = a * c - b * b;
        if det <= f64::EPSILON * (a + c).powi(2) {
            return false;
        }
        let (dx, dy) = ((c * x - b * y) / det, (a * y - b * x) / det);
        centre[0] += dx;
        centre[1] += dy;
        let mut moved = dx.abs().max(dy.abs());
        for (size, &[u, v, r, w]) in radius.iter_mut().zip(&along) {
            let dr = (r - u * dx - v * dy) / w;
            *size += dr;
            moved = moved.max(dr.abs());
        }
        if moved < 1e-12 {
            return true;
        }
    }
    false
}
