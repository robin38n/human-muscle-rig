mod handed;

use handed::{Filled, Given};
use std::array::from_fn;

#[unsafe(no_mangle)]
pub extern "C" fn folded(
    points: Given<[f64; 3]>,
    corners: Given<usize>,
    normal: Given<f64>,
    area: Given<f64>,
    counted: Given<bool>,
    joint: Given<usize>,
    cell: Given<usize>,
    turns: Given<[[f64; 3]; 3]>,
    least: f64,
    most: f64,
    held: Given<i64>,
    mut distorted: Filled<bool>,
    mut flipped: Filled<bool>,
    mut volume: Filled<f64>,
) {
    let (points, faces) = (&*points, area.len());
    let corners: [&[usize]; 3] = from_fn(|k| &corners[k * faces..][..faces]);
    let normal: [&[f64]; 3] = from_fn(|k| &normal[k * faces..][..faces]);
    let (area, counted, joint, cell) = (&area[..faces], &counted[..faces], &joint[..faces], &cell[..faces]);
    let (distorted, flipped) = (&mut distorted[..faces], &mut flipped[..faces]);
    let mut middle = vec![[0.0; 3]; held.len()];
    volume.fill(0.0);
    for n in 0..faces {
        let [a, b, c] = corners.map(|corner| &points[corner[n]]);
        let middle = &mut middle[cell[n]];
        *middle = from_fn(|k| middle[k] + (a[k] + b[k] + c[k]));
    }
    for (middle, held) in middle.iter_mut().zip(held.iter()) {
        *middle = middle.map(|middle| middle / *held as f64);
    }
    for n in 0..faces {
        let ([a, b, c], m) = (corners.map(|corner| &points[corner[n]]), &middle[cell[n]]);
        let (p, q): ([f64; 3], [f64; 3]) = (from_fn(|k| b[k] - a[k]), from_fn(|k| c[k] - a[k]));
        let (x, y, z) = (p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]);
        let ratio = (x * x + y * y + z * z).sqrt() / 2.0 / area[n];
        distorted[n] = counted[n] & ((ratio < least) | (ratio > most));
        let [u, v, w] = normal.map(|normal| normal[n]);
        let turned = turns[joint[n]].map(|turn| turn[0] * u + turn[1] * v + turn[2] * w);
        flipped[n] = counted[n] & (turned[0] * x + turned[1] * y + turned[2] * z < 0.0);
        volume[cell[n]] += (a[0] - m[0]) * x + (a[1] - m[1]) * y + (a[2] - m[2]) * z;
    }
}
