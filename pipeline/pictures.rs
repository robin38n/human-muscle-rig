mod algebra;
mod crossings;
mod handed;
mod shapes;

use algebra::{cholesky, solve};
use crossings::{EVERYWHERE, Points};
use handed::{Filled, Given, higher, lower};
use std::array::from_fn;

type Point = [f64; 3];
type Face = [usize; 3];

const SHORTEST: f64 = 1e-12;

fn minus(a: &Point, b: &Point) -> Point {
    from_fn(|k| a[k] - b[k])
}

fn dot(a: &Point, b: &Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: &Point, b: &Point) -> Point {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(v: Point) -> Point {
    let long = higher(dot(&v, &v).sqrt(), SHORTEST);
    v.map(|x| x / long)
}

#[unsafe(no_mangle)]
pub extern "C" fn angle_normals(points: Given<[f64; 3]>, faces: Given<[usize; 3]>, mut out: Filled<[f64; 3]>) {
    let turned: Vec<Point> = faces
        .iter()
        .map(|&[a, b, c]| unit(cross(&minus(&points[b], &points[a]), &minus(&points[c], &points[a]))))
        .collect();
    out.fill([0.0; 3]);
    for k in 0..3 {
        for (face, turned) in faces.iter().zip(&turned) {
            let at = &points[face[k]];
            let [a, b] = [1, 2].map(|n| unit(minus(&points[face[(k + n) % 3]], at)));
            let angle = dot(&a, &b).clamp(-1.0, 1.0).acos();
            out[face[k]].iter_mut().zip(turned).for_each(|(out, turned)| *out += turned * angle);
        }
    }
    out.iter_mut().for_each(|out| *out = unit(*out));
}

fn across(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[unsafe(no_mangle)]
pub extern "C" fn between_corners(
    places: Given<[f64; 2]>,
    faces: Given<[usize; 3]>,
    shown: Given<usize>,
    lines: Given<[f64; 2]>,
    normals: Given<[f64; 3]>,
    mut out: Filled<[f64; 3]>,
) {
    for ((&face, line), out) in shown.iter().zip(lines.iter()).zip(out.iter_mut()) {
        let face = &faces[face];
        let [first, second, third] = face.map(|corner| places[corner]);
        let from_first = |to: [f64; 2]| [to[0] - first[0], to[1] - first[1]];
        let (a, b, p) = (from_first(second), from_first(third), from_first(*line));
        let whole = across(a, b);
        let (s, t) = (across(p, b) / whole, across(a, p) / whole);
        let shares = [1.0 - s - t, s, t].map(|share| share.clamp(0.0, 1.0));
        let [x, y, z] = face.map(|corner| normals[corner]);
        *out = unit(from_fn(|k| shares[0] * x[k] + shares[1] * y[k] + shares[2] * z[k]));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn side_lengths(points: Given<[f64; 3]>, faces: Given<[usize; 3]>, mut out: Filled<f64>) {
    for k in 0..3 {
        for (face, out) in faces.iter().zip(&mut out[k * faces.len()..]) {
            let apart = minus(&points[face[k]], &points[face[(k + 1) % 3]]);
            *out = dot(&apart, &apart).sqrt();
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn reaching(
    points: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    low: &[f64; 3],
    high: &[f64; 3],
    wanted: Given<bool>,
    mut out: Filled<usize>,
) -> usize {
    let held: Vec<u8> = points
        .iter()
        .map(|p| (0..3).fold(0, |held, k| held | u8::from(p[k] >= low[k]) << k | u8::from(p[k] <= high[k]) << (k + 3)))
        .collect();
    let mut many = 0;
    for (n, (face, &wanted)) in faces.iter().zip(wanted.iter()).enumerate() {
        let [a, b, c] = face.map(|corner| held[corner]);
        out[many] = n;
        many += usize::from(wanted & ((a | b | c) == 63));
    }
    many
}

#[unsafe(no_mangle)]
pub extern "C" fn windowed(
    across: Given<f64>,
    faces: Given<[usize; 3]>,
    some: Given<usize>,
    size: usize,
    mut out: Filled<i64>,
) {
    let chosen: Vec<Face> = some.iter().map(|&face| faces[face]).collect();
    let (bits, last) = (usize::BITS - some.len().saturating_sub(1).leading_zeros(), size as i32 - 1);
    let every = |_, _| true;
    Points::of(&across).each(&chosen, [last, last, 0, 0], true, every, |crossing| {
        let key = ((crossing.depth * 2 + i64::from(crossing.behind)) << bits) + crossing.face as i64;
        let out = &mut out[crossing.i as usize * size + crossing.j as usize];
        *out = key.min(*out);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn layered(
    across: Given<f64>,
    faces: Given<[usize; 3]>,
    marked: Given<bool>,
    first: &[i64; 2],
    wide: usize,
    mut nearest: Filled<i64>,
    mut of_the_marked: Filled<i64>,
    mut extent: Filled<i64>,
) {
    let bits = usize::BITS - faces.len().leading_zeros();
    let mut reach = [i64::MAX, i64::MAX, i64::MIN, i64::MAX, i64::MIN];
    let every = |_, _| true;
    Points::of(&across).each(&faces, EVERYWHERE, true, every, |crossing| {
        let (i, j) = (i64::from(crossing.i), i64::from(crossing.j));
        reach = [reach[0].min(crossing.depth), reach[1].min(i), reach[2].max(i), reach[3].min(j), reach[4].max(j)];
        let line = ((i - first[0]) * wide as i64 + j - first[1]) as usize;
        nearest[line] = ((crossing.depth << bits) + crossing.face as i64).min(nearest[line]);
        if marked[crossing.face] {
            of_the_marked[line] = crossing.depth.min(of_the_marked[line]);
        }
    });
    extent.copy_from_slice(&reach);
}

#[unsafe(no_mangle)]
pub extern "C" fn correlated(image: Given<f64>, rows: usize, wide: usize, share: Given<f64>, mut out: Filled<f64>) {
    let reach = share.len() / 2;
    out.fill(0.0);
    for (i, out) in out.chunks_exact_mut(wide.max(1)).enumerate() {
        for k in i.saturating_sub(reach)..rows.min(i + reach + 1) {
            let much = share[k + reach - i];
            out.iter_mut().zip(&image[k * wide..][..wide]).for_each(|(out, x)| *out += much * x);
        }
    }
}

const TERMS: [(usize, usize); 6] = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)];
const POWERS: usize = 5;
const HELD: usize = 3;

#[unsafe(no_mangle)]
pub extern "C" fn local_forms(
    there: Given<f64>,
    held: Given<f64>,
    shape: &[usize; 2],
    weights: Given<f64>,
    spots: Given<[usize; 2]>,
    ridge: f64,
    mut out: Filled<[f64; 6]>,
) -> bool {
    let [rows, wide] = *shape;
    let size = weights.len() / POWERS;
    let reach = size / 2;
    let power = |p: usize| &weights[p * size..][..size];
    let mut down = vec![[0.0; POWERS + HELD]; rows * wide];
    for (i, down) in down.chunks_exact_mut(wide.max(1)).enumerate() {
        for k in i.saturating_sub(reach)..rows.min(i + reach + 1) {
            let much: [f64; POWERS + HELD] = from_fn(|c| weights[(c % POWERS) * size + k + reach - i]);
            let beside = down.iter_mut().zip(&there[k * wide..]).zip(&held[k * wide..]);
            for ((down, &there), &held) in beside.filter(|((_, there), _)| **there != 0.0) {
                let value: [f64; POWERS + HELD] = from_fn(|c| if c < POWERS { there } else { held });
                down.iter_mut().zip(&much).zip(&value).for_each(|((down, much), value)| *down += much * value);
            }
        }
    }
    for (&[i, j], out) in spots.iter().zip(out.iter_mut()) {
        let begin = j.saturating_sub(reach);
        let line = &down[i * wide..][begin..wide.min(j + reach + 1)];
        let mut along = [[0.0; POWERS + HELD]; POWERS];
        for (q, along) in along.iter_mut().enumerate() {
            for (much, down) in power(q)[begin + reach - j..].iter().zip(line) {
                *along = from_fn(|c| along[c] + much * down[c]);
            }
        }
        let mut a = [0.0; 36];
        for (row, (i, j)) in a.chunks_exact_mut(6).zip(TERMS) {
            row.iter_mut().zip(TERMS).for_each(|(a, (p, q))| *a = along[j + q][i + p]);
        }
        let added = ridge * a[0];
        (0..6).for_each(|k| a[7 * k] += added);
        *out = TERMS.map(|(p, q)| along[q][POWERS + p]);
        if !cholesky(&mut a, 6) {
            return false;
        }
        solve(&a, out);
    }
    true
}

const BESIDE: [[isize; 2]; 4] = [[-1, 0], [0, 1], [1, 0], [0, -1]];

#[unsafe(no_mangle)]
pub extern "C" fn outline(mask: Given<bool>, wide: usize, mut out: Filled<[f64; 2]>) -> usize {
    let rows = mask.len() / wide.max(1);
    let filled = |i: isize, j: isize| {
        i >= 0 && j >= 0 && (i as usize) < rows && (j as usize) < wide && mask[i as usize * wide + j as usize]
    };
    let mut seen = vec![0u8; mask.len()];
    let (mut ring, mut longest) = (Vec::new(), Vec::new());
    for start in 0..mask.len() {
        let (mut i, mut j) = ((start / wide) as isize, (start % wide) as isize);
        if !mask[start] || filled(i - 1, j) || seen[start] & 1 != 0 {
            continue;
        }
        let mut side = 0;
        ring.clear();
        while seen[i as usize * wide + j as usize] >> side & 1 == 0 {
            seen[i as usize * wide + j as usize] |= 1 << side;
            let [di, dj] = BESIDE[side];
            ring.push([i as f64 + 0.5 * di as f64, j as f64 + 0.5 * dj as f64]);
            let [ti, tj] = BESIDE[(side + 1) % 4];
            if !filled(i + ti, j + tj) {
                side = (side + 1) % 4;
            } else if !filled(i + ti + di, j + tj + dj) {
                (i, j) = (i + ti, j + tj);
            } else {
                (i, j, side) = (i + ti + di, j + tj + dj, (side + 3) % 4);
            }
        }
        if ring.len() > longest.len() {
            std::mem::swap(&mut ring, &mut longest);
        }
    }
    let greatest =
        |a: &(usize, &[f64; 2]), b: &(usize, &[f64; 2])| a.1[0].total_cmp(&b.1[0]).then(a.1[1].total_cmp(&b.1[1]));
    let start = longest.iter().enumerate().max_by(greatest).map_or(0, |(at, _)| at);
    longest.rotate_left(start);
    out[..longest.len()].copy_from_slice(&longest);
    longest.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn deepest(points: Given<[f64; 2]>, asked: Given<[f64; 2]>) -> f64 {
    let (mut all, mut corners) = (points.to_vec(), Vec::new());
    shapes::hull(&mut all, &mut corners);
    let edges: Vec<[f64; 3]> = corners
        .iter()
        .zip(corners.iter().cycle().skip(1))
        .map(|(a, b)| {
            let (i, j) = (b[0] - a[0], b[1] - a[1]);
            let long = (i * i + j * j).sqrt();
            [-j / long, i / long, (j * a[0] - i * a[1]) / long]
        })
        .collect();
    let depth =
        |p: &[f64; 2]| edges.iter().fold(f64::INFINITY, |least, e| lower(least, e[0] * p[0] + e[1] * p[1] + e[2]));
    asked.iter().map(depth).fold(0.0, higher)
}
