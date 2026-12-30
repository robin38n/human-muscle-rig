mod between;
mod handed;

use between::{Between, Place, Shape, corners, mean};
use handed::{Filled, Given, Shared};
use std::array::from_fn;

const GOES_ON: f64 = 0.7;

#[inline(always)]
fn read(field: &[f32], shape: &Shape, place: Place) -> f32 {
    let between = from_fn(|k| Between::cells(place[k], shape[k]));
    mean(&corners(field, shape, 1, &between), &between) as f32
}

#[inline(always)]
fn slope(field: &[f32], shape: &Shape, place: Place) -> [f32; 3] {
    from_fn(|axis| {
        let [ahead, behind] = [1.0, -1.0].map(|way| {
            let mut beside = place;
            beside[axis] += way;
            read(field, shape, beside)
        });
        (ahead - behind) / 2.0
    })
}

fn cell_of(cells: &Shape, wide: usize, at: [usize; 3]) -> usize {
    (at[0] / wide * cells[1] + at[1] / wide) * cells[2] + at[2] / wide
}

fn across(a: Place, b: Place) -> Place {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn length(of: Place) -> f64 {
    (of[0] * of[0] + of[1] * of[1] + of[2] * of[2]).sqrt()
}

#[unsafe(no_mangle)]
pub extern "C" fn facing(
    points: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    origin: &[f64; 3],
    h: f64,
    cells: &[usize; 3],
    mut held: Filled<bool>,
    mut turns: Filled<[f64; 6]>,
) {
    for face in faces.iter() {
        let [a, b, c] = face.map(|at| points[at]);
        let normal = across(from_fn(|k| b[k] - a[k]), from_fn(|k| c[k] - a[k]));
        let area = length(normal);
        let n = normal.map(|x| x / area.max(1e-15));
        let at = from_fn(|k| {
            let middle = (a[k] + b[k] + c[k]) / 3.0;
            (((middle - origin[k]) / h) as i64).clamp(0, cells[k] as i64 - 1) as usize
        });
        let cell = cell_of(cells, 1, at);
        held[cell] = true;
        let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
        for (sum, (i, j)) in turns[cell].iter_mut().zip(pairs) {
            *sum += area * n[i] * n[j];
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn beside_rims(
    field: Given<f32>,
    shape: &[usize; 3],
    level: f32,
    band: f32,
    index: Given<i64>,
    cells: &[usize; 3],
    wide: usize,
    rim: Given<f64>,
    least: f64,
    mut out: Filled<[i64; 3]>,
) -> usize {
    let mut many = 0;
    for (n, line) in field.chunks_exact(shape[2].max(1)).enumerate() {
        let (x, y) = (n / shape[1], n % shape[1]);
        for (z, value) in line.iter().enumerate() {
            if (value - level).abs() >= band {
                continue;
            }
            let cell = index[cell_of(cells, wide, [x, y, z])];
            if cell < 0 || rim[cell as usize] <= least {
                continue;
            }
            if let Some(out) = out.get_mut(many) {
                *out = [x, y, z].map(|k| k as i64);
            }
            many += 1;
        }
    }
    many
}

#[unsafe(no_mangle)]
pub extern "C" fn along(
    field: Given<f32>,
    shape: &[usize; 3],
    index: Given<i64>,
    cells: &[usize; 3],
    wide: usize,
    ways: Given<[f64; 3]>,
    at: Given<[i64; 3]>,
    weight: Given<f64>,
    total: Shared<f64>,
    from: usize,
    to: usize,
) {
    let total = unsafe { total.part_of_this_thread_alone(from, to - from) };
    let cell = |at: [usize; 3]| index[cell_of(cells, wide, at)];
    for (at, total) in at[from..to].iter().zip(total) {
        let first = ways[cell(at.map(|k| k as usize)) as usize];
        for sign in [1.0, -1.0] {
            let (mut place, mut way): (Place, Place) = (at.map(|k| k as f64), first.map(|w| sign * w));
            for weight in &weight[1..] {
                place = from_fn(|k| place[k] + way[k]);
                *total += weight * f64::from(read(&field, shape, place));
                let rounded = |k: usize| place[k].round_ties_even().clamp(0.0, (shape[k] - 1) as f64) as usize;
                let there = cell(from_fn(rounded));
                if there >= 0 {
                    let on = ways[there as usize];
                    let turn = on[0] * way[0] + on[1] * way[1] + on[2] * way[2];
                    if turn.abs() > GOES_ON {
                        way = on.map(|w| w * turn.signum());
                    }
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn slopes(field: Given<f32>, shape: &[usize; 3], at: Given<[f64; 3]>, mut out: Filled<[f32; 3]>) {
    for (place, out) in at.iter().zip(out.iter_mut()) {
        *out = slope(&field, shape, *place);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn misfit(
    field: Given<f32>,
    shape: &[usize; 3],
    h: f64,
    lo: &[f64; 3],
    corners: Given<[[f64; 3]; 3]>,
    samples: Given<[f64; 3]>,
    thin_below: f64,
    sliver: f64,
    over: f64,
    mut out: Filled<f64>,
) {
    for ([a, b, c], out) in corners.iter().zip(out.iter_mut()) {
        let (u, v): (Place, Place) = (from_fn(|k| b[k] - a[k]), from_fn(|k| c[k] - a[k]));
        let normal = across(u, v);
        let twice = length(normal);
        let unit = normal.map(|x| x / twice.max(1e-15));
        let mut agreed = 0.0;
        for [s, t, r] in samples.iter() {
            let place = from_fn(|k| (s * a[k] + t * b[k] + r * c[k]) / h - lo[k] - 0.5);
            let found = slope(&field, shape, place);
            let steep = (found[0] * found[0] + found[1] * found[1] + found[2] * found[2]).sqrt().max(1e-12);
            for k in 0..3 {
                agreed += unit[k] * f64::from(found[k] / steep);
            }
        }
        let off = 2.0 - 2.0 * agreed / samples.len() as f64;
        let sides = [(a, c), (b, a), (c, b)].map(|(to, from)| length(from_fn(|k| to[k] - from[k])));
        let longest = sides[0].max(sides[1]).max(sides[2]);
        let thin = (1.0 - twice / longest.max(1e-12) / thin_below).max(0.0);
        *out = twice / 2.0 * off + sliver * (thin * thin) + over * f64::from(u8::from(off > 2.0));
    }
}
