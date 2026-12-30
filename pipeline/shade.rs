mod between;
mod handed;

use between::{Between, Place, Shape, corners, mean};
use handed::{Filled, Given, higher, lower};
use std::array::from_fn;

fn dense(density: &[f32], shape: &Shape, at: &Place) -> bool {
    let cell = from_fn(|k| Between::cells(at[k], shape[k]));
    let corners = corners(density, shape, 1, &cell);
    corners.iter().fold(false, |any, corner| any | (*corner != 0.0)) && mean(&corners, &cell) > 0.5
}

#[unsafe(no_mangle)]
pub extern "C" fn met(
    density: Given<f32>,
    shape: &[usize; 3],
    lo: &[i64; 3],
    h: f64,
    start: Given<[f64; 3]>,
    way: Given<[f64; 3]>,
    steps: Given<f64>,
    mirrored: bool,
    mut first: Filled<usize>,
) {
    for ((start, way), first) in start.iter().zip(way.iter()).zip(first.iter_mut()) {
        let blocked = |step: &f64| {
            let mut at: Place = from_fn(|k| start[k] + way[k] * step);
            if mirrored {
                at[0] = -at[0].abs();
            }
            dense(&density, shape, &from_fn(|k| at[k] / h - lo[k] as f64 - 0.5))
        };
        *first = steps.iter().position(blocked).unwrap_or(steps.len());
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn meets(label: Given<u16>, shape: &[usize; 3], from: usize, mut out: Filled<f32>) {
    if out.is_empty() {
        return;
    }
    let [deep, wide, tall] = *shape;
    let row = tall + 4;
    let (mut high, mut low) = (vec![0; row * (wide + 4)], vec![0; row * (wide + 4)]);
    let (mut most, mut least) = (vec![0; row], vec![0; row]);
    for (x, out) in (from..).zip(out.chunks_exact_mut(wide * tall)) {
        high.fill(0);
        low.fill(u16::MAX);
        for own in label[x.saturating_sub(2) * wide * tall..(x + 3).min(deep) * wide * tall].chunks_exact(wide * tall) {
            for (y, own) in own.chunks_exact(tall).enumerate() {
                let begin = (y + 2) * row + 2;
                let extremes = high[begin..][..tall].iter_mut().zip(&mut low[begin..][..tall]);
                for ((high, low), own) in extremes.zip(own) {
                    *high = (*high).max(*own);
                    *low = (*low).min(own.wrapping_sub(1));
                }
            }
        }
        for (y, out) in out.chunks_exact_mut(tall).enumerate() {
            most.fill(0);
            least.fill(u16::MAX);
            for (high, low) in high[y * row..][..5 * row].chunks_exact(row).zip(low[y * row..].chunks_exact(row)) {
                for ((most, least), (high, low)) in most.iter_mut().zip(&mut least).zip(high.iter().zip(low)) {
                    *most = (*most).max(*high);
                    *least = (*least).min(*low);
                }
            }
            for ((out, most), least) in out.iter_mut().zip(most.array_windows::<5>()).zip(least.array_windows::<5>()) {
                let top = most.iter().fold(0, |top, most| most.max(&top).to_owned());
                let bottom = least.iter().fold(u16::MAX, |bottom, least| least.min(&bottom).to_owned());
                *out = f32::from((bottom != u16::MAX) & (top.wrapping_sub(1) != bottom));
            }
        }
    }
}

fn dot(a: &Place, b: &Place) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: &Place, b: &Place) -> Place {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn crossed(point: &Place, way: &Place, [a, b, c]: &[Place; 3], reach: f64) -> Option<f64> {
    let e1 = from_fn(|k| b[k] - a[k]);
    let e2 = from_fn(|k| c[k] - a[k]);
    let t = from_fn(|k| point[k] - a[k]);
    let (p, r) = (cross(way, &e2), cross(&t, &e1));
    let det = dot(&e1, &p);
    let inverse = 1.0 / if det.abs() > 1e-14 { det } else { f64::INFINITY };
    let (u, w, along) = (dot(&t, &p) * inverse, dot(way, &r) * inverse, dot(&e2, &r) * inverse);
    let met = (u >= 0.0) & (w >= 0.0) & (u + w <= 1.0) & (along > 0.0) & (along <= reach);
    met.then_some(if det < 0.0 { -along } else { along })
}

type Cells = [[i64; 3]; 2];

fn boxed(corners: &[Place], size: f64) -> Cells {
    let least = |k: usize| corners[1..].iter().fold(corners[0][k], |least, corner| lower(least, corner[k]));
    let most = |k: usize| corners[1..].iter().fold(corners[0][k], |most, corner| higher(most, corner[k]));
    [from_fn(|k| (least(k) / size).floor() as i64), from_fn(|k| (most(k) / size).floor() as i64)]
}

struct Lattice {
    lo: [i64; 3],
    wide: i64,
    layer: i64,
    cells: usize,
}

impl Lattice {
    fn around<'a>(boxes: impl Iterator<Item = &'a Cells>) -> Self {
        let [lo, hi] = boxes.fold([[i64::MAX; 3], [i64::MIN; 3]], |[lo, hi], [from, to]| {
            [from_fn(|k| lo[k].min(from[k])), from_fn(|k| hi[k].max(to[k]))]
        });
        let wide = hi[0] - lo[0] + 1;
        let layer = wide * (hi[1] - lo[1] + 1);
        Self { lo, wide, layer, cells: (layer * (hi[2] - lo[2] + 1)) as usize }
    }

    fn each(&self, [from, to]: &Cells, mut found: impl FnMut(usize)) {
        for z in from[2]..to[2] + 1 {
            for y in from[1]..to[1] + 1 {
                let line = (z - self.lo[2]) * self.layer + (y - self.lo[1]) * self.wide - self.lo[0];
                (from[0]..to[0] + 1).for_each(|x| found((line + x) as usize));
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn hidden(
    point: Given<[f64; 3]>,
    normal: Given<[f64; 3]>,
    code: Given<i64>,
    corner: Given<[[f64; 3]; 3]>,
    of: Given<i64>,
    size: f64,
    inside: f64,
    outside: f64,
    mut out: Filled<bool>,
) {
    let faces: Vec<Cells> = corner.iter().map(|corners| boxed(corners, size)).collect();
    let end = |(p, n): (&Place, &Place)| boxed(&[*p, from_fn(|k| p[k] + n[k] * inside)], size);
    let asked: Vec<Cells> = point.iter().zip(normal.iter()).map(end).collect();
    let lattice = Lattice::around(faces.iter().chain(&asked));
    let mut first = vec![0; lattice.cells + 2];
    for face in &faces {
        lattice.each(face, |cell| first[cell + 2] += 1);
    }
    for cell in 0..lattice.cells {
        first[cell + 2] += first[cell + 1];
    }
    let mut held = vec![0; first[lattice.cells + 1]];
    for (f, face) in faces.iter().enumerate() {
        lattice.each(face, |cell| {
            held[first[cell + 1]] = f;
            first[cell + 1] += 1;
        });
    }
    for (n, (asked, out)) in asked.iter().zip(out.iter_mut()).enumerate() {
        let mut nearest = f64::INFINITY;
        lattice.each(asked, |cell| {
            for f in held[first[cell]..first[cell + 1]].iter().filter(|f| of[**f] != code[n]) {
                if let Some(met) = crossed(&point[n], &normal[n], &corner[*f], inside)
                    && met.abs() < nearest.abs()
                {
                    nearest = met;
                }
            }
        });
        *out = nearest <= outside;
    }
}
