mod handed;

use handed::{Filled, Given, added_as_scipy_rounds, higher};
use std::array::from_fn;
use std::collections::HashMap;

const DIGIT: usize = 11;

fn by_kind<T: Copy>(order: &[T], into: &mut [T], kinds: usize, kind: impl Fn(T) -> usize) {
    let mut next = vec![0; kinds + 1];
    for &of in order {
        next[kind(of) + 1] += 1;
    }
    for k in 1..kinds {
        next[k] += next[k - 1];
    }
    for &of in order {
        let at = &mut next[kind(of)];
        into[*at] = of;
        *at += 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn told_apart(
    rows: Given<i64>,
    width: usize,
    mut first: Filled<usize>,
    mut inverse: Filled<usize>,
) -> usize {
    let mut order: Vec<(u64, u32)> = (0..inverse.len() as u32).map(|row| (0, row)).collect();
    let mut next = order.clone();
    for column in (0..width).rev() {
        let along = || rows.chunks_exact(width).map(|row| row[column]);
        let (Some(least), Some(most)) = (along().min(), along().max()) else { return 0 };
        for (key, row) in &mut order {
            *key = rows[*row as usize * width + column].wrapping_sub(least) as u64;
        }
        let span = most.wrapping_sub(least) as u64;
        for shift in (0..64).step_by(DIGIT).take_while(|shift| span >> shift != 0) {
            by_kind(&order, &mut next, 1 << DIGIT, |(key, _)| (key >> shift) as usize % (1 << DIGIT));
            std::mem::swap(&mut order, &mut next);
        }
    }
    let of = |row: u32| &rows[row as usize * width..][..width];
    let mut many = 0;
    for (k, &(_, row)) in order.iter().enumerate() {
        if k == 0 || of(row) != of(order[k - 1].1) {
            first[many] = row as usize;
            many += 1;
        }
        inverse[row as usize] = many - 1;
    }
    many
}

struct Halves {
    starts: Vec<usize>,
    ends: Vec<(u32, u32)>,
}

impl Halves {
    fn of(faces: &[[usize; 3]]) -> Self {
        let side = |face: &[usize; 3], k: usize| {
            let (a, b) = (face[k], face[(k + 1) % 3]);
            (a.min(b), a.max(b))
        };
        let mut starts = vec![0; faces.as_flattened().iter().max().map_or(1, |most| most + 2)];
        for face in faces {
            for k in 0..3 {
                starts[side(face, k).0 + 1] += 1;
            }
        }
        for node in 1..starts.len() {
            starts[node] += starts[node - 1];
        }
        let mut next = starts.clone();
        let mut ends = vec![(0, 0); 3 * faces.len()];
        for k in 0..3 {
            for (f, face) in faces.iter().enumerate() {
                let (low, high) = side(face, k);
                ends[next[low]] = (high as u32, (k * faces.len() + f) as u32);
                next[low] += 1;
            }
        }
        for node in starts.windows(2) {
            ends[node[0]..node[1]].sort_unstable();
        }
        Self { starts, ends }
    }

    fn by_lower_end(&self) -> impl Iterator<Item = &[(u32, u32)]> {
        self.starts.windows(2).map(|node| &self.ends[node[0]..node[1]])
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn shared_edges(
    faces: Given<[usize; 3]>,
    mut edges: Filled<[usize; 2]>,
    mut beside: Filled<[usize; 2]>,
) -> usize {
    let mut many = 0;
    for (low, halves) in Halves::of(&faces).by_lower_end().enumerate() {
        for pair in halves.windows(2) {
            if pair[0].0 == pair[1].0 {
                edges[many] = [low, pair[1].0 as usize];
                beside[many] = [pair[0].1 as usize % faces.len(), pair[1].1 as usize % faces.len()];
                many += 1;
            }
        }
    }
    many
}

#[unsafe(no_mangle)]
pub extern "C" fn edges_of(
    faces: Given<[usize; 3]>,
    mut edges: Filled<[usize; 2]>,
    mut which: Filled<[usize; 3]>,
) -> usize {
    let mut many = 0;
    for (low, halves) in Halves::of(&faces).by_lower_end().enumerate() {
        for edge in halves.chunk_by(|a, b| a.0 == b.0) {
            edges[many] = [low, edge[0].0 as usize];
            for (_, side) in edge {
                which[*side as usize % faces.len()][*side as usize / faces.len()] = many;
            }
            many += 1;
        }
    }
    many
}

#[unsafe(no_mangle)]
pub extern "C" fn edge_counts(faces: Given<[usize; 3]>, mut all_open_and_crowded: Filled<usize>) {
    for halves in Halves::of(&faces).by_lower_end() {
        for edge in halves.chunk_by(|a, b| a.0 == b.0) {
            all_open_and_crowded[0] += 1;
            all_open_and_crowded[1] += usize::from(edge.len() == 1);
            all_open_and_crowded[2] += usize::from(edge.len() > 2);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn of_faces(points: Given<[f64; 3]>, faces: Given<[usize; 3]>, moments: bool, mut out: Filled<f64>) {
    for (face, out) in faces.iter().zip(out.iter_mut()) {
        let [a, b, c] = face.map(|corner| points[corner]);
        let cross = |u: [f64; 3], v: [f64; 3]| {
            [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        };
        *out = if moments {
            let n = cross(b, c);
            added_as_scipy_rounds(a[0] * n[0], a[2], n[2]) + a[1] * n[1]
        } else {
            let n = cross(from_fn(|k| b[k] - a[k]), from_fn(|k| c[k] - a[k]));
            (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() / 2.0
        };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn normals(points: Given<[f64; 3]>, faces: Given<[usize; 3]>, mut out: Filled<[f64; 3]>) {
    let turned: Vec<[f64; 3]> = faces
        .iter()
        .map(|&[a, b, c]| {
            let [u, v]: [[f64; 3]; 2] = [b, c].map(|to| from_fn(|k| points[to][k] - points[a][k]));
            [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        })
        .collect();
    out.fill([0.0; 3]);
    for k in 0..3 {
        for (face, turned) in faces.iter().zip(&turned) {
            out[face[k]].iter_mut().zip(turned).for_each(|(out, turned)| *out += turned);
        }
    }
    let long = |v: &[f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let lost: Vec<bool> = out.iter().map(|normal| long(normal) < 1e-12).collect();
    for k in 0..3 {
        for (face, turned) in faces.iter().zip(&turned).filter(|(face, _)| lost[face[k]]) {
            out[face[k]] = *turned;
        }
    }
    for normal in out.iter_mut() {
        if long(normal) < 1e-12 {
            *normal = [0.0, 1.0, 0.0];
        }
        let size = higher(long(normal), 1e-12);
        *normal = normal.map(|x| x / size);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn proper(faces: Given<[usize; 3]>, of: Given<usize>, mut out: Filled<[usize; 3]>) -> usize {
    let mut many = 0;
    for face in faces.iter() {
        let [a, b, c] = if of.is_empty() { *face } else { face.map(|corner| of[corner]) };
        if a != b && b != c && a != c {
            out[many] = [a, b, c];
            many += 1;
        }
    }
    many
}

#[unsafe(no_mangle)]
pub extern "C" fn used_only(mut faces: Filled<[usize; 3]>, mut used: Filled<usize>) -> usize {
    let mut number = vec![usize::MAX; used.len()];
    for &corner in faces.as_flattened() {
        number[corner] = 0;
    }
    let mut many = 0;
    for (node, number) in number.iter_mut().enumerate() {
        if *number == 0 {
            *number = many;
            used[many] = node;
            many += 1;
        }
    }
    for corner in faces.as_flattened_mut() {
        *corner = number[*corner];
    }
    many
}

#[unsafe(no_mangle)]
pub extern "C" fn clipped(
    points: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    mut cuts: Filled<[f64; 3]>,
    mut pieces: Filled<[usize; 3]>,
    mut points_and_faces: Filled<usize>,
) {
    let mut made = HashMap::new();
    let mut cut = |i: usize, j: usize| {
        let many = made.len();
        *made.entry((i.min(j), i.max(j))).or_insert_with(|| {
            let (a, b) = (points[i], points[j]);
            let t = a[0] / (a[0] - b[0]);
            cuts[many] = [0.0, a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
            points.len() + many
        })
    };
    let inside = |face: &[usize; 3]| face.map(|corner| points[corner][0] <= 0.0);
    let mut many = 0;
    let mut add = |face| {
        pieces[many] = face;
        many += 1;
    };
    faces.iter().filter(|face| inside(face) == [true; 3]).for_each(|face| add(*face));
    for face in faces.iter() {
        let inside = inside(face);
        let held = inside.iter().filter(|inside| **inside).count();
        if held == 0 || held == 3 {
            continue;
        }
        let k = inside.iter().position(|inside| *inside == (held == 1)).unwrap_or(0);
        let [a, b, c] = [face[k], face[(k + 1) % 3], face[(k + 2) % 3]];
        if held == 1 {
            add([a, cut(a, b), cut(a, c)]);
        } else {
            let (ab, ac) = (cut(b, a), cut(c, a));
            add([ab, b, c]);
            add([ab, c, ac]);
        }
    }
    points_and_faces[0] = made.len();
    points_and_faces[1] = many;
}

struct Cells {
    held: Vec<([i64; 3], [f64; 3], usize)>,
    slots: Vec<u32>,
}

impl Cells {
    fn slot(&self, cell: [i64; 3]) -> usize {
        let mixed = cell.iter().fold(0u64, |mixed, &along| (mixed ^ along as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut slot = (mixed >> (64 - self.slots.len().trailing_zeros())) as usize;
        while self.slots[slot] != 0 && self.held[self.slots[slot] as usize - 1].0 != cell {
            slot = (slot + 1) % self.slots.len();
        }
        slot
    }

    fn take(&mut self, cell: [i64; 3], point: [f64; 3], face: usize) {
        let slot = self.slot(cell);
        if self.slots[slot] != 0 {
            return;
        }
        self.held.push((cell, point, face));
        self.slots[slot] = self.held.len() as u32;
        if 2 * self.held.len() > self.slots.len() {
            self.slots = vec![0; 2 * self.slots.len()];
            for n in 0..self.held.len() {
                let slot = self.slot(self.held[n].0);
                self.slots[slot] = n as u32 + 1;
            }
        }
    }
}

fn steps_of([a, b, c]: [[f64; 3]; 3], apart: f64) -> usize {
    let length = |p: [f64; 3], q: [f64; 3]| {
        ((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2])).sqrt()
    };
    let longest = length(a, c).max(length(b, a)).max(length(c, b));
    ((longest / (apart / 4.0)).ceil() as usize).max(1)
}

fn normal_of([a, b, c]: [[f64; 3]; 3]) -> [f64; 3] {
    let (u, v): ([f64; 3], [f64; 3]) = (from_fn(|k| b[k] - a[k]), from_fn(|k| c[k] - a[k]));
    let normal: [f64; 3] = from_fn(|k| u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3]);
    let long = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt().max(1e-30);
    normal.map(|along| along / long)
}

#[unsafe(no_mangle)]
pub extern "C" fn one_a_cell(
    points: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    apart: f64,
    mut held: Filled<[f64; 3]>,
    mut normals: Filled<[f64; 3]>,
) -> usize {
    let corners = |face: usize| faces[face].map(|corner| points[corner]);
    let steps: Vec<usize> = (0..faces.len()).map(|face| steps_of(corners(face), apart)).collect();
    let most = steps.iter().max().map_or(0, |most| most + 1);
    let mut order = vec![0; steps.len()];
    by_kind(&(0..steps.len()).collect::<Vec<_>>(), &mut order, most, |face| steps[face]);
    let mut cells = Cells { held: Vec::new(), slots: vec![0; 1024] };
    let mut last = None;
    for &face in &order {
        let (n, [a, b, c]) = (steps[face], corners(face));
        for i in 0..n {
            let u = (i as f64 + 1.0 / 3.0) / n as f64;
            for j in 0..n - i {
                let v = (j as f64 + 1.0 / 3.0) / n as f64;
                let w = 1.0 - u - v;
                let point: [f64; 3] = from_fn(|k| w.mul_add(c[k], v.mul_add(b[k], u * a[k])));
                let cell: [i64; 3] = from_fn(|k| (point[k] / apart).floor() as i64);
                if last != Some(cell) {
                    cells.take(cell, point, face);
                    last = Some(cell);
                }
            }
        }
    }
    cells.held.sort_unstable_by_key(|(cell, ..)| *cell);
    for ((_, point, face), (held, normal)) in cells.held.iter().zip(held.iter_mut().zip(normals.iter_mut())) {
        (*held, *normal) = (*point, normal_of(corners(*face)));
    }
    cells.held.len()
}
