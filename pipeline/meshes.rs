mod handed;

use handed::{Filled, Given, added_as_scipy_rounds};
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
pub extern "C" fn edge_counts(faces: Given<[usize; 3]>, mut open_and_crowded: Filled<usize>) {
    for halves in Halves::of(&faces).by_lower_end() {
        for edge in halves.chunk_by(|a, b| a.0 == b.0) {
            open_and_crowded[0] += usize::from(edge.len() == 1);
            open_and_crowded[1] += usize::from(edge.len() > 2);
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
