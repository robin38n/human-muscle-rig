mod handed;

use handed::{Filled, Given};
use std::array::from_fn;

const THICK: f64 = 1e-11;

type Point = [f64; 3];

fn less(a: &Point, b: &Point) -> Point {
    from_fn(|k| a[k] - b[k])
}

fn across(a: &Point, b: &Point) -> Point {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn along(a: &Point, b: &Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

struct Face {
    corners: [usize; 3],
    beside: [usize; 3],
    way: Point,
    level: f64,
    outside: Vec<usize>,
    gone: bool,
}

impl Face {
    fn of(points: &[Point], corners: [usize; 3]) -> Self {
        let [a, b, c] = corners.map(|at| points[at]);
        let normal = across(&less(&b, &a), &less(&c, &a));
        let length = along(&normal, &normal).sqrt();
        let way = normal.map(|x| x / length);
        let level = -along(&way, &a);
        Self { corners, beside: [usize::MAX; 3], way, level, outside: Vec::new(), gone: false }
    }

    fn above(&self, at: &Point) -> f64 {
        along(&self.way, at) + self.level
    }

    fn side(&self, from: usize, to: usize) -> usize {
        (0..3).find(|k| self.corners[*k] == from && self.corners[(k + 1) % 3] == to).unwrap()
    }
}

fn farthest(count: usize, of: impl Fn(usize) -> f64) -> (usize, f64) {
    (0..count)
        .map(|at| (at, of(at)))
        .fold((0, f64::NEG_INFINITY), |best, next| if next.1 > best.1 { next } else { best })
}

fn corner_of(points: &[Point]) -> Option<[usize; 4]> {
    let many = points.len();
    let (low, _) = farthest(many, |at| -points[at][0]);
    let (high, far) = farthest(many, |at| {
        let way = less(&points[at], &points[low]);
        along(&way, &way)
    });
    let line = less(&points[high], &points[low]);
    let (third, off) = farthest(many, |at| {
        let way = across(&line, &less(&points[at], &points[low]));
        along(&way, &way)
    });
    if far.sqrt() <= THICK || off.sqrt() <= THICK * far.sqrt() {
        return None;
    }
    let base = Face::of(points, [low, high, third]);
    let (top, height) = farthest(many, |at| base.above(&points[at]).abs());
    if height <= THICK {
        return None;
    }
    Some(if base.above(&points[top]) > 0.0 { [low, third, high, top] } else { [low, high, third, top] })
}

fn share_out(faces: &mut [Face], points: &[Point], from: usize, left: impl Iterator<Item = usize>) {
    for at in left {
        if let Some(face) = faces[from..].iter_mut().find(|face| face.above(&points[at]) > THICK) {
            face.outside.push(at);
        }
    }
}

fn wrapped(points: &[Point]) -> Option<Vec<Face>> {
    let [a, b, c, d] = corner_of(points)?;
    let mut faces: Vec<Face> = [[a, b, c], [a, d, b], [b, d, c], [c, d, a]].map(|at| Face::of(points, at)).into();
    for f in 0..4 {
        for k in 0..3 {
            let (from, to) = (faces[f].corners[k], faces[f].corners[(k + 1) % 3]);
            faces[f].beside[k] = (0..4)
                .find(|g| (0..3).any(|j| faces[*g].corners[j] == to && faces[*g].corners[(j + 1) % 3] == from))?;
        }
    }
    share_out(&mut faces, points, 0, 0..points.len());
    let mut starting = vec![usize::MAX; points.len()];
    let (mut seen, mut rim, mut left) = (Vec::new(), Vec::new(), Vec::new());
    let mut f = 0;
    while f < faces.len() {
        if faces[f].gone || faces[f].outside.is_empty() {
            f += 1;
            continue;
        }
        let outside = &faces[f].outside;
        let (at, _) = farthest(outside.len(), |k| faces[f].above(&points[outside[k]]));
        let top = outside[at];
        seen.clear();
        rim.clear();
        left.clear();
        faces[f].gone = true;
        seen.push(f);
        let mut next = 0;
        while next < seen.len() {
            let own = seen[next];
            next += 1;
            for k in 0..3 {
                let other = faces[own].beside[k];
                if faces[other].gone {
                    continue;
                }
                if faces[other].above(&points[top]) > THICK {
                    faces[other].gone = true;
                    seen.push(other);
                } else {
                    let corners = faces[own].corners;
                    rim.push((corners[k], corners[(k + 1) % 3], other));
                }
            }
        }
        rim.retain(|(_, _, other)| !faces[*other].gone);
        let begun = faces.len();
        for (from, to, other) in &rim {
            let mut face = Face::of(points, [*from, *to, top]);
            face.beside[0] = *other;
            let back = faces[*other].side(*to, *from);
            faces[*other].beside[back] = faces.len();
            if starting[*from] != usize::MAX {
                return None;
            }
            starting[*from] = faces.len();
            faces.push(face);
        }
        for new in begun..faces.len() {
            let to = faces[new].corners[1];
            let after = starting[to];
            if after == usize::MAX {
                return None;
            }
            faces[new].beside[1] = after;
            faces[after].beside[2] = new;
        }
        rim.iter().for_each(|(from, _, _)| starting[*from] = usize::MAX);
        for own in &seen {
            left.append(&mut faces[*own].outside);
        }
        share_out(&mut faces, points, begun, left.iter().copied().filter(|at| *at != top));
    }
    Some(faces)
}

#[unsafe(no_mangle)]
pub extern "C" fn columns_between(
    planes: Given<[f64; 4]>,
    x: Given<f64>,
    y: Given<f64>,
    upright: f64,
    mut low: Filled<f64>,
    mut high: Filled<f64>,
) {
    low.fill(f64::NEG_INFINITY);
    high.fill(f64::INFINITY);
    for &[a, b, c, d] in planes.iter() {
        let rows = low.chunks_exact_mut(y.len().max(1)).zip(high.chunks_exact_mut(y.len().max(1)));
        for ((low, high), x) in rows.zip(x.iter()) {
            let cells = y.iter().map(|y| a * x + b * y + d);
            if c.abs() < upright {
                high.iter_mut()
                    .zip(cells)
                    .filter(|(_, over)| *over > 0.0)
                    .for_each(|(high, _)| *high = f64::NEG_INFINITY);
            } else if c > 0.0 {
                high.iter_mut().zip(cells).for_each(|(high, over)| *high = (-over / c).min(*high));
            } else {
                low.iter_mut().zip(cells).for_each(|(low, over)| *low = (-over / c).max(*low));
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn planes(points: Given<[f64; 3]>, mut out: Filled<[f64; 4]>) -> usize {
    let Some(faces) = wrapped(&points) else { return 0 };
    let mut count = 0;
    for (face, out) in faces.iter().filter(|face| !face.gone).zip(out.iter_mut()) {
        let [x, y, z] = face.way;
        *out = [x, y, z, face.level];
        count += 1;
    }
    count
}
