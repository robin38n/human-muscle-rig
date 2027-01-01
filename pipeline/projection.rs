mod handed;

use handed::{Filled, Given, higher, lower};
use std::array::from_fn;

type Point = [f64; 3];
type Triangle = [Point; 3];
type Face = [usize; 3];
type Bounds = [f64; 6];

#[inline(always)]
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[2] * b[2] + a[1] * b[1]
}

#[inline(always)]
fn length([x, y, z]: Point) -> f64 {
    (x * x + y * y + z * z).sqrt()
}

#[inline(always)]
fn difference(a: Point, b: Point) -> Point {
    from_fn(|k| a[k] - b[k])
}

#[inline(always)]
fn project(p: Point, [a, b, c]: Triangle) -> Point {
    let (u, v, w) = (difference(b, a), difference(c, a), difference(p, a));
    let (uu, uv, vv, wu, wv) = (dot(u, u), dot(u, v), dot(v, v), dot(w, u), dot(w, v));
    let wide = (uu * vv - uv * uv).max(1e-300);
    let s = (vv * wu - uv * wv) / wide;
    let t = (uu * wv - uv * wu) / wide;
    if s >= 0.0 && t >= 0.0 && s + t <= 1.0 {
        return from_fn(|k| a[k] + s * u[k] + t * v[k]);
    }
    let mut best = f64::INFINITY;
    let mut result = a;
    for (from, to) in [(a, b), (b, c), (a, c)] {
        let edge = difference(to, from);
        let h = (dot(difference(p, from), edge) / dot(edge, edge).max(1e-300)).clamp(0.0, 1.0);
        let side = from_fn(|k| from[k] + h * edge[k]);
        let way = difference(p, side);
        let d = dot(way, way);
        if d < best {
            best = d;
            result = side;
        }
    }
    result
}

#[unsafe(no_mangle)]
pub extern "C" fn onto(
    points: Given<[f64; 3]>,
    triangles: Given<[[f64; 3]; 3]>,
    normals: Given<[f64; 3]>,
    face_normals: Given<[f64; 3]>,
    which: Given<usize>,
    count: usize,
    around: usize,
    aside: f64,
    mut out: Filled<[f64; 3]>,
) {
    for i in 0..count {
        let mut best = f64::INFINITY;
        let p = points[i];
        for &face in &which[i * around..][..around] {
            let q = project(p, triangles[face]);
            let penalty = (0.1 - dot(normals[i], face_normals[face])).max(0.0);
            let d = length(difference(q, p)) + aside * penalty;
            if d < best {
                best = d;
                out[i] = q;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn glide(
    p: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    ring: Given<usize>,
    points: Given<usize>,
    count: usize,
    width: usize,
    strides: usize,
    mut face: Filled<usize>,
    mut other: Filled<usize>,
    mut weight: Filled<f64>,
    mut end: Filled<usize>,
) {
    let mut start = 0;
    for i in 0..count {
        let x = p[points[i]];
        for step in 0..=strides {
            let current = face[i];
            let origin = faces[current];
            let nearby = &ring[width * current..][..width];
            let here = project(x, origin.map(|v| p[v]));
            let dx = difference(here, x);
            let distance = if step < strides && !nearby.contains(&current) { f64::INFINITY } else { length(dx) };
            let d = dot(dx, dx);
            let limit = (distance + 1e-9).max(d.sqrt() * (5.0 / 3.0));
            let (low, high) = (x.map(|v| v - limit), x.map(|v| v + limit));
            let (mut nearest, mut best) = (current, distance);
            let mut after = start;
            for &k in nearby {
                if k == current {
                    continue;
                }
                let f = faces[k];
                let [a, b, c] = f.map(|v| p[v]);
                let mut far = false;
                for m in 0..3 {
                    far |= ((a[m] < low[m]) & (b[m] < low[m]) & (c[m] < low[m]))
                        | ((a[m] > high[m]) & (b[m] > high[m]) & (c[m] > high[m]));
                }
                if far {
                    continue;
                }
                let q = project(x, [a, b, c]);
                let w = difference(q, x);
                let r = length(w);
                if r < best {
                    best = r;
                    nearest = k;
                }
                let diff = 4.0 * (dot(w, w) - d).abs();
                let gap = difference(here, q);
                let span = dot(gap, gap);
                if span <= diff || span <= f64::EPSILON * d {
                    continue;
                }
                if f.iter().any(|v| origin.contains(v)) {
                    other[after] = k;
                    weight[after] = 1.0 - diff / span;
                    after += 1;
                }
            }
            if step == strides || best >= distance - 1e-9 {
                end[i] = after;
                start = after;
                break;
            }
            face[i] = nearest;
        }
    }
}

struct Side {
    face: usize,
    share: f64,
    gap: Point,
    distance: f64,
    length: f64,
    corner: f64,
    spread: f64,
    given: f64,
}

impl Side {
    fn new(face: usize, share: f64) -> Self {
        Self { face, share, gap: [0.0; 3], distance: 0.0, length: 0.0, corner: 0.0, spread: 0.0, given: 0.0 }
    }
}

fn separate(sides: &[Side], gap: Point, spread: f64, radius: f64) -> f64 {
    let own = (1.0 - 2.0 * dot(gap, gap) / (radius + spread).max(1e-300)).max(0.0);
    let (mut total, mut top) = (own, own);
    for b in sides {
        let v = difference(gap, b.gap);
        let wide = 2.0 * dot(v, v) / (spread + b.spread).max(1e-300);
        let share = (1.0 - wide).max(0.0) * b.given;
        total += share;
        top = top.max(share);
    }
    top / total.max(1e-300)
}

fn divide_pull(p: &[Point], faces: &[Face], x: Point, face: usize, sides: &mut [Side]) {
    let here = project(x, faces[face].map(|v| p[v]));
    let delta = difference(here, x);
    let primary = dot(delta, delta);
    for side in sides.iter_mut() {
        let q = project(x, faces[side.face].map(|v| p[v]));
        let d = difference(q, x);
        side.gap = difference(q, here);
        side.distance = dot(d, d);
        side.length = dot(side.gap, side.gap);
        if side.length > f64::EPSILON * side.distance {
            side.corner = (1.0 - 4.0 * (side.distance - primary).abs() / side.length).max(0.0);
        }
    }
    for i in 0..sides.len() {
        let a = &sides[i];
        let mut share = a.share;
        let edge = (a.share - a.corner).max(0.0);
        for b in sides.iter() {
            if a.face != b.face {
                share = share.min(a.share - edge * b.corner);
            }
            if a.distance <= b.distance {
                continue;
            }
            let delta = difference(a.gap, b.gap);
            let gap = dot(delta, delta);
            if gap > f64::EPSILON * a.distance {
                let cap = 1.0 - 4.0 * (a.distance - b.distance) / gap;
                share = share.min(cap.max(a.share - b.share).max(0.0));
            }
        }
        sides[i].given = share;
    }
    let radius = sides.iter().fold(0.0_f64, |r, b| r.max(b.length * b.given));
    for i in 0..sides.len() {
        let a = &sides[i];
        let mut r = a.length;
        for b in sides.iter() {
            let v = difference(a.gap, b.gap);
            r = r.max(dot(v, v) * b.given);
        }
        sides[i].spread = r;
    }
    let base = separate(sides, [0.0; 3], radius, radius);
    for i in 0..sides.len() {
        let a = &sides[i];
        sides[i].share = a.given * separate(sides, a.gap, a.spread, radius) / base;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn together(
    p: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    points: Given<usize>,
    face: Given<usize>,
    source: Given<usize>,
    across: Given<[i64; 3]>,
    portions: Given<[f64; 3]>,
    end: Given<usize>,
    extra: Given<usize>,
    weights: Given<f64>,
    bare: Given<bool>,
    mut row: Filled<usize>,
    mut adjacent: Filled<usize>,
    mut fraction: Filled<f64>,
    mut keep: Filled<f64>,
) -> usize {
    let mut list = Vec::new();
    let mut later = Vec::new();
    let mut count = 0;
    let mut begin = 0;
    let shown = |f: usize| bare.is_empty() || !bare[f];
    for i in 0..points.len() {
        let around = begin..end[i];
        begin = end[i];
        keep[i] = 1.0;
        if around.is_empty() && portions[i] == [0.0; 3] {
            continue;
        }
        list.clear();
        let own = source[i];
        let edge = across[own];
        for j in 0..3 {
            if portions[i][j] > 0.0 && shown(own) && shown(edge[j] as usize) {
                list.push(Side::new(edge[j] as usize, portions[i][j]));
            }
        }
        let direct = list.len();
        for j in around {
            let f = extra[j];
            if (0..3).any(|k| edge[k] == f as i64 && portions[i][k] > 0.0) {
                for part in &mut list[..direct] {
                    if part.face == f {
                        part.share = part.share.max(weights[j]);
                    }
                }
            } else if shown(face[i]) && shown(f) {
                list.push(Side::new(f, weights[j]));
            }
        }
        if list.len() > 1 {
            divide_pull(&p, &faces, p[points[i]], face[i], &mut list);
        }
        let retained = 1.0 / (1.0 + list.iter().map(|one| one.share).sum::<f64>());
        keep[i] = retained;
        for (k, side) in list.iter().enumerate() {
            if side.share <= 0.0 {
                continue;
            }
            let part = side.share * retained;
            if k < direct {
                row[count] = i;
                adjacent[count] = side.face;
                fraction[count] = part;
                count += 1;
            } else {
                later.push((i, side.face, part));
            }
        }
    }
    for (i, f, value) in later {
        row[count] = i;
        adjacent[count] = f;
        fraction[count] = value;
        count += 1;
    }
    count
}

#[inline(always)]
fn off(bounds: Bounds, point: Point) -> f64 {
    let mut d = 0.0;
    for k in 0..3 {
        let far = higher(higher(bounds[k] - point[k], point[k] - bounds[k + 3]), 0.0);
        d += far * far
    }
    d
}

fn boxes(p: &[Point], faces: &[Face], order: &[usize], tree: &mut [Bounds]) {
    let n = order.len();
    for (j, &f) in order.iter().enumerate() {
        let [a, b, c] = faces[f].map(|v| p[v]);
        for k in 0..3 {
            tree[j + n][k] = lower(lower(a[k], b[k]), c[k]);
            tree[j + n][3 + k] = higher(higher(a[k], b[k]), c[k]);
        }
    }
    for j in (1..n).rev() {
        let (a, b) = (tree[2 * j], tree[2 * j + 1]);
        for k in 0..3 {
            tree[j][k] = lower(a[k], b[k]);
            tree[j][3 + k] = higher(a[3 + k], b[3 + k]);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn covered(
    p: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    order: Given<usize>,
    n: usize,
    mut tree: Filled<[f64; 6]>,
) {
    boxes(&p, &faces, &order[..n], &mut tree);
}

#[unsafe(no_mangle)]
pub extern "C" fn facing(
    p: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    order: Given<usize>,
    n: usize,
    mut tree: Filled<[f64; 6]>,
    x: Given<[f64; 3]>,
    normal: Given<[f64; 3]>,
    test: Given<usize>,
    count: usize,
    reach: f64,
    mut far: Filled<f64>,
    mut cosine: Filled<f64>,
    mut face: Filled<i64>,
) {
    if n == 0 {
        return;
    }
    boxes(&p, &faces, &order[..n], &mut tree);
    let span = tree[1].iter().map(|v| v.abs()).fold(1.0, f64::max);
    let slack = 16.0 * f64::EPSILON * span;
    let mut stack = [(1, 0.0); 64];
    for &i in &test[..count] {
        let point = x[i];
        let mut d = reach;
        let mut best = (d + slack) * (d + slack);
        if off(tree[1], point) > best {
            continue;
        }
        stack[0] = (1, 0.0);
        let mut top = 1;
        let mut which = -1;
        let mut co = 0.0;
        while top > 0 {
            top -= 1;
            let (here, until) = stack[top];
            if until > best {
                continue;
            }
            if here < n {
                let (a, b) = (2 * here, 2 * here + 1);
                let (da, db) = (off(tree[a], point), off(tree[b], point));
                let (distant, close) = if da < db { ((b, db), (a, da)) } else { ((a, da), (b, db)) };
                if distant.1 <= best {
                    stack[top] = distant;
                    top += 1;
                }
                if close.1 <= best {
                    stack[top] = close;
                    top += 1;
                }
                continue;
            }
            let f = order[here - n];
            let w = difference(project(point, faces[f].map(|v| p[v])), point);
            let dist = length(w);
            if dist > d || (dist == d && f as i64 >= which) {
                continue;
            }
            co = dot(w, normal[i]) / dist.max(1e-12);
            d = dist;
            which = f as i64;
            best = (d + slack) * (d + slack);
        }
        if which >= 0 {
            far[i] = d;
            face[i] = which;
            cosine[i] = co;
        }
    }
}

fn inward(x: Point, a: Point, b: Point, apex: Point) -> f64 {
    let edge = difference(b, a);
    let mut high = difference(apex, a);
    let along = dot(edge, high) / dot(edge, edge).max(1e-100);
    high = from_fn(|k| high[k] - along * edge[k]);
    dot(difference(x, a), high) / length(high).max(1e-100)
}

struct Folds<'a> {
    p: &'a [Point],
    faces: &'a [Face],
    next: &'a [[i64; 3]],
    corners: &'a [Face],
}

impl Folds<'_> {
    fn across(&self, x: Point, face: usize, share: &mut Point) -> i64 {
        let v = self.faces[face].map(|i| self.p[i]);
        let margin: Point = from_fn(|j| inward(x, v[(j + 1) % 3], v[(j + 2) % 3], v[j]));
        let mut twin = -1;
        let mut one = -1.0;
        for (j, &other) in self.next[face].iter().enumerate() {
            if other < 0 {
                continue;
            }
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let edge = difference(v[b], v[a]);
            let mut r = difference(x, v[a]);
            let along = dot(edge, r);
            if !(along > 0.0 && along < dot(edge, edge)) {
                continue;
            }
            let tip = self.p[self.corners[face][j]];
            let across = inward(x, v[a], v[b], tip);
            if margin[j] <= 0.0 {
                if across <= 0.0 && twin < 0 {
                    twin = other
                }
                continue;
            }
            if across <= 0.0 {
                continue;
            }
            let far = inward(x, v[a], tip, v[b]).min(inward(x, v[b], tip, v[a]));
            let mut value = across.min(far.min(margin[a].min(margin[b]))) / margin[j];
            if one < 0.0 {
                let step = difference(project(x, v), x);
                one = dot(step, step);
            }
            let step = difference(project(x, self.faces[other as usize].map(|i| self.p[i])), x);
            let two = dot(step, step);
            let part = along / dot(edge, edge);
            r = from_fn(|k| r[k] - part * edge[k]);
            let distance = dot(r, r);
            let gap = distance - one.max(two);
            if gap > f64::EPSILON * distance {
                value = value.max(1.0 - (one - two).abs() / gap);
            }
            let span = dot(edge, edge);
            let room = along.min(span - along) / span.sqrt();
            share[j] = value.max(0.0).min(room / margin[j]);
        }
        if *share == [0.0; 3] { twin } else { -1 }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn between(
    p: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    next: Given<[i64; 3]>,
    corners: Given<[usize; 3]>,
    points: Given<usize>,
    mut face: Filled<usize>,
    n: usize,
    mut share: Filled<[f64; 3]>,
) {
    let folds = Folds { p: &p, faces: &faces, next: &next, corners: &corners };
    for i in 0..n {
        let x = p[points[i]];
        let other = folds.across(x, face[i], &mut share[i]);
        if other >= 0 {
            face[i] = other as usize;
            folds.across(x, face[i], &mut share[i]);
        }
    }
}

fn turn(p: &[Point], faces: &[Face], order: &[usize], tree: &[Bounds], x: Point, eps: f64) -> f64 {
    let mut sum = 0.0;
    let mut stack = [1; 64];
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let node = stack[top];
        let [x0, y0, _, x1, y1, z1] = tree[node];
        if x[0] < x0 - eps || x[0] > x1 + eps || x[1] < y0 - eps || x[1] > y1 + eps || x[2] > z1 + eps {
            continue;
        }
        if node < order.len() {
            stack[top] = 2 * node;
            stack[top + 1] = 2 * node + 1;
            top += 2;
            continue;
        }
        let [a, b, c] = faces[order[node - order.len()]].map(|v| difference(p[v], x));
        let (u, v, w) = (b[0] * c[1] - b[1] * c[0], c[0] * a[1] - c[1] * a[0], a[0] * b[1] - a[1] * b[0]);
        let band = eps * ((x1 - x0) + (y1 - y0) + eps);
        if (u < -band || v < -band || w < -band) && (u > band || v > band || w > band) {
            continue;
        }
        if u.abs() <= band || v.abs() <= band || w.abs() <= band {
            return f64::NAN;
        }
        let above = u * a[2] + v * b[2] + w * c[2];
        if above.abs() <= eps * (u + v + w).abs() + band * (a[2].abs() + b[2].abs() + c[2].abs()) {
            return f64::NAN;
        }
        if (above > 0.0) == (u > 0.0) {
            sum += if u > 0.0 { 1.0 } else { -1.0 }
        }
    }
    sum
}

fn back([x, y, z]: Point) -> f64 {
    let r = x * x + y * y;
    let norm = (r + z * z).sqrt();
    if z > 0.0 { r / (norm + z) } else { norm - z }
}

#[unsafe(no_mangle)]
pub extern "C" fn turns(
    p: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    order: Given<usize>,
    n: usize,
    tree: Given<[f64; 6]>,
    edges: Given<[usize; 2]>,
    count: usize,
    points: Given<[f64; 3]>,
    size: usize,
    mut out: Filled<f64>,
) {
    let span = tree[1].iter().map(|v| v.abs()).fold(1.0, f64::max);
    let eps = 64.0 * f64::EPSILON * span;
    for (i, &x) in points[..size].iter().enumerate() {
        let hits = turn(&p, &faces, &order[..n], &tree, x, eps);
        let mut rim = 0.0;
        for edge in &edges[..count] {
            let [a, b] = edge.map(|j| difference(p[j], x));
            let area = a[1] * b[0] - a[0] * b[1];
            let base = back(a) * back(b) + a[0] * b[0] + a[1] * b[1];
            if area.abs() <= eps * (a[0].abs() + a[1].abs() + b[0].abs() + b[1].abs()) && base <= 0.0 {
                rim = f64::NAN;
                break;
            }
            rim += area.atan2(base);
        }
        out[i] = hits + rim / std::f64::consts::TAU;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rival(
    p: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    order: Given<usize>,
    tree: Given<[f64; 6]>,
    x: Given<[f64; 3]>,
    test: Given<usize>,
    face: Given<i64>,
    far: Given<f64>,
    reach: f64,
    mut next: Filled<i64>,
    mut weight: Filled<f64>,
    mut fold: Filled<i64>,
    mut amount: Filled<f64>,
) {
    let n = order.len();
    let mut stack = [1; 64];
    let span = tree[1].iter().map(|v| v.abs()).fold(1.0, f64::max);
    let slack = 16.0 * f64::EPSILON * span;
    for &i in test.iter() {
        let which = face[i];
        let origin = faces[which as usize];
        let point = x[i];
        let here = project(point, origin.map(|v| p[v]));
        let d = far[i];
        let ball = |side: f64| {
            let r = 4.0 * d / (3.0 + side);
            let far = d + (1.0 - side) * (reach - d);
            if far < r {
                (point, far + slack)
            } else {
                let center = from_fn(|j| point[j] + (point[j] - here[j]) * ((1.0 - side) / (3.0 + side)));
                (center, r + slack)
            }
        };
        let (mut center, mut until) = ball(0.0);
        let mut top = 1;
        stack[0] = 1;
        let mut second = -1_i64;
        let mut side = 0.0;
        let (mut crease, mut within) = (-1_i64, 0.0_f64);
        while top > 0 {
            top -= 1;
            let at = stack[top];
            if off(tree[at], center) > until * until {
                continue;
            }
            if at < n {
                stack[top] = 2 * at;
                stack[top + 1] = 2 * at + 1;
                top += 2;
                continue;
            }
            let k = order[at - n];
            let f = faces[k];
            if k as i64 == which {
                continue;
            }
            let q = project(point, f.map(|v| p[v]));
            let delta = difference(q, point);
            let gap = difference(here, q);
            let span = dot(gap, gap);
            let b = dot(delta, delta);
            if b >= reach * reach || span <= f64::EPSILON * d * d {
                continue;
            }
            let diff = 4.0 * (b - d * d).abs();
            let fraction = 1.0 - (diff / span).max((b.sqrt() - d) / (reach - d));
            if f.iter().any(|v| origin.contains(v)) {
                if fraction > within || (fraction == within && (k as i64) < crease) {
                    crease = k as i64;
                    within = fraction;
                }
            } else if fraction > side || (fraction == side && (k as i64) < second) {
                side = fraction;
                second = k as i64;
            }
            (center, until) = ball(side.min(within));
        }
        next[i] = second;
        weight[i] = side;
        fold[i] = crease;
        amount[i] = within;
    }
}

fn facing_share(cosine: f64, aside: &[f64; 2]) -> f64 {
    ((cosine - aside[0]) / (aside[1] - aside[0])).clamp(0.0, 1.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn share_pull(
    p: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    x: Given<[f64; 3]>,
    normal: Given<[f64; 3]>,
    second: Given<i64>,
    share: Given<f64>,
    aside: &[f64; 2],
    mut cosine: Filled<f64>,
    mut ratio: Filled<f64>,
) {
    for (at, &face) in second.iter().enumerate() {
        if face < 0 {
            continue;
        }
        let i = at % x.len();
        let delta = difference(project(x[i], faces[face as usize].map(|v| p[v])), x[i]);
        let [a, b, c] = from_fn(|j| delta[j] * normal[i][j]);
        let co = (a + b + c) / length(delta).max(1e-12);
        let side = share[at];
        let direct = cosine[at] * facing_share(cosine[at], aside);
        let other = side * (co * facing_share(co, aside));
        ratio[at] = other / (direct + other).max(1e-300);
        cosine[at] = (cosine[at] + side * co) / (1.0 + side);
    }
}

struct Layer {
    index: usize,
    distance: f64,
    hit: Point,
    spread: f64,
    fraction: f64,
    left: f64,
}

fn alongside(front: &Layer, back: &Layer, reach: f64) -> f64 {
    let a = front.distance;
    let b = back.distance;
    let delta = difference(front.hit, back.hit);
    let span = dot(delta, delta) + front.spread + back.spread;
    if span <= f64::EPSILON * a * a {
        return 0.0;
    }
    let gain = 1.0 - 4.0 * (b * b - a * a) / span;
    0.5 * gain.clamp(0.0, (reach - b) / (reach - a))
}

fn visible(layers: &mut [Layer], reach: f64, weight: &mut [f64]) {
    let mut shared = false;
    for i in 1..layers.len() {
        let (near, far) = layers.split_at_mut(i);
        let back = &mut far[0];
        for front in near {
            let swap = alongside(front, back, reach);
            shared |= swap > 0.0;
            front.left *= 1.0 - swap * back.fraction;
            back.left *= 1.0 - (1.0 - swap) * front.fraction;
        }
    }
    let scale = if shared && layers.len() > 2 {
        let mut clear = 1.0;
        let mut area = 0.0;
        let mut total = 0.0;
        for layer in layers.iter() {
            area += clear * layer.fraction;
            clear *= 1.0 - layer.fraction;
            total += layer.left * layer.fraction;
        }
        area / total
    } else {
        1.0
    };
    for layer in layers {
        weight[layer.index] *= layer.left * scale;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn exposure(
    p: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    x: Given<[f64; 3]>,
    nearest: Given<i64>,
    distances: Given<f64>,
    cosines: Given<f64>,
    order: Given<usize>,
    fold: Given<i64>,
    amount: Given<f64>,
    second: Given<i64>,
    share: Given<f64>,
    width: usize,
    reach: f64,
    aside: &[f64; 2],
    mut weight: Filled<f64>,
) {
    let mut layers = Vec::new();
    for i in 0..width {
        layers.clear();
        for index in (i..order.len()).step_by(width) {
            let at = order[index] * width + i;
            let d = distances[at];
            if d >= reach {
                break;
            }
            let co = cosines[at];
            if co <= aside[0] {
                continue;
            }
            let fraction = facing_share(co, aside);
            let near = ((reach - d) / (reach / 4.0)).min(1.0);
            let value = co * near * fraction;
            weight[index] = value;
            let triangle = faces[nearest[at] as usize].map(|v| p[v]);
            let mut hit = project(x[i], triangle);
            let mut spread = 0.0;
            for (which, weight) in [(&fold, &amount), (&second, &share)] {
                if !which.is_empty() && which[at] >= 0 {
                    let other = faces[which[at] as usize].map(|v| p[v]);
                    let delta = difference(project(x[i], other), hit);
                    let t = weight[at] / (1.0 + weight[at]);
                    spread = (1.0 - t) * (spread + t * dot(delta, delta));
                    hit = from_fn(|j| hit[j] + t * delta[j]);
                }
            }
            layers.push(Layer { index, distance: d, hit, spread, fraction, left: 1.0 });
        }
        if layers.len() > 1 {
            visible(&mut layers, reach, &mut weight);
        }
    }
}

fn until(held: &mut [(Point, usize)], order: &mut [usize], root: usize) {
    if held.len() == 1 {
        order[root - order.len()] = held[0].1;
        return;
    }
    let mut lo = held[0].0;
    let mut hi = lo;
    for &(x, _) in &held[1..] {
        for k in 0..3 {
            lo[k] = lo[k].min(x[k]);
            hi[k] = hi[k].max(x[k]);
        }
    }
    let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap();
    let half = held.len().next_power_of_two() / 2;
    let at = half.min(held.len() - half / 2);
    held.select_nth_unstable_by(at, |(x, i), (y, j)| x[axis].total_cmp(&y[axis]).then(i.cmp(j)));
    let (a, b) = held.split_at_mut(at);
    until(a, order, 2 * root);
    until(b, order, 2 * root + 1);
}

#[unsafe(no_mangle)]
pub extern "C" fn ordered(points: Given<[f64; 3]>, mut order: Filled<usize>) {
    if !points.is_empty() {
        let mut held: Vec<_> = points.iter().copied().zip(0..).collect();
        until(&mut held, &mut order, 1);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ring(faces: Given<[usize; 3]>, points: usize, width: usize, mut ring: Filled<usize>) {
    let mut star = vec![Vec::new(); points];
    for (i, face) in faces.iter().enumerate() {
        for &v in face {
            star[v].push(i);
        }
    }
    let mut near = Vec::new();
    for (i, (face, row)) in faces.iter().zip(ring.chunks_exact_mut(width)).enumerate() {
        near.clear();
        for &v in face {
            near.extend_from_slice(&star[v]);
        }
        near.sort_unstable();
        near.dedup();
        let k = width.min(near.len());
        row[..k].copy_from_slice(&near[..k]);
        row[k..].fill(i);
    }
}
