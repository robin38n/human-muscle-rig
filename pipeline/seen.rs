use crate::handed::{higher, lower};
use crate::lanes::{Any, Bytes, Singles, Table};
use crate::surface::{Place, Posed, SIDE, Surface};
use std::array::from_fn;

const FOUR: usize = 4;
const BLOCKS: usize = 4;
const BUCKETS: usize = 256;
const WINDOW: i32 = 120;
const NONE: f32 = f32::INFINITY;
const SINGLE: f32 = 8e-7;
const NEARER: f32 = 2e-6;
const ALIKE: f32 = 2e-5;
const FLAT: f32 = 8.0;
const FINE: f32 = 2_500.0;
const AREA: f64 = 1e-12;
const OUTSIDE: f64 = 1e-9;
const UNITS: f64 = 1e7;

type Four = [f32; FOUR];
type Lines = [i16; 4];

pub type Look = [[f64; 3]; 3];
pub type Ways = [f64; 2];

struct Reach {
    low: [f32; 3],
    high: [f32; 3],
}

#[derive(Clone, Copy)]
struct Shown {
    patch: u32,
    bucket: u32,
    near: f32,
    lines: Lines,
}

struct Near {
    points: [[[i8; SIDE]; FOUR]; 5],
    across: [[Four; SIDE]; 3],
    faces: [[Bytes; 5]; BLOCKS],
}

pub struct Eye {
    at: Vec<[Four; 3]>,
    across: Vec<[Four; 3]>,
    reaches: Vec<Reach>,
    shown: Vec<Shown>,
    turn: Vec<u32>,
    patch: Box<Near>,
    nearest: Vec<f32>,
    face: Vec<u32>,
    first: [i32; 2],
    wide: usize,
    margin: f32,
}

fn wider(a: Lines, b: Lines) -> Lines {
    from_fn(|k| higher(a[k], b[k]))
}

impl Eye {
    pub fn new() -> Self {
        let (points, across) = ([[[0; SIDE]; FOUR]; 5], [[[0.0; FOUR]; SIDE]; 3]);
        Self {
            at: Vec::new(),
            across: Vec::new(),
            reaches: Vec::new(),
            shown: Vec::new(),
            turn: Vec::new(),
            patch: Box::new(Near { points, across, faces: [[Bytes::all(0); 5]; BLOCKS] }),
            nearest: Vec::new(),
            face: Vec::new(),
            first: [0; 2],
            wide: 0,
            margin: 0.0,
        }
    }

    pub fn see(&mut self, posed: &Posed, surface: &Surface, looks: &[Look], ways: &[Ways]) -> [i64; 2] {
        self.at.clear();
        self.at.extend(surface.points.as_chunks::<FOUR>().0.iter().map(|four| {
            let [a, b, c, d] = four.map(|slot| posed.at[slot as usize].map(|k| k as f32));
            from_fn(|k| [a[k], b[k], c[k], d[k]])
        }));
        let mut sum = [0; 2];
        for (axes, ways) in looks.iter().zip(ways) {
            self.project(surface, axes);
            for way in ways.iter().filter(|way| **way != 0.0) {
                self.sort(*way as f32);
                for n in 0..self.turn.len() {
                    let shown = self.shown[self.turn[n] as usize];
                    if !self.hidden(&shown) {
                        self.draw(posed, surface, &shown, axes, *way);
                    }
                }
                for (nearest, face) in self.nearest.iter().zip(&self.face) {
                    sum[0] += i64::from((*nearest != NONE) as u32 & face);
                    sum[1] += i64::from(*nearest != NONE);
                }
            }
        }
        sum
    }

    fn project(&mut self, surface: &Surface, look: &Look) {
        let axes = look.map(|axis| axis.map(|k| k as f32));
        self.margin = SINGLE * (axes[0][0].powi(2) + axes[0][1].powi(2) + axes[0][2].powi(2)).sqrt();
        self.across.resize(self.at.len() + FOUR, [[0.0; FOUR]; 3]);
        self.reaches.clear();
        for patch in &surface.patches {
            let own = patch.points.start / FOUR..patch.points.end / FOUR;
            let (mut low, mut high) = ([Singles::all(f32::INFINITY); 3], [Singles::all(f32::NEG_INFINITY); 3]);
            for (at, across) in self.at[own.clone()].iter().zip(&mut self.across[own]) {
                let [x, y, z] = [0, 1, 2].map(|k| Singles::of(&at[k]));
                let to = [0, 1, 2].map(|k| {
                    let [a, b, c] = axes[k];
                    x.times(a).plus_times(y, b).plus_times(z, c)
                });
                low = [0, 1, 2].map(|k| low[k].lower(to[k]));
                high = [0, 1, 2].map(|k| high[k].higher(to[k]));
                (0..3).for_each(|k| to[k].put(&mut across[k]));
            }
            self.reaches.push(Reach { low: low.map(Singles::lowest), high: high.map(Singles::highest) });
        }
    }

    fn sort(&mut self, way: f32) {
        self.shown.clear();
        let (mut all, mut least, mut most) = ([i16::MIN; 4], f32::INFINITY, f32::NEG_INFINITY);
        for (patch, Reach { low: [u0, w0, z0], high: [u1, w1, z1] }) in self.reaches.iter().enumerate() {
            let near = if way > 0.0 { *z0 } else { -z1 } - NEARER;
            let lines = [*u1, *w1, -u0, -w0].map(|at| (at + self.margin).floor() as i16);
            if (lines[0] + lines[2]) | (lines[1] + lines[3]) >= 0 {
                (all, least, most) = (wider(all, lines), lower(near, least), higher(near, most));
                self.shown.push(Shown { patch: patch as u32, bucket: 0, near, lines });
            }
        }
        let scale = (BUCKETS - 1) as f32 / (most - least).max(1e-3);
        let mut ends = [0u32; BUCKETS + 1];
        for shown in &mut self.shown {
            shown.bucket = ((shown.near - least) * scale) as u32 % BUCKETS as u32;
            ends[shown.bucket as usize + 1] += 1;
        }
        (0..BUCKETS).for_each(|k| ends[k + 1] += ends[k]);
        self.turn.resize(self.shown.len(), 0);
        for (n, shown) in self.shown.iter().enumerate() {
            let at = &mut ends[shown.bucket as usize];
            self.turn[*at as usize] = n as u32;
            *at += 1;
        }
        let [i1, j1, i0, j0] = all.map(i32::from);
        let (tall, wide) = ((i0 + i1 + 1).max(0) as usize, (j0 + j1 + 1).max(0) as usize + 2 * FOUR);
        (self.first, self.wide) = ([-i0, -j0], wide);
        self.nearest.clear();
        self.nearest.resize(tall * wide, NONE);
        self.face.clear();
        self.face.resize(tall * wide, 0);
    }

    #[inline(always)]
    fn hidden(&self, Shown { near, lines, .. }: &Shown) -> bool {
        let [i1, j1, i0, j0] = lines.map(i32::from);
        let (tall, wide, near) = ((i0 + i1) as usize + 1, (j0 + j1) as usize + 1, Singles::all(*near));
        let (mut row, mut open) =
            ((-i0 - self.first[0]) as usize * self.wide + (-j0 - self.first[1]) as usize, Any::none());
        let last = Any::first(wide - (wide - 1) / FOUR * FOUR);
        for _ in 0..tall {
            let row_of = &self.nearest[row..][..wide.next_multiple_of(FOUR)];
            let (end, before) = row_of.as_chunks::<FOUR>().0.split_last().unwrap();
            for held in before {
                open = open.or(Singles::of(held).at_least(near));
            }
            open = open.or(Singles::of(end).at_least(near).and(last));
            row += self.wide;
        }
        !open.any()
    }

    fn draw(&mut self, posed: &Posed, surface: &Surface, shown: &Shown, axes: &Look, way: f64) {
        let [i1, j1, i0, j0] = shown.lines.map(i32::from);
        for i0 in (-i0..=i1).step_by(WINDOW as usize) {
            for j0 in (-j0..=j1).step_by(WINDOW as usize) {
                let ends = [i1.min(i0 + WINDOW - 1), j1.min(j0 + WINDOW - 1)];
                self.window(posed, surface, shown, [i0, j0], ends, axes, way);
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn window(
        &mut self,
        posed: &Posed,
        surface: &Surface,
        shown: &Shown,
        [i0, j0]: [i32; 2],
        [i1, j1]: [i32; 2],
        axes: &Look,
        way: f64,
    ) {
        let (patch, near, mut placed) = (&surface.patches[shown.patch as usize], shown.near, false);
        let (tall, wide) = ((i1 - i0) as usize + 1, (j1 - j0) as usize + 1);
        let (limit, off) = (Singles::all(near), 8.0 * self.margin * (tall + wide) as f32);
        let (own, faces) = (&mut *self.patch, &surface.faces[patch.faces.clone()]);
        let mut row = (i0 - self.first[0]) as usize * self.wide + (j0 - self.first[1]) as usize;
        for i in 0..tall {
            let (held, by) = (&mut self.nearest[row..][..wide + FOUR], &mut self.face[row..][..wide]);
            row += self.wide;
            let mut rows = None;
            for from in (0..wide).step_by(FOUR) {
                let four = Singles::of(held[from..][..FOUR].try_into().unwrap());
                for lane in four.not_under(limit, (wide - from).min(FOUR)) {
                    if !placed {
                        let across = &self.across[patch.points.start / FOUR..];
                        own.place(across, patch.points.len(), near, way as f32, self.margin, [i0, j0]);
                        own.reach(faces);
                        placed = true;
                    }
                    let rows = rows.get_or_insert_with(|| own.row(i as i32));
                    let j = from + lane;
                    let (held, by) = (&mut held[j], &mut by[j]);
                    let behind = -((*held - near) * FINE).min(126.0) as i32 - 2;
                    let least = [j as i32, -(j as i32), behind].map(|k| Bytes::all(k as i8));
                    let at = [i0 + i as i32, j0 + j as i32];
                    for (block, corners) in faces.iter().enumerate() {
                        let [_, w, _, under, behind] = own.faces[block];
                        let within =
                            w.at_least(least[0]).both(under.at_least(least[1])).both(behind.at_least(least[2]));
                        for lane in rows[block].both(within).which() {
                            let sides = own.sides(corners, lane, at.map(|k| k as f32));
                            let (least, most) = (sides.lowest(), sides.highest());
                            if (least < -off) & (most > off) {
                                continue;
                            }
                            let id = ((patch.faces.start + block) * SIDE + lane) as u32 * 2;
                            let (depth, area) = own.depth(corners, lane, sides);
                            let depth = depth * way as f32;
                            if ((least >= off) | (most <= -off)) & (area.abs() > FLAT * off) {
                                if depth > *held + ALIKE {
                                    continue;
                                }
                                if depth < *held - ALIKE {
                                    (*held, *by) = (depth, id + u32::from(area * way as f32 > 0.0));
                                    continue;
                                }
                            }
                            let exact = |face: u32| Exact::of(posed, surface, face, axes, way, at);
                            let (one, other) = (exact(id), if *held == NONE { Exact::NOTHING } else { exact(*by) });
                            if one.depth * 2 + i64::from(one.behind) < other.depth * 2 + i64::from(other.behind) {
                                (*held, *by) = (one.near, id + u32::from(one.behind));
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Near {
    #[inline(always)]
    fn place(&mut self, across: &[[Four; 3]], points: usize, near: f32, way: f32, margin: f32, [i0, j0]: [i32; 2]) {
        let (i0, j0, nearer) = (i0 as f32, j0 as f32, Singles::all((near + NEARER) * FINE));
        let ends = [margin - i0, margin - j0, margin + i0, margin + j0].map(Singles::all);
        for (n, block) in across.as_chunks::<FOUR>().0.iter().enumerate().take(points.div_ceil(SIDE)) {
            let [u, w, z] = [0, 1, 2].map(|axis| [0, 1, 2, 3].map(|k| Singles::of(&block[k][axis])));
            let planes = [
                u.map(|u| u.plus(ends[0])),
                w.map(|w| w.plus(ends[1])),
                u.map(|u| ends[2].less(u)),
                w.map(|w| ends[3].less(w)),
                z.map(|z| nearer.plus_times(z, -FINE * way)),
            ];
            for (plane, row) in planes.into_iter().zip(&mut self.points) {
                Bytes::narrowed(plane.map(Singles::floor)).put(&mut row[n]);
            }
            for (axis, row) in [u, w, z].into_iter().zip(&mut self.across) {
                axis.into_iter().zip(&mut row[n * FOUR..]).for_each(|(from, to)| from.put(to));
            }
        }
    }

    #[inline(always)]
    fn reach(&mut self, faces: &[[[u8; SIDE]; 3]]) {
        for (plane, points) in self.points.iter().enumerate() {
            let points = Table::of(points);
            for ([a, b, c], reach) in faces.iter().zip(&mut self.faces) {
                reach[plane] = points.at(a).higher(points.at(b)).higher(points.at(c));
            }
        }
    }

    #[inline(always)]
    fn row(&self, i: i32) -> [Bytes; BLOCKS] {
        let (least, most) = (Bytes::all(i as i8), Bytes::all(-i as i8));
        self.faces.map(|[u, _, under, ..]| u.at_least(least).both(under.at_least(most)))
    }

    #[inline(always)]
    fn of(&self, axis: usize, corners: &[[u8; SIDE]; 3], lane: usize) -> Singles {
        let row = self.across[axis].as_flattened();
        let [a, b, c] = [0, 1, 2].map(|k| row[(corners[k][lane] as usize) % row.len()]);
        Singles::of(&[a, b, c, a])
    }

    #[inline(always)]
    fn sides(&self, corners: &[[u8; SIDE]; 3], lane: usize, [i, j]: [f32; 2]) -> Singles {
        let u = self.of(0, corners, lane).less(Singles::all(i));
        let w = self.of(1, corners, lane).less(Singles::all(j));
        u.times_all(w.next()).less_times(u.next(), w)
    }

    #[inline(always)]
    fn depth(&self, corners: &[[u8; SIDE]; 3], lane: usize, sides: Singles) -> (f32, f32) {
        let area = sides.sum_of_three();
        (sides.times_all(self.of(2, corners, lane).next().next()).sum_of_three() / area, area)
    }
}

struct Exact {
    depth: i64,
    behind: bool,
    near: f32,
}

impl Exact {
    const NOTHING: Self = Self { depth: i64::MAX / 4, behind: false, near: NONE };

    #[cold]
    fn of(posed: &Posed, surface: &Surface, face: u32, axes: &Look, way: f64, [i, j]: [i32; 2]) -> Self {
        let (block, lane) = (face as usize / 2 / SIDE, face as usize / 2 % SIDE);
        let patch = &surface.patches[surface.patches.partition_point(|patch| patch.faces.end <= block)];
        let corners = surface.faces[block].map(|corner| {
            let [x, y, z]: Place = posed.at[surface.points[patch.points.start + corner[lane] as usize] as usize];
            axes.map(|axis| z.mul_add(axis[2], y.mul_add(axis[1], x * axis[0])))
        });
        let [[u0, w0, z0], [u1, w1, z1], [u2, w2, z2]] = corners;
        let (e0u, e0w, e1u, e1w) = (u1 - u0, w1 - w0, u2 - u0, w2 - w0);
        let (area, qu, qw) = (e0u * e1w - e0w * e1u, f64::from(i) - u0, f64::from(j) - w0);
        let (b, c) = ((qu * e1w - qw * e1u) / area, (e0u * qw - e0w * qu) / area);
        if (area.abs() <= AREA) | (b < -OUTSIDE) | (c < -OUTSIDE) | (b + c > 1.0 + OUTSIDE) {
            return Self::NOTHING;
        }
        let depth = (z0 + b * (z1 - z0) + c * (z2 - z0)) * way;
        Self { depth: (depth * UNITS).round_ties_even() as i64, behind: area * way > 0.0, near: depth as f32 }
    }
}
