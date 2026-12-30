use crate::lanes::{Bytes, Singles, Table};
use crate::surface::{Patch, Place, Posed, SIDE, Shell};
use std::array::from_fn;

const FOUR: usize = 4;
const BLOCKS: usize = 4;
const WINDOW: i32 = 120;
pub const NONE: f32 = f32::INFINITY;
const SINGLE: f32 = 8e-7;
pub const NEARER: f32 = 2e-6;
pub const ALIKE: f32 = 2e-5;
const FLAT: f32 = 8.0;
const FINE: f32 = 2_500.0;
const AREA: f64 = 1e-12;
const OUTSIDE: f64 = 1e-9;
pub const UNITS: f64 = 1e7;

type Four = [f32; FOUR];
pub type Lines = [i16; 4];
pub type Look = [[f64; 4]; 3];

pub struct Reach {
    low: [f32; 3],
    high: [f32; 3],
}

impl Reach {
    pub fn near(&self, way: f32) -> f32 {
        (if way > 0.0 { self.low[2] } else { -self.high[2] }) - NEARER
    }
}

struct Near {
    points: [[[i8; SIDE]; FOUR]; 5],
    across: [[Four; SIDE]; 3],
    faces: [[Bytes; 5]; BLOCKS],
}

#[derive(Default)]
pub struct Raster {
    pub held: Vec<f32>,
    pub first: [i32; 2],
    pub wide: usize,
}

impl Raster {
    pub fn clear(&mut self, lines: Lines, held: f32) {
        let [i1, j1, i0, j0] = lines.map(i32::from);
        let (tall, wide) = ((i0 + i1 + 1).max(0) as usize, (j0 + j1 + 1).max(0) as usize + 2 * FOUR);
        (self.first, self.wide) = ([-i0, -j0], wide);
        self.held.clear();
        self.held.resize(tall * wide, held);
    }
}

pub struct Met {
    pub cell: usize,
    pub at: [i32; 2],
    pub face: u32,
    pub depth: f32,
    pub behind: bool,
    pub sure: bool,
}

pub struct View {
    pub kept: Vec<u32>,
    pub reaches: Vec<Reach>,
    at: Vec<[Four; 3]>,
    across: Vec<[Four; 3]>,
    near: Box<Near>,
    pub margin: f32,
}

impl View {
    pub fn new() -> Self {
        let (points, across) = ([[[0; SIDE]; FOUR]; 5], [[[0.0; FOUR]; SIDE]; 3]);
        Self {
            kept: Vec::new(),
            reaches: Vec::new(),
            at: Vec::new(),
            across: Vec::new(),
            near: Box::new(Near { points, across, faces: [[Bytes::all(0); 5]; BLOCKS] }),
            margin: 0.0,
        }
    }

    pub fn take(&mut self, posed: &Posed, shell: &Shell, kept: impl Iterator<Item = u32>) {
        self.kept.clear();
        self.kept.extend(kept);
        self.at.resize(self.at.len().max(shell.points.len() / FOUR), [[0.0; FOUR]; 3]);
        self.across.resize(self.at.len() + FOUR, [[0.0; FOUR]; 3]);
        let points = shell.points.as_chunks::<FOUR>().0;
        for patch in &self.kept {
            let own = shell.patches[*patch as usize].blocks();
            for (four, at) in points[own.clone()].iter().zip(&mut self.at[own]) {
                let [a, b, c, d] = four.map(|slot| posed.at[slot as usize].map(|k| k as f32));
                *at = from_fn(|k| [a[k], b[k], c[k], d[k]]);
            }
        }
    }

    pub fn project(&mut self, shell: &Shell, look: &Look) {
        let axes = look.map(|axis| axis.map(|k| k as f32));
        self.margin = SINGLE * (axes[0][0].powi(2) + axes[0][1].powi(2) + axes[0][2].powi(2)).sqrt();
        self.reaches.clear();
        for patch in &self.kept {
            let own = shell.patches[*patch as usize].blocks();
            let (mut low, mut high) = ([Singles::all(f32::INFINITY); 3], [Singles::all(f32::NEG_INFINITY); 3]);
            for (at, across) in self.at[own.clone()].iter().zip(&mut self.across[own]) {
                let [x, y, z] = [0, 1, 2].map(|k| Singles::of(&at[k]));
                let to = [0, 1, 2].map(|k| {
                    let [a, b, c, off] = axes[k];
                    Singles::all(off).plus_times(x, a).plus_times(y, b).plus_times(z, c)
                });
                low = [0, 1, 2].map(|k| low[k].lower(to[k]));
                high = [0, 1, 2].map(|k| high[k].higher(to[k]));
                (0..3).for_each(|k| to[k].put(&mut across[k]));
            }
            self.reaches.push(Reach { low: low.map(Singles::lowest), high: high.map(Singles::highest) });
        }
    }

    #[inline(always)]
    pub fn lines(&self, Reach { low: [u0, w0, _], high: [u1, w1, _] }: &Reach) -> Lines {
        [*u1, *w1, -u0, -w0].map(|at| (at + self.margin).floor() as i16)
    }

    #[inline(always)]
    pub fn draw(
        &mut self,
        shell: &Shell,
        patch: u32,
        near: f32,
        lines: Lines,
        way: f32,
        raster: &mut Raster,
        met: &mut impl FnMut(&mut f32, Met),
    ) {
        let [i1, j1, i0, j0] = lines.map(i32::from);
        for i0 in (-i0..=i1).step_by(WINDOW as usize) {
            for j0 in (-j0..=j1).step_by(WINDOW as usize) {
                let ends = [i1.min(i0 + WINDOW - 1), j1.min(j0 + WINDOW - 1)];
                self.window(shell, &shell.patches[patch as usize], near, [i0, j0], ends, way, raster, met);
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn window(
        &mut self,
        shell: &Shell,
        patch: &Patch,
        near: f32,
        [i0, j0]: [i32; 2],
        [i1, j1]: [i32; 2],
        way: f32,
        raster: &mut Raster,
        met: &mut impl FnMut(&mut f32, Met),
    ) {
        let (tall, wide, mut placed) = ((i1 - i0) as usize + 1, (j1 - j0) as usize + 1, false);
        let (limit, off) = (Singles::all(near), 8.0 * self.margin * (tall + wide) as f32);
        let (own, faces) = (&mut *self.near, &shell.faces[patch.faces.clone()]);
        let mut row = (i0 - raster.first[0]) as usize * raster.wide + (j0 - raster.first[1]) as usize;
        for i in 0..tall {
            let (start, held) = (row, &mut raster.held[row..][..wide + FOUR]);
            row += raster.wide;
            let mut rows = None;
            for from in (0..wide).step_by(FOUR) {
                let four = Singles::of(held[from..][..FOUR].try_into().unwrap());
                for lane in four.not_under(limit, (wide - from).min(FOUR)) {
                    if !placed {
                        let across = &self.across[patch.blocks().start..];
                        own.place(across, patch.points.len(), near, way, self.margin, [i0, j0]);
                        own.reach(faces);
                        placed = true;
                    }
                    let rows = rows.get_or_insert_with(|| own.row(i as i32));
                    let j = from + lane;
                    let held = &mut held[j];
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
                            let (depth, area) = own.depth(corners, lane, sides);
                            met(
                                held,
                                Met {
                                    cell: start + j,
                                    at,
                                    face: ((patch.faces.start + block) * SIDE + lane) as u32,
                                    depth: depth * way,
                                    behind: area * way > 0.0,
                                    sure: ((least >= off) | (most <= -off)) & (area.abs() > FLAT * off),
                                },
                            );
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

pub struct Exact {
    pub depth: i64,
    pub behind: bool,
    pub near: f32,
}

impl Exact {
    pub const NOTHING: Self = Self { depth: i64::MAX / 4, behind: false, near: NONE };

    #[cold]
    pub fn of(posed: &Posed, shell: &Shell, face: u32, look: &Look, way: f64, [i, j]: [i32; 2]) -> Self {
        let (block, lane) = (face as usize / SIDE, face as usize % SIDE);
        let patch = &shell.patches[shell.patches.partition_point(|patch| patch.faces.end <= block)];
        let corners = shell.faces[block].map(|corner| {
            let [x, y, z]: Place = posed.at[shell.points[patch.points.start + corner[lane] as usize] as usize];
            look.map(|[a, b, c, off]| x.mul_add(a, y.mul_add(b, z.mul_add(c, off))))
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
