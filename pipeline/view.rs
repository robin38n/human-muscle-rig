use crate::lanes::{Any, Bytes, Singles, Table};
use crate::surface::{MOST, Patch, Place, Posed, SIDE, Shell};
use std::array::from_fn;

const FOUR: usize = 4;
const PAIRS: usize = 256;
const BLOCKS: usize = 4;
const WINDOW: i32 = 120;
pub const NONE: f32 = f32::INFINITY;
const SINGLE: f32 = 8e-7;
pub const NEARER: f32 = 2e-6;
pub const ALIKE: f32 = 2e-5;
const HALF: f32 = 1e-5;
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
    corners: [Four; MOST],
    lines: [Vec<[Bytes; BLOCKS]>; 2],
    open: Vec<[u8; 2]>,
    asked: Vec<Asked>,
    pairs: Pairs,
}

#[derive(Clone, Copy, Default)]
struct Asked {
    faces: u64,
    cell: u32,
    at: [f32; 2],
}

struct Pairs {
    many: usize,
    face: [u8; PAIRS],
    cell: [u32; PAIRS],
    at: [[f32; PAIRS]; 2],
    kept: [u8; PAIRS + 1],
    sure: [u32; PAIRS],
    behind: [u32; PAIRS],
    depth: [f32; PAIRS],
}

struct Measured {
    outside: Any,
    sure: Any,
    behind: Any,
    depth: Singles,
}

#[derive(Default)]
pub struct Raster {
    pub held: Vec<f32>,
    pub first: [i32; 2],
    pub wide: usize,
}

impl Raster {
    fn cell(&self, [i, j]: [i32; 2]) -> usize {
        (i - self.first[0]) as usize * self.wide + (j - self.first[1]) as usize
    }

    #[inline(always)]
    fn open(&self, start: usize, [tall, wide]: [usize; 2], near: f32) -> bool {
        let (near, last) = (Singles::all(near), Any::first(wide - (wide - 1) / FOUR * FOUR));
        let open = (0..tall).fold(Any::none(), |open, i| {
            let row = &self.held[start + i * self.wide..][..wide.next_multiple_of(FOUR)];
            let (end, before) = row.as_chunks::<FOUR>().0.split_last().unwrap();
            let end = Singles::of(end).at_least(near).and(last);
            before.iter().fold(open.or(end), |open, four| open.or(Singles::of(four).at_least(near)))
        });
        open.any()
    }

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
        let pairs = Pairs {
            many: 0,
            face: [0; PAIRS],
            cell: [0; PAIRS],
            at: [[0.0; PAIRS]; 2],
            kept: [0; PAIRS + 1],
            sure: [0; PAIRS],
            behind: [0; PAIRS],
            depth: [0.0; PAIRS],
        };
        Self {
            kept: Vec::new(),
            reaches: Vec::new(),
            at: Vec::new(),
            across: Vec::new(),
            near: Box::new(Near {
                points: [[[0; SIDE]; FOUR]; 5],
                corners: [[0.0; FOUR]; MOST],
                lines: [Vec::new(), Vec::new()],
                open: Vec::new(),
                asked: Vec::new(),
                pairs,
            }),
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
        let (tall, wide) = ((i1 - i0) as usize + 1, (j1 - j0) as usize + 1);
        let start = raster.cell([i0, j0]);
        if !raster.open(start, [tall, wide], near) {
            return;
        }
        let (own, faces) = (&mut *self.near, &shell.faces[patch.faces.clone()]);
        own.place(&self.across[patch.blocks().start..], patch.points.len(), near, way, self.margin, [i0, j0]);
        let none = Bytes::all(-1);
        let mut reaches = [[none; BLOCKS]; 5];
        for (plane, reach) in own.points.iter().zip(&mut reaches) {
            let plane = Table::of(plane);
            for ([a, b, c], reach) in faces.iter().zip(reach) {
                *reach = plane.at(a).higher(plane.at(b)).higher(plane.at(c));
            }
        }
        let [i1, j1, i0n, j0n, nearer] = &reaches;
        let size = |[a, b]: [&[Bytes; BLOCKS]; 2]| from_fn::<_, BLOCKS, _>(|n| a[n].plus(b[n]));
        let [down, across] = [size([i1, i0n]), size([j1, j0n])];
        let highest = |each: [Bytes; BLOCKS]| each.into_iter().reduce(Bytes::higher).unwrap().highest();
        let size = highest(from_fn(|n| down[n].higher(none).plus(across[n].higher(none))));
        let beyond = highest(from_fn(|n| i1[n].higher(j1[n]).higher(i0n[n]).higher(j0n[n]))).max(size);
        let size = if beyond == i32::from(i8::MAX) { f32::INFINITY } else { (size + 2) as f32 };
        let within = |low: &[Bytes; BLOCKS], high: &[Bytes; BLOCKS], line: usize| -> [Bytes; BLOCKS] {
            let (least, most) = (Bytes::all(line as i8), Bytes::all(-(line as i8)));
            from_fn(|n| high[n].at_least(least).both(low[n].at_least(most)))
        };
        let [rows, along] = &mut own.lines;
        for (lines, low, high, many) in
            [(&mut *rows, i0n, i1, tall), (&mut *along, j0n, j1, wide.next_multiple_of(FOUR))]
        {
            lines.clear();
            lines.extend((0..many).map(|line| within(low, high, line)));
        }
        let cells = tall * wide.next_multiple_of(FOUR) + 1;
        own.open.resize(cells.max(own.open.len()), [0; 2]);
        own.asked.resize(cells.max(own.asked.len()), Asked::default());
        let (mut open, mut many) = (0, 0);
        for i in 0..tall {
            let row = &raster.held[start + i * raster.wide..][..wide.next_multiple_of(FOUR)];
            for (n, four) in row.as_chunks::<FOUR>().0.iter().enumerate() {
                for (lane, is_open) in Singles::of(four).at_least(Singles::all(near)).ones().into_iter().enumerate() {
                    own.open[open] = [i as u8, (n * FOUR + lane) as u8];
                    open += is_open as usize;
                }
            }
        }
        for [i, j] in &own.open[..open] {
            let (i, j) = (usize::from(*i), usize::from(*j));
            let cell = start + i * raster.wide + j;
            let (row, along) = (&rows[i], &along[j]);
            let behind = Bytes::all((-(((raster.held[cell] - near) * FINE).min(126.0) as i32) - 2) as i8);
            let faces = Bytes::bits(from_fn(|n| row[n].both(along[n]).both(nearer[n].at_least(behind))));
            let at = [(i0 + i as i32) as f32, (j0 + j as i32) as f32];
            own.asked[many] = Asked { faces, cell: cell as u32, at };
            many += usize::from(faces != 0);
        }
        let (mut n, mut asked) = (0, own.asked[0]);
        while n < many {
            own.pairs.push(asked.faces.trailing_zeros() as u8, &asked);
            asked.faces &= asked.faces - 1;
            n += usize::from(asked.faces == 0);
            let next = own.asked[n];
            asked = if asked.faces == 0 { next } else { asked };
            if own.pairs.many == PAIRS {
                own.settle(faces, patch.faces.start, size, self.margin, way, raster, met);
            }
        }
        own.settle(faces, patch.faces.start, size, self.margin, way, raster, met);
    }
}

impl Pairs {
    #[inline(always)]
    fn push(&mut self, face: u8, asked: &Asked) {
        let n = self.many % PAIRS;
        (self.face[n], self.cell[n]) = (face, asked.cell);
        (self.at[0][n], self.at[1][n]) = (asked.at[0], asked.at[1]);
        self.many += 1;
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
            for k in 0..FOUR {
                Singles::put_crossed(
                    [u[k], w[k], z[k], z[k]],
                    self.corners[n * SIDE + k * FOUR..].first_chunk_mut().unwrap(),
                );
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn settle(
        &mut self,
        faces: &[[[u8; SIDE]; 3]],
        first: usize,
        size: f32,
        margin: f32,
        way: f32,
        raster: &mut Raster,
        met: &mut impl FnMut(&mut f32, Met),
    ) {
        let many = std::mem::take(&mut self.pairs.many);
        self.pairs.face[many..many.next_multiple_of(FOUR)].fill(0);
        let mut left = 0;
        for from in (0..many).step_by(FOUR) {
            let Measured { outside, sure, behind, depth } = self.measured(faces, from, size, margin);
            let own = &mut self.pairs;
            *own.sure[from..].first_chunk_mut::<FOUR>().unwrap() = sure.ones();
            *own.behind[from..].first_chunk_mut::<FOUR>().unwrap() = behind.ones();
            depth.times(way).put(own.depth[from..].first_chunk_mut().unwrap());
            let inside = Any::first(FOUR).but(outside).ones();
            for (lane, inside) in inside.into_iter().enumerate() {
                own.kept[left] = (from + lane) as u8;
                left += inside as usize;
            }
        }
        let own = &self.pairs;
        for n in own.kept[..left].iter().map(|n| usize::from(*n)).filter(|n| *n < many) {
            let (cell, at) = (own.cell[n] as usize, [own.at[0][n] as i32, own.at[1][n] as i32]);
            let face = (first * SIDE + usize::from(own.face[n])) as u32;
            let (depth, behind, sure) = (own.depth[n], (own.behind[n] == 1) == (way > 0.0), own.sure[n] == 1);
            met(&mut raster.held[cell], Met { cell, at, face, depth, behind, sure });
        }
    }

    #[inline(always)]
    fn measured(&self, faces: &[[[u8; SIDE]; 3]], from: usize, size: f32, margin: f32) -> Measured {
        let four: &[u8; FOUR] = self.pairs.face[from..].first_chunk().unwrap();
        let corner = |k: usize| {
            Singles::crossed(four.map(|face| {
                let corner = faces[usize::from(face) / SIDE][k][usize::from(face) % SIDE];
                Singles::of(&self.corners[usize::from(corner) % MOST])
            }))
        };
        let [i, j] = self.pairs.at.each_ref().map(|at| Singles::of(at[from..].first_chunk().unwrap()));
        let [[ua, wa, za, _], [ub, wb, zb, _], [uc, wc, zc, _]] = [corner(0), corner(1), corner(2)];
        let ([ua, ub, uc], [wa, wb, wc]) = ([ua, ub, uc].map(|u| u.less(i)), [wa, wb, wc].map(|w| w.less(j)));
        let of_a = ub.times_all(wc).less_times(uc, wb);
        let of_b = uc.times_all(wa).less_times(ua, wc);
        let of_c = ua.times_all(wb).less_times(ub, wa);
        let area = of_a.plus(of_b).plus(of_c);
        let (least, most) = (of_a.lower(of_b).lower(of_c), of_a.higher(of_b).higher(of_c));
        let (off, zero) = (4.0 * margin * size, Singles::all(0.0));
        let (over, under) = (Singles::all(off), Singles::all(-off));
        let (zb, zc) = (zb.less(za), zc.less(za));
        let depth = za.plus(of_b.times_all(zb).plus_product(of_c, zc).over(area));
        let down = wc.less(wa).times_all(zb).plus_product(wa.less(wb), zc).over(area).size();
        let along = ua.less(uc).times_all(zb).plus_product(ub.less(ua), zc).over(area).size();
        let slip = Singles::all(NEARER).plus_times(down.plus(along), margin);
        Measured {
            outside: least.below(under).and(over.below(most)),
            sure: least.at_least(over).or(under.at_least(most)).and(slip.below(Singles::all(HALF))),
            behind: zero.below(area),
            depth,
        }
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
        let patch = &shell.patches[shell.owner[block] as usize];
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
