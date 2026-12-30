use crate::handed::{higher, lower};
use crate::lanes::{Any, Bytes, Singles, Table};
use crate::seen::Ways;
use crate::surface::{MOST, Patch, Place, Posed, SIDE, Shell};
use crate::view::{Exact, Look, NONE, UNITS};
use std::array::from_fn;

const FOUR: usize = 4;
const WIDE: i32 = 120;
const ROUNDED: f32 = 4e-7;
const LOOSE: f32 = 1e-6;
const HALF: f32 = 1e-5;
const FLAT: f32 = 8.0;
const STEPS: f32 = 2_500.0;
const PACKED: f32 = 126.0;
const BUCKETS: usize = 256;
const UNSURE: i16 = 400;
const THIN: f32 = 1e-4;

type Four = [f32; FOUR];
type Cell = [i32; 2];

#[derive(Clone, Copy)]
struct Reach {
    from: Cell,
    to: Cell,
    near: [f32; 2],
    far: [f32; 2],
}

#[derive(Clone, Copy, PartialEq)]
enum Drawn {
    Seen,
    Likely,
    All,
}

impl Reach {
    #[inline(always)]
    fn of(low: Four, high: Four, margin: f32) -> Self {
        let from = [0, 1].map(|k| -((margin - low[k]).floor() as i32));
        let to = [0, 1].map(|k| (margin + high[k]).floor() as i32);
        Self { from, to, near: [low[2] - 2.0 * HALF, -high[2] - 2.0 * HALF], far: [high[2], -low[2]] }
    }

    #[inline(always)]
    fn ends(&self, back: [bool; 2]) -> [f32; 2] {
        from_fn(|way| if back[way] { self.near[way] } else { self.far[way] })
    }

    #[inline(always)]
    fn empty(&self) -> bool {
        (self.from[0] > self.to[0]) | (self.from[1] > self.to[1])
    }
}

struct Open {
    from: [usize; 2],
    to: [usize; 2],
}

#[derive(Default)]
struct Grid {
    near: [Vec<f32>; 2],
    first: Cell,
    wide: usize,
}

impl Grid {
    #[inline(always)]
    fn cell(&self, [i, j]: Cell) -> usize {
        (i - self.first[0]) as usize * self.wide + (j - self.first[1]) as usize
    }

    #[inline(always)]
    fn open(&self, start: usize, [tall, wide]: [usize; 2], near: [f32; 2], ways: usize) -> bool {
        let last = Any::first(wide - (wide - 1) / FOUR * FOUR);
        self.near.iter().zip(near).take(ways).any(|(held, near)| {
            let near = Singles::all(near);
            (0..tall).any(|i| {
                let row = held[start + i * self.wide..][..wide.next_multiple_of(FOUR)].as_chunks::<FOUR>().0;
                let (end, before) = row.split_last().unwrap();
                let open = Singles::of(end).at_least(near).and(last);
                before.iter().fold(open, |open, four| open.or(Singles::of(four).at_least(near))).any()
            })
        })
    }

    #[inline(always)]
    fn open_ones(&self, [i0, j0]: [usize; 2], [i1, j1]: [usize; 2], near: [f32; 2], ways: usize) -> Option<Open> {
        let mut open = Open { from: [usize::MAX; 2], to: [0; 2] };
        for i in i0..=i1 {
            for (held, near) in self.near.iter().zip(near).take(ways) {
                let row = &held[i * self.wide + j0..][..j1 - j0 + 1];
                for n in (0..row.len()).filter(|n| row[*n] >= near) {
                    let at = [i, j0 + n];
                    open.from = from_fn(|k| open.from[k].min(at[k]));
                    open.to = from_fn(|k| open.to[k].max(at[k]));
                }
            }
        }
        (open.from[0] != usize::MAX).then_some(open)
    }

    fn tile(&self, tiles: &mut Self, [i, j]: [usize; 2], ways: usize) {
        let start = (i * self.wide + j) * FOUR;
        for (held, tiles_of) in self.near.iter().zip(&mut tiles.near).take(ways) {
            let furthest = (0..FOUR).fold(Singles::all(-NONE), |most, row| {
                most.higher(Singles::of(held[start + row * self.wide..].first_chunk().unwrap()))
            });
            tiles_of[i * tiles.wide + j] = furthest.highest();
        }
    }

    fn tiled(&self, tiles: &mut Self, ways: usize) {
        tiles.wide = self.wide / FOUR;
        let tall = self.near[0].len() / self.wide.max(1) / FOUR;
        tiles.near.iter_mut().for_each(|near| near.resize(tall * tiles.wide + FOUR, -NONE));
        for i in 0..tall {
            (0..tiles.wide).for_each(|j| self.tile(tiles, [i, j], ways));
        }
    }
}

struct Flat {
    corners: [Four; MOST],
    across: [[Four; 3]; MOST / FOUR],
    planes: [[[i8; SIDE]; FOUR]; 6],
}

struct Sight<'a> {
    posed: &'a Posed<'a>,
    shell: &'a Shell,
    look: Look,
    axes: [Four; 3],
    whole: Cell,
    depth: f64,
    fine: f32,
    slip: f32,
    ways: usize,
    facing: [i8; 3],
}

impl<'a> Sight<'a> {
    fn of(
        posed: &'a Posed,
        shell: &'a Shell,
        look: Look,
        axes: [Four; 3],
        whole: Cell,
        depth: f64,
        span: f32,
        ways: usize,
    ) -> Self {
        let [u, w, _] = axes;
        let fine = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let facing = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
        let long = (facing[0] * facing[0] + facing[1] * facing[1] + facing[2] * facing[2]).sqrt();
        let facing = facing.map(|k| (k / long * PACKED).round() as i8);
        Self { posed, shell, look, axes, whole, depth, fine, slip: ROUNDED * span.max(0.5), ways, facing }
    }
}

pub struct Closer {
    at: Vec<[Four; 3]>,
    around: Vec<[Four; 2]>,
    normals: Vec<[[i8; SIDE]; 3]>,
    middle: Place,
    span: f32,
    reaches: Vec<Reach>,
    flat: Box<Flat>,
    grid: Grid,
    tiles: Grid,
    face: [Vec<u32>; 2],
    unsure: Vec<Unsure>,
    order: Vec<(u32, f32)>,
    turn: Vec<u32>,
}

impl Closer {
    pub fn new(shell: &Shell) -> Self {
        let (corners, across) = ([[0.0; FOUR]; MOST], [[[0.0; FOUR]; 3]; MOST / FOUR]);
        Self {
            at: vec![[[0.0; FOUR]; 3]; shell.points.len() / FOUR],
            around: vec![[[0.0; FOUR]; 2]; shell.patches.len()],
            normals: vec![[[0; SIDE]; 3]; shell.faces.len()],
            middle: [0.0; 3],
            span: 0.0,
            reaches: Vec::new(),
            flat: Box::new(Flat { corners, across, planes: [[[0; SIDE]; FOUR]; 6] }),
            grid: Grid::default(),
            tiles: Grid::default(),
            face: [Vec::new(), Vec::new()],
            unsure: Vec::new(),
            order: Vec::new(),
            turn: Vec::new(),
        }
    }

    pub fn take(&mut self, posed: &Posed, shell: &Shell) {
        let points = shell.points.as_chunks::<FOUR>().0;
        let ends = posed.at.iter().fold([[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]], |[low, high], at| {
            [from_fn(|k| lower(low[k], at[k])), from_fn(|k| higher(high[k], at[k]))]
        });
        self.middle = from_fn(|k| (ends[0][k] + ends[1][k]) / 2.0);
        self.span = (0..3).map(|k| (ends[1][k] - ends[0][k]).powi(2)).sum::<f64>().sqrt() as f32 / 2.0;
        for (patch, around) in shell.patches.iter().zip(&mut self.around) {
            let (mut low, mut high) = ([Singles::all(NONE); 3], [Singles::all(-NONE); 3]);
            for (four, at) in points[patch.blocks()].iter().zip(&mut self.at[patch.blocks()]) {
                let [a, b, c, d] = four.map(|slot| {
                    let at = &posed.at[slot as usize];
                    [0, 1, 2].map(|k| (at[k] - self.middle[k]) as f32)
                });
                *at = from_fn(|k| [a[k], b[k], c[k], d[k]]);
                let at = [0, 1, 2].map(|k| Singles::of(&at[k]));
                low = [0, 1, 2].map(|k| low[k].lower(at[k]));
                high = [0, 1, 2].map(|k| high[k].higher(at[k]));
            }
            let (low, high) = (low.map(Singles::lowest), high.map(Singles::highest));
            let [x, y, z] = [0, 1, 2].map(|k| (low[k] + high[k]) / 2.0);
            let half = [0, 1, 2].map(|k| (high[k] - low[k]) / 2.0 + LOOSE);
            *around = [[x, y, z, 1.0], [half[0], half[1], half[2], 0.0]];
            for (at, corners) in self.at[patch.blocks()].iter().zip(self.flat.corners.as_chunks_mut::<FOUR>().0) {
                let [x, y, z] = [0, 1, 2].map(|k| Singles::of(&at[k]));
                Singles::put_crossed([x, y, z, x], corners);
            }
            for (block, normals) in shell.faces[patch.faces.clone()].iter().zip(&mut self.normals[patch.faces.clone()])
            {
                pack(&self.flat.corners, block, normals);
            }
        }
    }

    pub fn see(
        &mut self,
        posed: &Posed,
        shell: &Shell,
        looks: &[[[f64; 3]; 3]],
        ways: &[Ways],
        seen: &[Vec<u32>],
    ) -> [i64; 2] {
        let mut sum = [0; 2];
        for ((look, ways), shown) in looks.iter().zip(ways).zip(seen) {
            let look = look.map(|[a, b, c]| [a, b, c, 0.0]);
            let off = look.map(|[a, b, c, _]| a * self.middle[0] + b * self.middle[1] + c * self.middle[2]);
            let whole = [off[0].floor(), off[1].floor()];
            let mut axes = look.map(|axis| axis.map(|k| k as f32));
            (axes[0][3], axes[1][3], axes[2][3]) = ((off[0] - whole[0]) as f32, (off[1] - whole[1]) as f32, 0.0);
            let ways = ways.iter().filter(|way| **way != 0.0).count();
            let sight = Sight::of(posed, shell, look, axes, whole.map(|k| k as i32), off[2], self.span, ways);
            self.reach(&sight);
            for (patch, blocks) in shown.iter().enumerate().filter(|(_, blocks)| **blocks != 0) {
                if !self.reaches[patch].empty() {
                    self.draw(&sight, &shell.patches[patch], *blocks, self.reaches[patch], Drawn::Seen);
                }
            }
            self.settle(&sight);
            self.rest(&sight, shown, Drawn::Likely);
            let hit = self.grid.near[0].iter().filter(|held| **held != NONE).count() as i64;
            if self.doubted(ways) {
                self.rest(&sight, shown, Drawn::All);
            }
            for way in 0..ways {
                let behind = self.face[way].iter().fold(0, |sum, face| sum + (face & 1));
                sum = [sum[0] + i64::from(behind), sum[1] + hit];
            }
        }
        sum
    }

    fn rest(&mut self, sight: &Sight, shown: &[u32], drawn: Drawn) {
        self.grid.tiled(&mut self.tiles, sight.ways);
        self.order.clear();
        let mut least = [NONE; 2];
        for (patch, own) in sight.shell.patches.iter().enumerate() {
            let reach = &self.reaches[patch];
            let blocks = self.left(own, shown[patch], drawn);
            if blocks != 0 && !reach.empty() && self.open(sight, reach.from, reach.to, reach.near) {
                self.order.push((patch as u32, 0.0));
                least = from_fn(|way| lower(least[way], reach.near[way]));
            }
        }
        for (patch, off) in &mut self.order {
            let near = &self.reaches[*patch as usize].near;
            *off = near.iter().zip(least).take(sight.ways).fold(NONE, |off, (near, least)| lower(off, near - least));
        }
        self.sort();
        for n in 0..self.turn.len() {
            let patch = self.turn[n] as usize;
            let (own, reach) = (&sight.shell.patches[patch], self.reaches[patch]);
            if self.open(sight, reach.from, reach.to, reach.near) {
                self.draw(sight, own, self.left(own, shown[patch], drawn), reach, drawn);
            }
        }
        self.settle(sight);
    }

    fn settle(&mut self, sight: &Sight) {
        for Unsure { face, cell, way } in std::mem::take(&mut self.unsure) {
            let (cell, way) = (cell as usize, way as usize);
            let (near, by) = (&mut self.grid.near[way][cell], &mut self.face[way][cell]);
            let at = [cell / self.grid.wide, cell % self.grid.wide];
            let at = from_fn(|k| at[k] as i32 + self.grid.first[k] + sight.whole[k]);
            let sign = [1.0, -1.0][way];
            let exact = |face: u32| Exact::of(sight.posed, sight.shell, face, &sight.look, sign, at);
            let one = exact(face);
            let depth = (one.depth as f64 / UNITS - sign * sight.depth) as f32;
            if one.near == NONE || *near == -NONE || depth > *near + 2.0 * HALF {
                continue;
            }
            if depth >= *near - 2.0 * HALF {
                let other = exact(*by / 2);
                if one.depth * 2 + i64::from(one.behind) >= other.depth * 2 + i64::from(other.behind) {
                    continue;
                }
            }
            (*near, *by) = (depth, face * 2 + u32::from(one.behind));
        }
    }

    fn left(&self, patch: &Patch, shown: u32, drawn: Drawn) -> u32 {
        !(if drawn == Drawn::All { 0 } else { shown }) & ((1 << patch.faces.len()) - 1)
    }

    fn sort(&mut self) {
        let most = self.order.iter().fold(1e-3, |most, (_, off)| higher(most, *off));
        let bucket = |off: f32| (off / most * (BUCKETS - 1) as f32) as usize % BUCKETS;
        let mut ends = [0u32; BUCKETS + 1];
        self.order.iter().for_each(|(_, off)| ends[bucket(*off) + 1] += 1);
        (0..BUCKETS).for_each(|k| ends[k + 1] += ends[k]);
        self.turn.clear();
        self.turn.resize(self.order.len(), 0);
        for (patch, off) in &self.order {
            let at = &mut ends[bucket(*off)];
            self.turn[*at as usize] = *patch;
            *at += 1;
        }
    }

    fn doubted(&mut self, ways: usize) -> bool {
        let mut any = 0;
        for (near, face) in self.grid.near.iter_mut().zip(&self.face).take(ways) {
            any |= face.iter().fold(0, |any, face| any | face & 1);
            for (near, face) in near.iter_mut().zip(face) {
                *near = if face & 1 == 1 { *near } else { -NONE };
            }
        }
        any == 1
    }

    fn reach(&mut self, sight: &Sight) {
        let ([u, w, z], margin) = (sight.axes, sight.slip * sight.fine);
        let ways: [Four; 4] = from_fn(|k| [u[k], w[k], z[k], 0.0]);
        let ways = ways.each_ref().map(Singles::of);
        let sizes = ways.map(Singles::size);
        self.reaches.clear();
        self.reaches.extend(self.around.iter().map(|[at, half]| {
            let middle = ways[3].plus_times(ways[0], at[0]).plus_times(ways[1], at[1]).plus_times(ways[2], at[2]);
            let half = sizes[0].times(half[0]).plus_times(sizes[1], half[1]).plus_times(sizes[2], half[2]);
            let (mut low, mut high) = ([0.0; FOUR], [0.0; FOUR]);
            middle.less(half).put(&mut low);
            middle.plus(half).put(&mut high);
            Reach::of(low, high, 2.0 * margin)
        }));
        let (mut from, mut to) = ([i32::MAX / 2; 2], [i32::MIN / 2; 2]);
        for reach in self.reaches.iter().filter(|reach| !reach.empty()) {
            from = from_fn(|k| from[k].min(reach.from[k]));
            to = from_fn(|k| to[k].max(reach.to[k]));
        }
        let [tall, wide] = [0, 1].map(|k| ((to[k] - from[k] + 1).max(0) as usize).next_multiple_of(FOUR));
        (self.grid.first, self.grid.wide) = (from, wide + FOUR);
        let cells = tall * self.grid.wide;
        for (near, face) in self.grid.near.iter_mut().zip(&mut self.face).take(sight.ways) {
            near.clear();
            near.resize(cells, NONE);
            face.clear();
            face.resize(cells, 0);
        }
    }

    #[inline(always)]
    fn open(&self, sight: &Sight, from: Cell, to: Cell, near: [f32; 2]) -> bool {
        let [i0, j0] = [0, 1].map(|k| (from[k] - self.grid.first[k]) as usize / FOUR);
        let [i1, j1] = [0, 1].map(|k| (to[k] - self.grid.first[k]) as usize / FOUR);
        self.tiles.open(i0 * self.tiles.wide + j0, [i1 - i0 + 1, j1 - j0 + 1], near, sight.ways)
    }

    fn draw(&mut self, sight: &Sight, patch: &Patch, blocks: u32, loose: Reach, drawn: Drawn) {
        let margin = sight.slip * sight.fine;
        let mut back = [[Bytes::all(-1); 2]; 4];
        if drawn == Drawn::Likely {
            for (n, back) in back.iter_mut().enumerate().filter(|(n, _)| blocks >> n & 1 == 1) {
                *back = Bytes::toward(&self.normals[patch.faces.start + n], sight.facing, UNSURE);
            }
            let any = |way: usize| (0..patch.faces.len()).any(|n| blocks >> n & 1 == 1 && back[n][way].any());
            let (reach, any) = (loose, [any(0), any(1)]);
            if !self.open(sight, reach.from, reach.to, reach.ends(any)) {
                return;
            }
        }
        let reach = self.flat.project(sight, &self.at[patch.blocks()], margin);
        if reach.empty() || !(drawn == Drawn::Seen || self.open(sight, reach.from, reach.to, reach.near)) {
            return;
        }
        if (0..2).any(|k| reach.to[k] - reach.from[k] >= WIDE) {
            return self.draw_wide(sight, patch, blocks, margin);
        }
        self.flat.quantise(patch.points.len(), &reach, margin);
        let tables = self.flat.planes.each_ref().map(Table::of);
        for (n, corners) in sight.shell.faces[patch.faces.clone()].iter().enumerate() {
            if blocks >> n & 1 == 0 {
                continue;
            }
            let [a, b, c] = corners;
            let ends = tables.each_ref().map(|table| table.at(a).higher(table.at(b)).higher(table.at(c)));
            let [i1, i0, j1, j0, ahead, behind] = ends;
            let none = Bytes::all(0);
            let mut met = i1.plus(i0).at_least(none).both(j1.plus(j0).at_least(none));
            let back = back[n];
            let lowest = |k: usize| tables[k].at(a).lower(tables[k].at(b)).lower(tables[k].at(c));
            let (mut from, mut to, mut cast) = (reach.from, reach.to, false);
            if drawn != Drawn::Seen {
                let ends = [ahead, behind];
                let ends =
                    from_fn(
                        |way| {
                            if drawn == Drawn::All { ends[way] } else { back[way].either(ends[way], lowest(4 + way)) }
                        },
                    );
                let [ahead, behind]: [Bytes; 2] = ends;
                let most = |ends: Bytes| met.or_least(ends).highest();
                to = [reach.from[0] + most(i1), reach.from[1] + most(j1)];
                from = [reach.from[0] - most(i0), reach.from[1] - most(j0)];
                let near = [ahead, behind].map(|ends| -((most(ends) + 1) as f32) / STEPS);
                let near = [near[0] + reach.near[0], near[1] + reach.near[1]];
                if from[0] > to[0] || from[1] > to[1] {
                    continue;
                }
                let [first, last] = [from, to].map(|at| from_fn(|k| (at[k] - self.grid.first[k]) as usize / FOUR));
                let Some(open) = self.tiles.open_ones(first, last, near, sight.ways) else { continue };
                let cells = |at: usize, k: usize| at as i32 * FOUR as i32 + self.grid.first[k] - reach.from[k];
                let bound = |line: i32| Bytes::all(line.clamp(-127, 127) as i8);
                let [low, high] =
                    [[0, 1].map(|k| cells(open.from[k], k)), [0, 1].map(|k| cells(open.to[k] + 1, k) - 1)];
                met = met.both(i1.at_least(bound(low[0]))).both(j1.at_least(bound(low[1])));
                met = met.both(i0.at_least(bound(-high[0]))).both(j0.at_least(bound(-high[1])));
            }
            let mut behind = [[0; SIDE]; 2];
            back.into_iter().zip(&mut behind).for_each(|(from, to)| from.put(to));
            let mut lines = [[0; SIDE]; 4];
            [i1, i0, j1, j0].into_iter().zip(&mut lines).for_each(|(from, to)| from.put(to));
            for lane in met.which().take_while(|lane| n * SIDE + lane < patch.many) {
                let lane = lane % SIDE;
                let [i1, i0, j1, j0] = [&lines[0], &lines[1], &lines[2], &lines[3]].map(|line| i32::from(line[lane]));
                let from = [reach.from[0] - i0, reach.from[1] - j0];
                let three = [a, b, c].map(|corner| corner[lane]);
                let face = ((patch.faces.start + n) * SIDE + lane) as u32;
                let size = [(i1 + i0 + 1) as usize, (j1 + j0 + 1) as usize];
                let back = (drawn != Drawn::Seen).then(|| [behind[0][lane] < 0, behind[1][lane] < 0]);
                cast |= self.cover(sight, face, three, from, size, back);
            }
            if cast && drawn != Drawn::Seen {
                self.settle(sight);
                let [ends, first] = [to, from].map(|at| from_fn(|k| (at[k] - self.grid.first[k]) as usize / FOUR));
                let ([i1, j1], [i0, j0]): ([usize; 2], [usize; 2]) = (ends, first);
                for i in i0..=i1 {
                    (j0..=j1).for_each(|j| self.grid.tile(&mut self.tiles, [i, j], sight.ways));
                }
            }
        }
    }

    #[cold]
    fn draw_wide(&mut self, sight: &Sight, patch: &Patch, blocks: u32, margin: f32) {
        for n in (0..patch.many).filter(|n| blocks >> (n / SIDE) & 1 == 1) {
            let corners = &sight.shell.faces[patch.faces.start + n / SIDE];
            let three = corners.each_ref().map(|corner| corner[n % SIDE]);
            let at = three.map(|corner| self.flat.corners[corner as usize % MOST]);
            let ends = |k: usize, way: f32| at.iter().map(|at| (margin + at[k] * way).floor() as i32).max().unwrap();
            let (from, to) = ([-ends(0, -1.0), -ends(1, -1.0)], [ends(0, 1.0), ends(1, 1.0)]);
            if from[0] <= to[0] && from[1] <= to[1] {
                let size = [0, 1].map(|k| (to[k] - from[k]) as usize + 1);
                self.cover(sight, (patch.faces.start * SIDE + n) as u32, three, from, size, None);
            }
        }
    }

    #[inline(always)]
    fn cover(
        &mut self,
        sight: &Sight,
        face: u32,
        three: [u8; 3],
        from: Cell,
        size: [usize; 2],
        back: Option<[bool; 2]>,
    ) -> bool {
        let three = three.map(|corner| &self.flat.corners[corner as usize % MOST]);
        let start = self.grid.cell(from);
        let open = back.is_none_or(|back| {
            let [a, b, c] = three;
            let near = |k: usize| a[k].min(b[k]).min(c[k]) - 2.0 * HALF;
            let far = |k: usize| a[k].max(b[k]).max(c[k]);
            let [ahead, behind] = [0, 1].map(|way| if back[way] { near(2 + way) } else { far(2 + way) });
            self.grid.open(start, size, [ahead, behind], sight.ways)
        });
        if open {
            let cast = Cast::of(sight, face, three, from, size);
            cast.onto(sight.ways, start, size, &mut self.grid, &mut self.face, &mut self.unsure);
        }
        open
    }
}

impl Flat {
    #[inline(always)]
    fn project(&mut self, sight: &Sight, at: &[[Four; 3]], margin: f32) -> Reach {
        let (mut low, mut high) = ([Singles::all(NONE); 3], [Singles::all(-NONE); 3]);
        for ((at, corners), across) in at.iter().zip(self.corners.as_chunks_mut::<FOUR>().0).zip(&mut self.across) {
            let [x, y, z] = [0, 1, 2].map(|k| Singles::of(&at[k]));
            let to =
                sight.axes.map(|[a, b, c, off]| Singles::all(off).plus_times(x, a).plus_times(y, b).plus_times(z, c));
            low = [0, 1, 2].map(|k| low[k].lower(to[k]));
            high = [0, 1, 2].map(|k| high[k].higher(to[k]));
            to.into_iter().zip(across).for_each(|(from, to)| from.put(to));
            Singles::put_crossed([to[0], to[1], to[2], Singles::all(0.0).less(to[2])], corners);
        }
        let ([u0, w0, z0], [u1, w1, z1]) = (low.map(Singles::lowest), high.map(Singles::highest));
        Reach::of([u0, w0, z0, 0.0], [u1, w1, z1, 0.0], margin)
    }

    #[inline(always)]
    fn quantise(&mut self, points: usize, reach: &Reach, margin: f32) {
        let [i, j] = reach.from.map(|k| k as f32);
        let off = [margin - i, margin + i, margin - j, margin + j].map(Singles::all);
        let [ahead, behind] = reach.near.map(|near| Singles::all(near * STEPS));
        for (n, four) in self.across.as_chunks::<FOUR>().0.iter().enumerate().take(points.div_ceil(SIDE)) {
            let [u, w, z] = [0, 1, 2].map(|axis| [0, 1, 2, 3].map(|k| Singles::of(&four[k][axis])));
            let planes = [
                u.map(|u| off[0].plus(u)),
                u.map(|u| off[1].less(u)),
                w.map(|w| off[2].plus(w)),
                w.map(|w| off[3].less(w)),
                z.map(|z| ahead.plus_times(z, -STEPS)),
                z.map(|z| behind.plus_times(z, STEPS)),
            ];
            for (plane, row) in planes.into_iter().zip(&mut self.planes) {
                Bytes::narrowed(plane.map(Singles::floor)).put(&mut row[n]);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Unsure {
    face: u32,
    cell: u32,
    way: u32,
}

struct Cast {
    face: u32,
    ahead: bool,
    off: f32,
    slip: [f32; 2],
    sides: [f32; FOUR],
    down: [f32; FOUR],
    along: [f32; FOUR],
    depth: [f32; 3],
}

impl Cast {
    #[inline(always)]
    fn of(sight: &Sight, face: u32, [a, b, c]: [&Four; 3], from: Cell, [tall, wide]: [usize; 2]) -> Self {
        let [u, w, across] = Singles::corners([a, b, c].map(Singles::of));
        let (u, w) = (u.less(Singles::all(from[0] as f32)), w.less(Singles::all(from[1] as f32)));
        let (un, wn) = (u.next(), w.next());
        let sides = u.times_all(wn).less_times(un, w);
        let area = sides.sum_of_three();
        let ahead = area > 0.0;
        let (way, area) = (if ahead { 1.0 } else { -1.0 }, area.abs());
        let off = 4.0 * sight.slip * sight.fine * (tall + wide) as f32;
        let (sides, down, along) = (sides.times(way), w.less(wn).times(way), un.less(u).times(way));
        let clear = area > FLAT * off;
        let depths = across.less(Singles::all(a[2])).times(1.0 / area);
        let [depth, deeper, further] = [sides, down, along].map(|k| k.times_all(depths).sum_of_three());
        let slip = 2.0 * sight.slip * (1.0 + sight.fine * (deeper.abs() + further.abs())) + HALF;
        let mut own = Self {
            face,
            ahead,
            off: if clear { off } else { NONE },
            slip: [if clear && slip <= 2.0 * HALF { slip } else { NONE }, if clear { slip } else { NONE }],
            sides: [0.0; FOUR],
            down: [0.0; FOUR],
            along: [0.0; FOUR],
            depth: [a[2] + depth, deeper, further],
        };
        sides.put(&mut own.sides);
        down.put(&mut own.down);
        along.put(&mut own.along);
        own
    }

    #[inline(always)]
    fn onto(
        &self,
        ways: usize,
        start: usize,
        [tall, wide]: [usize; 2],
        grid: &mut Grid,
        face: &mut [Vec<u32>; 2],
        unsure: &mut Vec<Unsure>,
    ) {
        let steps = Singles::of(&[0.0, 1.0, 2.0, 3.0]);
        let along = [0, 1, 2].map(|k| steps.times(self.along[k]));
        let deeper = steps.times(self.depth[2]);
        let (off, least_off) = (Singles::all(self.off), Singles::all(-self.off));
        let [nearer, further] = self.slip.map(Singles::all);
        for i in 0..tall {
            let row: [f32; 3] = from_fn(|k| (i as f32).mul_add(self.down[k], self.sides[k]));
            let depth = (i as f32).mul_add(self.depth[1], self.depth[0]);
            for j in (0..wide).step_by(FOUR) {
                let first = |k: usize| Singles::all((j as f32).mul_add(self.along[k], row[k])).plus(along[k]);
                let least = first(0).lower(first(1)).lower(first(2));
                let maybe = least.at_least(least_off);
                if !maybe.any() {
                    continue;
                }
                let (within, cell) = (least.at_least(off), start + i * grid.wide + j);
                let depths = Singles::all((j as f32).mul_add(self.depth[2], depth)).plus(deeper);
                for way in 0..ways {
                    let depths = if way == 0 { depths } else { depths.times(-1.0) };
                    let near: &mut [f32; FOUR] = grid.near[way][cell..].first_chunk_mut().unwrap();
                    let by: &mut [u32; FOUR] = face[way][cell..].first_chunk_mut().unwrap();
                    let held = Singles::of(near);
                    let sure = within.and(depths.plus(nearer).below(held));
                    let beyond = held.plus(further).below(depths);
                    if sure.any() {
                        sure.either(depths, held).put(near);
                        sure.mark(self.face * 2 + u32::from(self.ahead == (way == 0)), by);
                    }
                    let left = maybe.but(sure.or(beyond)).which();
                    unsure.extend(left.map(|lane| Unsure {
                        face: self.face,
                        cell: (cell + lane) as u32,
                        way: way as u32,
                    }));
                }
            }
        }
    }
}

fn pack(corners: &[Four; MOST], block: &[[u8; SIDE]; 3], normals: &mut [[i8; SIDE]; 3]) {
    let mut wide = [[Singles::all(0.0); FOUR]; 3];
    for n in 0..FOUR {
        let four = |of: &[u8; SIDE]| {
            Singles::crossed([0, 1, 2, 3].map(|k| Singles::of(&corners[of[FOUR * n + k] as usize % MOST])))
        };
        let [a, b, c] = [four(&block[0]), four(&block[1]), four(&block[2])];
        let (b, c) = ([0, 1, 2].map(|k| b[k].less(a[k])), [0, 1, 2].map(|k| c[k].less(a[k])));
        let [x, y, z] = [[1, 2], [2, 0], [0, 1]].map(|[k, l]| b[k].times_all(c[l]).less_times(b[l], c[k]));
        let squared = |[x, y, z]: [Singles; 3]| x.times_all(x).plus_product(y, y).plus_product(z, z);
        let long = squared([x, y, z]).root();
        let edge = squared(b).higher(squared(c)).root().times(2.0 * THIN);
        let thick = long.at_least(edge);
        for (k, wide) in [x, y, z].into_iter().zip(&mut wide) {
            wide[n] = thick.either(k.over(long).times(PACKED), Singles::all(0.0));
        }
    }
    wide.into_iter().zip(normals).for_each(|(wide, own)| Bytes::narrowed(wide.map(Singles::round)).put(own));
}
