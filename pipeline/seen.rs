use crate::handed::{higher, lower};
use crate::lanes::{Any, Singles};
use crate::surface::{Posed, SIDE, Shell};
use crate::view::{ALIKE, Exact, Lines, Look, Met, NONE, Raster, View};
use std::array::from_fn;

const FOUR: usize = 4;
const BUCKETS: usize = 256;

pub type Ways = [f64; 2];

#[derive(Clone, Copy)]
struct Shown {
    patch: u32,
    bucket: u32,
    near: f32,
    lines: Lines,
}

pub struct Eye {
    view: View,
    shown: Vec<Shown>,
    turn: Vec<u32>,
    nearest: Raster,
    face: Vec<u32>,
    pub blocks: Vec<Vec<u32>>,
}

fn wider(a: Lines, b: Lines) -> Lines {
    from_fn(|k| higher(a[k], b[k]))
}

impl Eye {
    pub fn new() -> Self {
        let (view, nearest) = (View::new(), Raster::default());
        Self { view, shown: Vec::new(), turn: Vec::new(), nearest, face: Vec::new(), blocks: Vec::new() }
    }

    pub fn see(&mut self, posed: &Posed, shell: &Shell, looks: &[[[f64; 3]; 3]], ways: &[Ways]) -> [i64; 2] {
        self.view.take(posed, shell, 0..shell.patches.len() as u32);
        let mut sum = [0; 2];
        self.blocks.resize_with(looks.len(), Vec::new);
        for (n, (look, ways)) in looks.iter().zip(ways).enumerate() {
            self.blocks[n].clear();
            self.blocks[n].resize(shell.patches.len(), 0);
            let look = look.map(|[a, b, c]| [a, b, c, 0.0]);
            self.view.project(shell, &look);
            for way in ways.iter().filter(|way| **way != 0.0) {
                self.sort(*way as f32);
                for n in 0..self.turn.len() {
                    let shown = self.shown[self.turn[n] as usize];
                    if !self.hidden(&shown) {
                        self.draw(posed, shell, &shown, &look, *way);
                    }
                }
                for (_, face) in self.nearest.held.iter().zip(&self.face).filter(|(nearest, _)| **nearest != NONE) {
                    let (block, behind) = (*face as usize / (2 * SIDE), face & 1);
                    let patch = shell.owner[block] as usize;
                    self.blocks[n][patch] |= 1 << (block - shell.patches[patch].faces.start);
                    sum = [sum[0] + i64::from(behind), sum[1] + 1];
                }
            }
        }
        sum
    }

    fn sort(&mut self, way: f32) {
        self.shown.clear();
        let (mut all, mut least, mut most) = ([i16::MIN; 4], f32::INFINITY, f32::NEG_INFINITY);
        for (patch, reach) in self.view.reaches.iter().enumerate() {
            let (near, lines) = (reach.near(way), self.view.lines(reach));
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
        self.nearest.clear(all, NONE);
        self.face.clear();
        self.face.resize(self.nearest.held.len(), 0);
    }

    #[inline(always)]
    fn hidden(&self, Shown { near, lines, .. }: &Shown) -> bool {
        let [i1, j1, i0, j0] = lines.map(i32::from);
        let (tall, wide, near) = ((i0 + i1) as usize + 1, (j0 + j1) as usize + 1, Singles::all(*near));
        let (mut row, mut open) = (
            (-i0 - self.nearest.first[0]) as usize * self.nearest.wide + (-j0 - self.nearest.first[1]) as usize,
            Any::none(),
        );
        let last = Any::first(wide - (wide - 1) / FOUR * FOUR);
        for _ in 0..tall {
            let row_of = &self.nearest.held[row..][..wide.next_multiple_of(FOUR)];
            let (end, before) = row_of.as_chunks::<FOUR>().0.split_last().unwrap();
            for held in before {
                open = open.or(Singles::of(held).at_least(near));
            }
            open = open.or(Singles::of(end).at_least(near).and(last));
            row += self.nearest.wide;
        }
        !open.any()
    }

    fn draw(&mut self, posed: &Posed, shell: &Shell, shown: &Shown, look: &Look, way: f64) {
        let Self { view, nearest, face: by, .. } = self;
        let mut met = |held: &mut f32, met: Met| {
            let (by, id) = (&mut by[met.cell], met.face * 2);
            if met.sure {
                if met.depth > *held + ALIKE {
                    return;
                }
                if met.depth < *held - ALIKE {
                    (*held, *by) = (met.depth, id + u32::from(met.behind));
                    return;
                }
            }
            let exact = |face: u32| Exact::of(posed, shell, face, look, way, met.at);
            let (one, other) = (exact(met.face), if *held == NONE { Exact::NOTHING } else { exact(*by / 2) });
            if one.depth * 2 + i64::from(one.behind) < other.depth * 2 + i64::from(other.behind) {
                (*held, *by) = (one.near, id + u32::from(one.behind));
            }
        };
        view.draw(shell, shown.patch, shown.near, shown.lines, way as f32, nearest, &mut met);
    }
}
