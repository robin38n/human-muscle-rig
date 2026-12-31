use crate::crossings::{Crossing, EVERYWHERE, Points};
use crate::handed::{higher, lower};
use crate::lanes::Singles;
use crate::surface::{Boxes, Matrix, Place, Posed, Reach, Rest, Shell, Surface, apart, dot, split};
use crate::view::{ALIKE, Exact, Lines, Met, Raster, UNITS, View};
use std::array::from_fn;
use std::ops::Range;

const FOUR: usize = 4;
const GROUP: usize = 16;
const TILE: usize = 8;
const MARGIN: f32 = 1e-5;
const NONE: u32 = u32::MAX;
const CLOSED: f32 = f32::NEG_INFINITY;

pub struct Laid<'a> {
    pub own: &'a [usize],
    pub inner: &'a [usize],
    pub home: &'a [usize],
    pub away: &'a [f64],
    pub under: &'a [usize],
    pub faces: &'a [[usize; 3]],
    pub below: &'a [[usize; 3]],
    pub hides: &'a [[usize; 3]],
}

struct Leaf {
    cluster: u32,
    slots: Range<usize>,
}

struct Inner {
    slot: u32,
    away: f64,
}

struct Sheet {
    clusters: Vec<u32>,
    inner: Vec<Inner>,
    home: Vec<[u32; 2]>,
    leaves: Vec<Leaf>,
    slots: Vec<u32>,
    shows: Option<Shows>,
}

struct Shows {
    slots: Vec<u32>,
    seen: Vec<u32>,
    faces: Vec<[usize; 3]>,
    own: usize,
    below: Shell,
    clusters: Vec<u32>,
    of_patch: Vec<Range<usize>>,
}

pub struct Sheets {
    pub trunk: usize,
    pub position: Place,
    pub looks: Vec<[Place; 3]>,
    pub ways: Vec<[f64; 2]>,
    pub through: f64,
    sheets: Vec<Sheet>,
}

struct Own {
    next: u32,
    face: u32,
    depth: i64,
    late: bool,
}

pub struct Space {
    reaches: Vec<Option<Reach>>,
    last: Vec<Vec<[u32; 2]>>,
    view: View,
    raster: Raster,
    across: Vec<f64>,
    met: Vec<Crossing>,
    own: Vec<Own>,
    latest: Vec<u32>,
    tiles: Vec<f32>,
}

fn around(reaches: impl Iterator<Item = Reach>) -> Reach {
    reaches.fold(Reach::nothing(), Reach::and)
}

fn in_fours(reaches: &[Reach]) -> Vec<Boxes> {
    let four = |four: &[Reach]| Boxes::of(&from_fn(|n| four.get(n).copied().unwrap_or(Reach::nothing())));
    reaches.chunks(FOUR).map(four).collect()
}

fn near(boxes: &[Boxes], from: Reach, limit: f32) -> impl Iterator<Item = usize> {
    let (spread, limit) = (from.spread(), Singles::all(limit));
    boxes
        .iter()
        .enumerate()
        .flat_map(move |(n, boxes)| boxes.off(&spread).below(limit).which().map(move |lane| n * FOUR + lane))
}

impl Sheets {
    pub fn new(trunk: usize, position: Place, looks: &[[Place; 3]], ways: &[[f64; 2]], through: f64) -> Self {
        Self { trunk, position, looks: looks.to_vec(), ways: ways.to_vec(), through, sheets: Vec::new() }
    }

    pub fn add(&mut self, rest: &Rest, surface: &Surface, laid: &Laid) {
        let slot = |point: &usize| surface.slot[*point];
        let mut under: Vec<u32> = laid.under.iter().map(slot).collect();
        under.sort_unstable();
        let held: Vec<&[u32]> = under.chunk_by(|a, b| surface.cluster_of(*a) == surface.cluster_of(*b)).collect();
        let mut order: Vec<u32> = (0..held.len() as u32).collect();
        let (mut leaves, mut slots) = (Vec::new(), Vec::new());
        let middle = |n: u32| rest.points[surface.point[held[n as usize][0] as usize] as usize];
        split(&mut order, GROUP, f64::INFINITY, &middle, &mut |some| {
            for same in some.iter().map(|n| held[*n as usize]) {
                let from = slots.len();
                slots.extend(same);
                leaves.push(Leaf { cluster: surface.cluster_of(same[0]), slots: from..slots.len() });
            }
            leaves.resize_with(leaves.len().next_multiple_of(GROUP), || Leaf { cluster: NONE, slots: 0..0 });
        });
        let mut leaf_of = vec![NONE; surface.slots()];
        for (n, leaf) in leaves.iter().enumerate() {
            slots[leaf.slots.clone()].iter().for_each(|slot| leaf_of[*slot as usize] = n as u32);
        }
        let inner = laid.inner.iter().zip(laid.away).map(|(point, away)| Inner { slot: slot(point), away: *away });
        let home = laid.home.iter().map(slot).map(|slot| [slot, leaf_of[slot as usize]]);
        self.sheets.push(Sheet {
            clusters: surface.clusters_of(laid.own.iter().map(slot)),
            inner: inner.collect(),
            home: home.collect(),
            leaves,
            slots,
            shows: (!laid.faces.is_empty()).then(|| Shows::new(rest, surface, laid)),
        });
        self.settle(surface);
    }

    pub fn count(&self) -> usize {
        self.sheets.len()
    }

    fn settle(&mut self, surface: &Surface) {
        let still: Vec<Matrix> = vec![from_fn(|r| from_fn(|c| f64::from(u8::from(r == c)))); surface.joints()];
        let (mut space, mut posed) = (self.space(surface), Posed::new(surface));
        posed.turn(&still);
        let looks = self.looks_from(&still[0]);
        let sheet = self.sheets.last_mut().unwrap();
        posed.pose_all(&sheet.clusters);
        if let Some(shows) = &mut sheet.shows {
            let mut late = vec![false; shows.faces.len()];
            shows.cast(&mut posed, &mut space, &looks, &self.ways, self.through, |own| {
                own.iter().for_each(|own| late[own.face as usize] |= own.late)
            });
            shows.own -= late.iter().filter(|late| **late).count();
            let mut late = late.into_iter();
            shows.faces.retain(|_| !late.next().unwrap());
        }
    }

    pub fn space(&self, surface: &Surface) -> Space {
        Space {
            reaches: vec![None; surface.count()],
            last: self.sheets.iter().map(|sheet| sheet.home.clone()).collect(),
            view: View::new(),
            raster: Raster::default(),
            across: Vec::new(),
            met: Vec::new(),
            own: Vec::new(),
            latest: Vec::new(),
            tiles: Vec::new(),
        }
    }

    fn looks_from(&self, trunk: &Matrix) -> Vec<[[f64; 4]; 3]> {
        let place: Place = from_fn(|r| dot(&from_fn(|c| trunk[r][c]), &self.position) + trunk[r][3]);
        let from = |axis: Place| {
            let way: Place = from_fn(|r| dot(&from_fn(|c| trunk[r][c]), &axis));
            [way[0], way[1], way[2], -dot(&way, &place)]
        };
        self.looks.iter().map(|look| look.map(from)).collect()
    }

    pub fn judge(&self, posed: &mut Posed, space: &mut Space, off: &[f64], out: &mut [f64]) {
        space.reaches.fill(None);
        let looks = self.looks_from(&posed.matrices[self.trunk]);
        for (n, (sheet, off)) in self.sheets.iter().zip(off).enumerate() {
            posed.pose_all(&sheet.clusters);
            let (mut late, mut most) = (0, 0);
            out[3 * n] = sheet.standing_off(posed, &mut space.reaches, &mut space.last[n], *off);
            out[3 * n + 1] = sheet.shows.as_ref().map_or(0.0, |shows| {
                let count = shows.cast(posed, space, &looks, &self.ways, self.through, |own| {
                    let here = own.iter().filter(|own| own.late).count();
                    (late, most) = (late + here, most.max(here));
                });
                late as f64 / count.max(1) as f64
            });
            out[3 * n + 2] = most as f64;
        }
    }
}

impl Sheet {
    fn standing_off(&self, posed: &mut Posed, reaches: &mut [Option<Reach>], last: &mut [[u32; 2]], off: f64) -> f64 {
        let (mut standing, mut groups, mut boxes, mut before) = (0, Vec::new(), Vec::new(), last[0]);
        for (Inner { slot, away }, last) in self.inner.iter().zip(last) {
            let place = posed.at[*slot as usize];
            let touches = |posed: &mut Posed, [to, leaf]: [u32; 2]| {
                posed.pose(self.leaves[leaf as usize].cluster as usize);
                let way = apart(&place, &posed.at[to as usize]);
                dot(&way, &way).sqrt() - away <= off
            };
            if touches(posed, *last) {
                before = *last;
                continue;
            }
            if touches(posed, before) {
                *last = before;
                continue;
            }
            if groups.is_empty() {
                let reach = |leaf: &Leaf| match leaf.cluster {
                    NONE => Reach::nothing(),
                    of => *reaches[of as usize].get_or_insert_with(|| posed.reach(of as usize)),
                };
                let reaches: Vec<Reach> = self.leaves.iter().map(reach).collect();
                let whole: Vec<Reach> = reaches.chunks(GROUP).map(|some| around(some.iter().copied())).collect();
                (groups, boxes) = (in_fours(&whole), in_fours(&reaches));
            }
            let (here, limit) = (Reach::at(&place), (away + off) as f32 * (1.0 + MARGIN) + MARGIN);
            let within = near(&groups, here, limit * limit).flat_map(|group| {
                let first = group * GROUP;
                near(&boxes[first / FOUR..][..GROUP / FOUR], here, limit * limit).map(move |leaf| first + leaf)
            });
            let found = within
                .flat_map(|leaf| self.slots[self.leaves[leaf].slots.clone()].iter().map(move |to| [*to, leaf as u32]))
                .find(|to| touches(posed, *to));
            match found {
                Some(to) => (*last, before) = (to, to),
                None => standing += 1,
            }
        }
        f64::from(standing) / self.inner.len() as f64
    }
}

impl Shows {
    fn new(rest: &Rest, surface: &Surface, laid: &Laid) -> Self {
        let slots_of = |faces: &[[usize; 3]]| {
            let mut slots: Vec<u32> = faces.as_flattened().iter().map(|corner| surface.slot[*corner]).collect();
            slots.sort_unstable();
            slots.dedup();
            slots
        };
        let faces = [laid.faces, laid.hides].concat();
        let (slots, seen) = (slots_of(&faces), slots_of(laid.faces));
        let own = |corner: usize| slots.binary_search(&surface.slot[corner]).unwrap();
        let faces = faces.iter().map(|face| face.map(own)).collect();
        let (below, mut clusters, mut of_patch) = (Shell::new(rest, &surface.slot, laid.below), Vec::new(), Vec::new());
        for patch in &below.patches {
            let from = clusters.len();
            clusters.extend(surface.clusters_of(below.points[patch.points.clone()].iter().copied()));
            of_patch.push(from..clusters.len());
        }
        Self { slots, seen, faces, own: laid.faces.len(), below, clusters, of_patch }
    }

    fn keep(&self, posed: &mut Posed, reaches: &mut [Option<Reach>], through: f64) -> Vec<u32> {
        let own = self.seen.chunks(GROUP).map(|some| around(some.iter().map(|at| Reach::at(&posed.at[*at as usize]))));
        let own: Vec<Reach> = own.collect();
        let (whole, own) = (around(own.iter().copied()), in_fours(&own));
        let limit = (through as f32 + MARGIN).powi(2);
        let mut kept = Vec::new();
        for (patch, clusters) in self.of_patch.iter().enumerate() {
            let clusters = &self.clusters[clusters.clone()];
            let reach = |of: &u32| *reaches[*of as usize].get_or_insert_with(|| posed.reach(*of as usize));
            let reach = around(clusters.iter().map(reach));
            if reach.off(whole) <= limit && near(&own, reach, limit).next().is_some() {
                posed.pose_all(clusters);
                kept.push(patch as u32);
            }
        }
        kept
    }

    fn cast(
        &self,
        posed: &mut Posed,
        space: &mut Space,
        looks: &[[[f64; 4]; 3]],
        ways: &[[f64; 2]],
        through: f64,
        mut done: impl FnMut(&[Own]),
    ) -> usize {
        let kept = self.keep(posed, &mut space.reaches, through);
        let Space { view, raster, across, met, own, latest, tiles, .. } = space;
        view.take(posed, &self.below, kept.iter().copied());
        let mut count = 0;
        for (look, ways) in looks.iter().zip(ways) {
            across.clear();
            for [a, b, c, off] in look {
                across.extend(self.slots.iter().map(|slot| {
                    let [x, y, z] = posed.at[*slot as usize];
                    x.mul_add(*a, y.mul_add(*b, z.mul_add(*c, *off)))
                }));
            }
            met.clear();
            let (points, backs) = (Points::of(across), ways[1] != 0.0);
            let all_own = self.own == self.faces.len();
            let within = if all_own { EVERYWHERE } else { points.reach_of_fronts(&self.faces[..self.own]) };
            points.each(&self.faces, within, backs, |_, _| true, |crossing| met.push(crossing));
            view.project(&self.below, look);
            for way in ways.iter().filter(|way| **way != 0.0) {
                let mut all: Lines = [i16::MIN; 4];
                let fronts = || met.iter().filter(|crossing| crossing.behind == (*way < 0.0));
                for Crossing { i, j, .. } in fronts() {
                    let lines = [*i, *j, -i, -j].map(|line| line as i16);
                    all = from_fn(|k| higher(all[k], lines[k]));
                }
                if fronts().next().is_none() {
                    continue;
                }
                raster.clear(all, CLOSED);
                own.clear();
                latest.clear();
                latest.resize(raster.held.len(), NONE);
                let tall = raster.held.len() / raster.wide;
                let many = [tall, raster.wide].map(|many| many.div_ceil(TILE));
                tiles.clear();
                tiles.resize(many[0] * many[1], CLOSED);
                for Crossing { face, i, j, depth, .. } in fronts() {
                    let [i, j] = [(i - raster.first[0]) as usize, (j - raster.first[1]) as usize];
                    let (cell, depth) = (i * raster.wide + j, if *way > 0.0 { *depth } else { -depth });
                    let before = latest[cell];
                    if before != NONE && !all_own {
                        if depth < own[before as usize].depth {
                            own[before as usize] = Own { next: NONE, face: *face as u32, depth, late: false };
                        }
                    } else {
                        latest[cell] = own.len() as u32;
                        own.push(Own { next: before, face: *face as u32, depth, late: false });
                    }
                    raster.held[cell] = higher(raster.held[cell], shallow(depth));
                    let tile = &mut tiles[i / TILE * many[1] + j / TILE];
                    *tile = higher(*tile, shallow(depth));
                }
                let reach = through as f32;
                let mut met = |held: &mut f32, met: Met| {
                    if met.sure && met.behind {
                        return;
                    }
                    let (mut furthest, mut at) = (CLOSED, latest[met.cell]);
                    while let Some(own) = own.get_mut(at as usize) {
                        at = own.next;
                        let gap = shallow(own.depth) - met.depth;
                        if own.late || met.sure && (gap < -ALIKE || gap > reach + ALIKE) {
                        } else if met.sure && gap > ALIKE && gap < reach - ALIKE {
                            own.late = true;
                        } else {
                            let under = Exact::of(posed, &self.below, met.face, look, *way, met.at);
                            let gap = (own.depth - under.depth) as f64;
                            own.late = !under.behind && gap > 0.0 && gap < through * UNITS;
                        }
                        if !own.late {
                            furthest = higher(furthest, shallow(own.depth));
                        }
                    }
                    *held = furthest;
                };
                for (n, patch) in kept.iter().enumerate() {
                    let (near, lines) = (view.reaches[n].near(*way as f32), view.lines(&view.reaches[n]));
                    let lines: Lines = from_fn(|k| lower(lines[k], all[k]));
                    if (lines[0] + lines[2]) | (lines[1] + lines[3]) < 0 {
                        continue;
                    }
                    let [i1, j1, i0, j0] = lines.map(i32::from);
                    let tile = |line: i32, axis: usize| (line - raster.first[axis]) as usize / TILE;
                    let open = (tile(-i0, 0)..=tile(i1, 0))
                        .any(|i| tiles[i * many[1]..][tile(-j0, 1)..=tile(j1, 1)].iter().any(|held| *held >= near));
                    if open {
                        view.draw(&self.below, *patch, near, lines, *way as f32, raster, &mut met);
                    }
                }
                own.iter_mut().for_each(|own| own.late &= (own.face as usize) < self.own);
                count += own.len();
                done(own);
            }
        }
        count
    }
}

fn shallow(depth: i64) -> f32 {
    (depth as f64 / UNITS) as f32
}
