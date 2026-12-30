use crate::handed::{higher, lower};
use crate::shapes::{NUMBERS, Shape};
use crate::surface::{Place, Posed, Reach, Surface, dot};
use std::ops::Range;

const ALIKE: f64 = 1e-9;
const MOST: usize = 16;

pub struct Region {
    inside: Vec<bool>,
    held: Vec<u8>,
    groups: Vec<u32>,
}

const SOME: u8 = 1;
const ALL: u8 = 2;

impl Region {
    pub fn new(surface: &Surface, own: &[bool]) -> Self {
        let inside: Vec<bool> = surface.point.iter().map(|point| own[*point as usize]).collect();
        let held = |cluster: usize| {
            let slots = surface.slots_of(cluster);
            let count = inside[slots.clone()].iter().filter(|inside| **inside).count();
            if count == slots.len() { ALL } else { u8::from(count > 0) * SOME }
        };
        let held: Vec<u8> = (0..surface.count()).map(held).collect();
        let holds = |(_, clusters): &(usize, Range<usize>)| held[clusters.clone()].iter().any(|held| *held > 0);
        let groups = surface.groups().enumerate().filter(holds).map(|(group, _)| group as u32).collect();
        Self { inside, held, groups }
    }
}

impl Region {
    pub fn holds(&self, slot: usize) -> bool {
        self.inside[slot]
    }
}

pub struct Near<'a> {
    surface: &'a Surface,
    clusters: Vec<Range<usize>>,
    groups: Vec<(Place, f64)>,
    whole: (Place, f64),
    known: Vec<Option<(Place, f64)>>,
}

impl<'a> Near<'a> {
    pub fn new(surface: &'a Surface) -> Self {
        let clusters: Vec<Range<usize>> = surface.groups().collect();
        Self { surface, clusters, groups: Vec::new(), whole: ([0.0; 3], 0.0), known: vec![None; surface.count()] }
    }

    pub fn turn(&mut self, posed: &Posed) {
        self.known.fill(None);
        self.groups.clear();
        let mut whole = Reach::nothing();
        self.groups.extend(posed.reaches().map(|reach| {
            whole = whole.and(reach);
            reach.ball()
        }));
        self.whole = whole.ball();
    }

    fn ball(&mut self, posed: &Posed, cluster: usize) -> (Place, f64) {
        *self.known[cluster].get_or_insert_with(|| posed.reach(cluster).ball())
    }

    pub fn deepest(&mut self, posed: &mut Posed, shape: &Shape, soft: &[&Region]) -> [f64; 2] {
        let (mut deepest, mut offs) = ([0.0; 2], [0.0; MOST]);
        if shape.distance(&self.whole.0) >= self.whole.1 {
            return deepest;
        }
        for group in 0..self.groups.len() {
            let (middle, radius) = self.groups[group];
            if shape.distance(&middle) - radius >= -lower(deepest[0], deepest[1]) {
                continue;
            }
            for cluster in self.clusters[group].clone() {
                let held = soft.iter().fold(0, |held, region| held.max(region.held[cluster]));
                let least = match held {
                    0 => deepest[0],
                    ALL => deepest[1],
                    _ => lower(deepest[0], deepest[1]),
                };
                let (middle, radius) = self.ball(posed, cluster);
                if shape.distance(&middle) - radius >= -least {
                    continue;
                }
                posed.pose(cluster);
                let slots = self.surface.slots_of(cluster);
                let offs = &mut offs[..slots.len()];
                shape.distances(&posed.at[slots.clone()], offs);
                for (slot, off) in slots.zip(offs) {
                    let own = usize::from(soft.iter().any(|region| region.inside[slot]));
                    deepest[own] = higher(deepest[own], -*off);
                }
            }
        }
        deepest
    }

    pub fn away(&mut self, posed: &mut Posed, shape: &Shape, region: &Region) -> f64 {
        let ranked = |balls: &mut dyn Iterator<Item = (usize, (Place, f64))>, limit: f64| {
            let mut limit = limit;
            let mut found: Vec<(f64, usize)> = balls
                .map(|(n, (middle, radius))| {
                    let off = shape.distance(&middle);
                    limit = lower(limit, off + radius + ALIKE);
                    (off - radius, n)
                })
                .collect();
            found.retain(|(off, _)| *off <= limit);
            (found, limit)
        };
        let groups = region.groups.iter().map(|group| (*group as usize, self.groups[*group as usize]));
        let (groups, limit) = ranked(&mut groups.collect::<Vec<_>>().into_iter(), f64::INFINITY);
        let clusters = groups.iter().flat_map(|(_, group)| self.clusters[*group].clone());
        let clusters: Vec<usize> = clusters.filter(|cluster| region.held[*cluster] > 0).collect();
        let balls: Vec<_> = clusters.into_iter().map(|cluster| (cluster, self.ball(posed, cluster))).collect();
        let (mut clusters, _) = ranked(&mut balls.into_iter(), limit);
        clusters.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (mut least, mut offs) = (f64::INFINITY, [0.0; MOST]);
        for (off, cluster) in clusters {
            if off >= least {
                break;
            }
            posed.pose(cluster);
            let slots = self.surface.slots_of(cluster);
            let offs = &mut offs[..slots.len()];
            shape.distances(&posed.at[slots.clone()], offs);
            for (_, off) in slots.zip(offs).filter(|(slot, _)| region.inside[*slot]) {
                least = lower(least, *off);
            }
        }
        least
    }

    pub fn lowest(&mut self, posed: &mut Posed, region: &Region, way: &Place) -> Place {
        self.least(posed, region, way, |_| true).unwrap_or([0.0; 3])
    }

    pub fn under(
        &mut self,
        posed: &mut Posed,
        region: Option<&Region>,
        way: &Place,
        limit: f64,
        mut met: impl FnMut(&Place),
    ) {
        let long = dot(way, way).sqrt();
        for group in 0..self.groups.len() {
            let (middle, radius) = self.groups[group];
            if dot(&middle, way) - radius * long >= limit {
                continue;
            }
            for cluster in self.clusters[group].clone().filter(|own| region.is_none_or(|region| region.held[*own] > 0))
            {
                let (middle, radius) = self.ball(posed, cluster);
                if dot(&middle, way) - radius * long >= limit {
                    continue;
                }
                posed.pose(cluster);
                let own = self.surface.slots_of(cluster);
                for slot in own.filter(|slot| region.is_none_or(|region| region.inside[*slot])) {
                    if dot(&posed.at[slot], way) < limit {
                        met(&posed.at[slot]);
                    }
                }
            }
        }
    }

    pub fn least(
        &mut self,
        posed: &mut Posed,
        region: &Region,
        way: &Place,
        own: impl Fn(&Place) -> bool,
    ) -> Option<Place> {
        let (mut least, mut found, long) = (f64::INFINITY, (u32::MAX, [0.0; 3]), dot(way, way).sqrt());
        for group in &region.groups {
            let (middle, radius) = self.groups[*group as usize];
            if dot(&middle, way) - radius * long > least + ALIKE {
                continue;
            }
            for cluster in self.clusters[*group as usize].clone().filter(|cluster| region.held[*cluster] > 0) {
                let (middle, radius) = self.ball(posed, cluster);
                if dot(&middle, way) - radius * long > least + ALIKE {
                    continue;
                }
                posed.pose(cluster);
                for slot in self.surface.slots_of(cluster).filter(|slot| region.inside[*slot]) {
                    let (point, place) = (self.surface.point[slot], posed.at[slot]);
                    let off = dot(&place, way);
                    if !own(&place) {
                        continue;
                    }
                    if off < least - ALIKE || off <= least + ALIKE && point < found.0 {
                        found = (point, place);
                    }
                    least = lower(least, off);
                }
            }
        }
        (found.0 != u32::MAX).then_some(found.1)
    }
}

pub struct Asked<'a> {
    pub table: &'a [[f64; NUMBERS]],
    pub shapes: &'a [[usize; 2]],
    pub soft: &'a [[usize; 2]],
    pub gaps: &'a [[usize; 2]],
    pub rests: &'a [[usize; 2]],
    pub ways: &'a [Place],
}

pub struct Found<'a> {
    pub deep: &'a mut [[f64; 2]],
    pub away: &'a mut [f64],
    pub low: &'a mut [Place],
}

pub fn of<'a>(rows: &'a [[usize; 2]], from: &mut usize, own: usize) -> impl Iterator<Item = (usize, usize)> + use<'a> {
    let first = *from;
    *from += rows[first..].iter().take_while(|row| row[0] == own).count();
    (first..*from).zip(rows[first..*from].iter().map(|row| row[1]))
}

impl Asked<'_> {
    pub fn frame(
        &self,
        frame: usize,
        at: &mut [usize; 4],
        posed: &mut Posed,
        near: &mut Near,
        regions: &[&Region],
        found: &mut Found,
    ) {
        near.turn(posed);
        let [shapes, soft, gaps, rests] = at;
        for (n, row) in of(self.shapes, shapes, frame) {
            let shape = Shape::of(&self.table[row]);
            let held: Vec<&Region> = of(self.soft, soft, n).map(|(_, region)| regions[region]).collect();
            found.deep[n] = near.deepest(posed, &shape, &held);
            for (n, region) in of(self.gaps, gaps, n) {
                found.away[n] = near.away(posed, &shape, regions[region]);
            }
        }
        for (n, region) in of(self.rests, rests, frame) {
            found.low[n] = near.lowest(posed, regions[region], &self.ways[n]);
        }
    }
}
