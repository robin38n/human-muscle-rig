use crate::handed::{higher, lower};
use crate::lanes::Singles;
use crate::pressed::Region;
use crate::surface::{Boxes, Place, Posed, Reach, Shell, Surface, apart, crossed, dot};
use std::array::from_fn;

const FOUR: usize = 4;
const NUDGE: Place = [1.234e-7, 2.345e-7, 3.456e-7];
const FLAT: f64 = 1e-12;
const STEP: f64 = 0.002;
const CLOSER: usize = 21;
const APART: f64 = 0.005;
const MARGIN: f32 = 1e-5;
const ALIKE: f64 = 1e-9;

pub struct Solid<'a> {
    surface: &'a Surface,
    ready: bool,
    around: Vec<Boxes>,
    whole: Reach,
}

#[derive(Clone, Copy, Default)]
pub struct Deep {
    pub metres: f64,
    pub point: u32,
}

pub struct Core<'a> {
    pub points: &'a [Place],
    pub radius: f64,
}

fn along(a: &Place, b: &Place, share: f64) -> Place {
    from_fn(|k| a[k] + share * (b[k] - a[k]))
}

fn spaced(from: f64, to: f64, many: usize) -> impl Iterator<Item = f64> {
    let step = (to - from) / (many - 1) as f64;
    (0..many).map(move |n| if n + 1 == many { to } else { from + n as f64 * step })
}

fn wide(limit: f64) -> f32 {
    (limit as f32 * (1.0 + MARGIN) + MARGIN).powi(2)
}

fn from_an_edge(x: &Place, a: &Place, way: &Place) -> f64 {
    let off = apart(x, a);
    let share = (dot(&off, way) / higher(dot(way, way), 1e-30)).clamp(0.0, 1.0);
    let off: Place = from_fn(|k| off[k] - share * way[k]);
    dot(&off, &off)
}

fn from_a_face(x: &Place, [a, b, c]: [&Place; 3]) -> f64 {
    let (one, other, off) = (apart(b, a), apart(c, a), apart(x, a));
    let normal = crossed(&one, &other);
    let size = dot(&normal, &normal);
    if size > 1e-30 {
        let (v, w) = (dot(&crossed(&off, &other), &normal) / size, dot(&crossed(&one, &off), &normal) / size);
        if v >= 0.0 && w >= 0.0 && v + w <= 1.0 {
            return dot(&off, &normal).powi(2) / size;
        }
    }
    let edges = [from_an_edge(x, a, &one), from_an_edge(x, b, &apart(c, b)), from_an_edge(x, a, &other)];
    lower(lower(edges[0], edges[1]), edges[2])
}

fn beyond(x: &Place, [a, b, c]: [&Place; 3]) -> f64 {
    let gap = |k: usize| {
        let (low, high) = (lower(lower(a[k], b[k]), c[k]), higher(higher(a[k], b[k]), c[k]));
        higher(higher(low - x[k], x[k] - high), 0.0)
    };
    let gap = [gap(0), gap(1), gap(2)];
    dot(&gap, &gap)
}

fn meets(from: &Place, way: &Place, [a, b, c]: [&Place; 3]) -> Option<f64> {
    let (one, other) = (apart(b, a), apart(c, a));
    let across = crossed(way, &other);
    let size = dot(&one, &across);
    if size.abs() <= FLAT {
        return None;
    }
    let off = apart(from, a);
    let u = dot(&off, &across) / size;
    let over = crossed(&off, &one);
    let (v, t) = (dot(&over, way) / size, dot(&other, &over) / size);
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&t)).then_some(t)
}

impl<'a> Solid<'a> {
    pub fn new(surface: &'a Surface) -> Self {
        Self { surface, ready: false, around: Vec::new(), whole: Reach::nothing() }
    }

    pub fn turn(&mut self, posed: &Posed) {
        self.ready = false;
        self.whole = posed.reaches().fold(Reach::nothing(), Reach::and);
    }

    fn shell(&self) -> &'a Shell {
        &self.surface.shell
    }

    fn place(&mut self, posed: &mut Posed) {
        if std::mem::replace(&mut self.ready, true) {
            return;
        }
        posed.whole();
        let shell = self.shell();
        let reaches = shell.patches.iter().map(|patch| {
            let points = &shell.points[patch.points.clone()];
            points.iter().fold(Reach::nothing(), |all, slot| all.and(Reach::at(&posed.at[*slot as usize])))
        });
        let reaches: Vec<Reach> = reaches.collect();
        let four = |four: &[Reach]| Boxes::of(&from_fn(|n| four.get(n).copied().unwrap_or(Reach::nothing())));
        self.around = reaches.chunks(FOUR).map(four).collect();
    }

    fn near(&self, reach: Reach, limit: f32) -> impl Iterator<Item = usize> {
        let (spread, limit) = (reach.spread(), Singles::all(limit));
        self.around
            .iter()
            .enumerate()
            .flat_map(move |(n, boxes)| boxes.off(&spread).below(limit).which().map(move |lane| n * FOUR + lane))
    }

    fn crossings(&self, posed: &Posed, a: &Place, b: &Place) -> Vec<f64> {
        let [from, to] = [a, b].map(|end| -> Place { from_fn(|k| end[k] + NUDGE[k]) });
        let (way, shell, mut found) = (apart(&to, &from), self.shell(), Vec::new());
        for patch in self.near(Reach::at(&from).and(Reach::at(&to)), wide(0.0)) {
            for corners in shell.patches[patch].corners(shell) {
                found.extend(meets(&from, &way, corners.each_ref().map(|slot| &posed.at[*slot as usize])));
            }
        }
        found.sort_unstable_by(f64::total_cmp);
        found
    }

    fn holds(&self, posed: &Posed, x: &Place) -> bool {
        let top = f64::from(self.whole.top()) + 1.0;
        self.crossings(posed, x, &[x[0], top, x[2]]).len() % 2 == 1
    }

    fn off(&self, posed: &Posed, x: &Place, within: f64) -> f64 {
        let (here, shell, mut least) = (Reach::at(x), self.shell(), within * within);
        for patch in self.near(here, wide(within)) {
            for corners in shell.patches[patch].corners(shell) {
                let corners = corners.each_ref().map(|slot| &posed.at[*slot as usize]);
                if beyond(x, corners) < least {
                    least = lower(least, from_a_face(x, corners));
                }
            }
        }
        least.sqrt()
    }

    fn nearest(&self, posed: &Posed, x: &Place) -> (f64, u32) {
        let (here, shell) = (Reach::at(x), self.shell());
        let spread = here.spread();
        let most = self.around.iter().map(|boxes| boxes.furthest(&spread).lowest()).fold(f32::INFINITY, lower);
        let (mut least, mut found) = (f64::INFINITY, u32::MAX);
        for patch in self.near(here, most * (1.0 + MARGIN) + MARGIN) {
            for slot in &shell.points[shell.patches[patch].points.clone()] {
                let (way, point) = (apart(x, &posed.at[*slot as usize]), self.surface.point[*slot as usize]);
                let off = dot(&way, &way).sqrt();
                if off < least - ALIKE || off <= least + ALIKE && point < found {
                    found = point;
                }
                least = lower(least, off);
            }
        }
        (least, found)
    }

    pub fn threaded(&mut self, posed: &mut Posed, [a, b]: &[Place; 2], end: f64) -> f64 {
        self.place(posed);
        let (met, way) = (self.crossings(posed, a, b), apart(b, a));
        let long = dot(&way, &way).sqrt();
        let many = (((long / APART).ceil()) as usize + 1).max(2);
        spaced(0.0, 1.0, many)
            .filter(|share| share * long <= long - end && met.partition_point(|cut| cut <= share) % 2 == 1)
            .fold(0.0, |deepest, share| higher(deepest, self.nearest(posed, &along(a, b, share)).0))
    }

    pub fn deepest(&mut self, posed: &mut Posed, cores: &[Core], soft: &[&Region]) -> [Deep; 2] {
        let mut deepest = [Deep::default(); 2];
        for Core { points, radius } in cores {
            let around = points.iter().fold(Reach::nothing(), |all, point| all.and(Reach::at(point)));
            if around.off(self.whole) > 0.0 {
                continue;
            }
            self.place(posed);
            let mut inside = self.holds(posed, &points[0]);
            for [a, b] in points.array_windows() {
                let met = self.crossings(posed, a, b);
                let cuts: Vec<f64> = [0.0].into_iter().chain(met.iter().copied()).chain([1.0]).collect();
                for (k, [from, to]) in cuts.array_windows().enumerate() {
                    if (k % 2 == 0) == inside {
                        self.stretch(posed, [a, b], [*from, *to], *radius, soft, &mut deepest);
                    }
                }
                inside ^= met.len() % 2 == 1;
            }
        }
        deepest
    }

    fn stretch(
        &self,
        posed: &Posed,
        [a, b]: [&Place; 2],
        [from, to]: [f64; 2],
        radius: f64,
        soft: &[&Region],
        deepest: &mut [Deep; 2],
    ) {
        let way = apart(b, a);
        let long = dot(&way, &way).sqrt();
        let many = ((((to - from) * long / STEP).ceil()) as usize + 1).max(2);
        let shares: Vec<f64> = spaced(from, to, many).collect();
        let mut before: Option<(f64, f64)> = None;
        let mut sample = |share: f64| {
            let x = along(a, b, share);
            let within = before.map_or(f64::INFINITY, |(at, off)| off + (share - at).abs() * long + ALIKE);
            let off = self.off(posed, &x, within);
            before = Some((share, off));
            let metres = radius + off;
            if metres > lower(deepest[0].metres, deepest[1].metres) {
                let (_, point) = self.nearest(posed, &x);
                let slot = self.surface.slot[point as usize] as usize;
                let own = &mut deepest[usize::from(soft.iter().any(|region| region.holds(slot)))];
                if metres > own.metres {
                    *own = Deep { metres, point };
                }
            }
            off
        };
        let offs: Vec<f64> = shares.iter().map(|share| sample(*share)).collect();
        let most = offs.iter().copied().fold(0.0, higher);
        let at = offs.iter().position(|off| *off == most).unwrap_or(0);
        spaced(shares[at.saturating_sub(1)], shares[(at + 1).min(many - 1)], CLOSER).for_each(|share| {
            sample(share);
        });
    }
}
