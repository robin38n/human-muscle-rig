#![allow(dead_code)]

use crate::algebra::add;
use crate::bounded::{Ends, Model, Problem, least};
use crate::figure::{
    Figure, LIMIT, Masses, Place, Rows, Rules, STILL, Space, Turn, Vector, about, back, cross, dot, minus, multiplied,
    norm, plus, rotated, rows, span,
};
use crate::handed::{Given, higher, lower};
use crate::shapes::{Shape, Spot};
use crate::tiles::{Skin, ways_along};
use crate::touching::{NEAR, SUNK, TOUCH, standing, sunk};
use std::array::from_fn;
use std::mem::take;

const ALONG: f64 = 2e-3;
const BEARS: f64 = 2e-3;
const SPREAD: f64 = 10e-3;
const CENTRE: f64 = 3e-3;
const DEEPER: f64 = 0.5e-3;
const SHIFT: f64 = 0.2;
const SHALLOW: f64 = 1e-3;
const ALIKE: f64 = 1e-9;
const NUDGE: f64 = 1e-4;
const REACHED: f64 = 0.02;
const EVALUATIONS: usize = 60;
const ROOT: usize = 6;
const NONE: usize = usize::MAX;
const NOWHERE: Place<3> = [[0.0; 4]; 3];

#[repr(C)]
pub struct Task<'a> {
    pub held_within: f64,
    pub steady: f64,
    pub base: Given<'a, f64>,
    pub first_moved: Given<'a, usize>,
    pub moved: Given<'a, usize>,
    pub ends: Given<'a, [f64; 2]>,
    pub unit: Given<'a, f64>,
    pub inside: Given<'a, f64>,
    pub per: Given<'a, f64>,
    pub put: [f64; 3],
    pub turns: Given<'a, [f64; 4]>,
    pub hips: Given<'a, [f64; 3]>,
    pub adrift: Given<'a, [[f64; 3]; 3]>,
    pub over: Given<'a, [f64; 2]>,
    pub loose: Given<'a, f64>,
    pub stands: Given<'a, bool>,
    pub first_linked: Given<'a, usize>,
    pub linked_at: Given<'a, [f64; 3]>,
    pub linked_within: Given<'a, f64>,
    pub first_part: Given<'a, usize>,
    pub part_joint: Given<'a, usize>,
    pub part_share: Given<'a, [f64; 4]>,
    pub first_guided: Given<'a, usize>,
    pub guided: Given<'a, [usize; 2]>,
    pub guided_place: Given<'a, [f64; 3]>,
    pub guided_at: Given<'a, [f64; 3]>,
    pub guided_fixes: Given<'a, [[f64; 3]; 3]>,
    pub guided_rests: Given<'a, [f64; 4]>,
    pub first_under: Given<'a, usize>,
    pub under: Given<'a, usize>,
    pub first_floor: Given<'a, usize>,
    pub floor: Given<'a, usize>,
    pub first_excluded: Given<'a, usize>,
    pub excluded: Given<'a, usize>,
    pub first_sole: Given<'a, usize>,
    pub sole: Given<'a, usize>,
    pub across: Given<'a, [f64; 3]>,
    pub level: f64,
    pub first_solid: Given<'a, usize>,
    pub shapes: Given<'a, [f64; 30]>,
    pub round_it: Given<'a, bool>,
    pub first_near: Given<'a, usize>,
    pub near: Given<'a, usize>,
    pub near_off: Given<'a, f64>,
    pub first_watched: Given<'a, usize>,
    pub watched: Given<'a, usize>,
    pub watched_at: Given<'a, [f64; 3]>,
}

type Share = [f64; 4];

#[derive(Clone, Copy)]
struct Part {
    bone: usize,
    share: Share,
}

impl Part {
    fn of(bone: usize, [x, y, z]: Vector, share: f64) -> Self {
        Self { bone, share: [x * share, y * share, z * share, share] }
    }

    fn posed(&self, bones: &[Place<3>]) -> Self {
        let ([x, y, z, share], bone) = (self.share, &bones[self.bone]);
        let at = |r: usize| bone[r][3].mul_add(share, bone[r][2].mul_add(z, bone[r][1].mul_add(y, bone[r][0] * x)));
        Self { bone: self.bone, share: [at(0), at(1), at(2), share] }
    }
}

#[derive(Default)]
struct Cloud {
    first: Vec<usize>,
    parts: Vec<Part>,
    posed: Vec<Part>,
}

impl Cloud {
    fn many(&self) -> usize {
        self.first.len()
    }

    fn point(&mut self, parts: impl Iterator<Item = Part>) -> usize {
        self.first.push(self.parts.len());
        self.parts.extend(parts);
        self.many() - 1
    }

    fn cut(&mut self, many: usize) {
        self.parts.truncate(self.first.get(many).copied().unwrap_or(self.parts.len()));
        self.first.truncate(many);
    }

    fn pose(&mut self, bones: &[Place<3>]) {
        self.posed.clear();
        self.posed.extend(self.parts.iter().map(|part| part.posed(bones)));
    }

    fn of(&self, point: usize) -> &[Part] {
        &self.posed[self.first[point]..self.first.get(point + 1).copied().unwrap_or(self.parts.len())]
    }
}

pub struct Region {
    points: Vec<usize>,
    tiles: Vec<[usize; 3]>,
}

impl Region {
    pub fn of(skin: &Skin, vertices: &[usize]) -> Self {
        let mut points: Vec<usize> = vertices.iter().map(|vertex| skin.place[*vertex]).collect();
        points.sort_unstable();
        let (mut tiles, mut begun) = (Vec::new(), 0);
        while begun < points.len() {
            let tile = skin.first_point.partition_point(|first| *first <= points[begun]) - 1;
            let many = points[begun..].partition_point(|point| *point < skin.first_point[tile + 1]);
            tiles.push([tile, begun, begun + many]);
            begun += many;
        }
        Self { points, tiles }
    }

    pub fn lowest(&self, skin: &Skin, ways: &[[f64; 4]]) -> (f64, usize) {
        let bounds: Vec<f64> = self.tiles.iter().map(|[tile, ..]| skin.lowest_of(*tile, ways)).collect();
        let first = (0..bounds.len()).fold(0, |first, k| if bounds[k] < bounds[first] { k } else { first });
        let (mut least, mut found) = (f64::INFINITY, Vec::new());
        for k in std::iter::once(first).chain((0..bounds.len()).filter(|k| *k != first)) {
            if bounds[k] <= least + ALIKE {
                let [_, from, to] = self.tiles[k];
                for point in &self.points[from..to] {
                    let high = skin.high(*point, ways);
                    least = lower(least, high);
                    found.push((high, *point));
                }
            }
        }
        let alike = found.iter().filter(|(high, _)| *high <= least + ALIKE).map(|(_, point)| *point);
        (least, alike.min().unwrap_or(NONE))
    }
}

struct Linked {
    point: usize,
    at: Vector,
    within: f64,
}

struct Rests {
    region: usize,
    normal: Vector,
    height: f64,
    met: Vec<usize>,
}

struct Guided {
    point: usize,
    at: Vector,
    fixes: Rows,
    rests: Option<Rests>,
}

struct Watched {
    place: usize,
    at: Vector,
    off: f64,
    point: usize,
    group: usize,
}

struct Solid<'a> {
    numbers: &'a [f64; 30],
    shape: Shape,
    round_it: &'a [bool],
    near: &'a [usize],
    near_off: &'a [f64],
    watched: Vec<Watched>,
    groups: Vec<f64>,
}

impl Solid<'_> {
    fn is_floor(&self) -> bool {
        self.numbers[0] == 0.0
    }

    fn off_on_him(&self, vertex: usize) -> f64 {
        self.near.binary_search(&vertex).map_or(NEAR, |k| self.near_off[k])
    }

    fn seen(&self) -> impl Iterator<Item = &Watched> {
        self.watched.iter().filter(|watched| watched.point != NONE)
    }
}

pub struct Floor<'a> {
    pub supports: &'a [usize],
    pub excluded: &'a [usize],
    pub watched: Vec<usize>,
}

impl Floor<'_> {
    pub fn watch(&mut self, light: &Skin, bones: &[Place<3>]) -> bool {
        if self.supports.is_empty() {
            return false;
        }
        let mut ways = Vec::new();
        ways_along(&[0.0, 1.0, 0.0], bones, &mut ways);
        let mut lowest = vec![(f64::INFINITY, NONE); bones.len()];
        light.tiles_that(
            |tile| light.lowest_of(tile, &ways) <= -SUNK,
            |points| {
                for point in points {
                    let high = light.high(point, &ways);
                    if high <= -SUNK && self.excluded.binary_search(&light.vertex[point]).is_err() {
                        let one = &mut lowest[light.lead[point]];
                        if high < one.0 || high == one.0 && light.vertex[point] < light.vertex[one.1] {
                            *one = (high, point);
                        }
                    }
                }
            },
        );
        let before = self.watched.len();
        for (_, point) in lowest {
            if point != NONE && !self.watched.contains(&point) {
                self.watched.push(point);
            }
        }
        self.watched.len() > before
    }

    pub fn offsets(&self, light: &Skin, ways: &[[f64; 4]]) -> impl Iterator<Item = (usize, f64)> {
        self.watched.iter().map(|&point| (point, (SHALLOW - light.high(point, ways)) / DEEPER))
    }
}

struct Touch<'a> {
    floor: Floor<'a>,
    soles: Vec<usize>,
    turn: Turn,
    hip: Vector,
    adrift: Rows,
    over: Spot,
    loose: f64,
    stands: bool,
    linked: Vec<Linked>,
    guided: Vec<Guided>,
    solids: Vec<Solid<'a>>,
}

struct Root {
    turn: Rows,
    at: Vector,
}

fn turned_by(way: &Vector) -> Turn {
    let angle = norm(way);
    if angle < 1e-12 { STILL } else { about(&way.map(|x| x / angle), angle.to_degrees()) }
}

impl Root {
    fn of(touch: &Touch, own: &[f64]) -> Self {
        let turn = rows(multiplied(turned_by(&from_fn(|k| own[k])), touch.turn));
        Self { turn, at: from_fn(|k| touch.hip[k] + own[3 + k]) }
    }

    fn put(&self, parts: &[Part]) -> Vector {
        let whole = parts.iter().fold([0.0; 4], |sum: Share, part| from_fn(|k| sum[k] + part.share[k]));
        let turned = rotated(&self.turn, &[whole[0], whole[1], whole[2]]);
        from_fn(|k| whole[3].mul_add(self.at[k], turned[k]))
    }

    fn seen(&self, way: &Vector) -> Vector {
        from_fn(|c| (0..3).fold(0.0, |sum, r| self.turn[r][c].mul_add(way[r], sum)))
    }

    fn under(&self, bone: &Place<3>) -> Place<3> {
        from_fn(|r| {
            let row: Share = from_fn(|c| dot(&self.turn[r], &[bone[0][c], bone[1][c], bone[2][c]]));
            [row[0], row[1], row[2], row[3] + self.at[r]]
        })
    }
}

struct Pose {
    light: crate::tiles::Changes,
    changes: crate::tiles::Changes,
    angles: Vec<f64>,
    composed: Vec<Turn>,
    driven: Vec<f64>,
    q: Vec<Turn>,
    world: Vec<Place<3>>,
    bones: Vec<Place<3>>,
}

enum Side {
    Own,
    Deeper { deepest: bool },
    OrDeeper { deepest: bool },
}

trait Taker {
    const SLOPES: bool;

    fn row(&mut self, root: &Root, parts: &[Part], normal: &Vector, off: f64);
    fn side(&mut self, side: Side, root: &Root, parts: &[Part], normal: impl FnOnce() -> Vector, off: f64);
    fn lowest(&mut self, point: usize);
}

#[derive(Default)]
struct Sum {
    of_squares: f64,
    lowest: Vec<usize>,
}

impl Taker for Sum {
    const SLOPES: bool = false;

    fn row(&mut self, _: &Root, _: &[Part], _: &Vector, off: f64) {
        self.of_squares += off * off;
    }

    fn side(&mut self, _: Side, _: &Root, _: &[Part], _: impl FnOnce() -> Vector, off: f64) {
        self.of_squares += higher(off, 0.0).powi(2);
    }

    fn lowest(&mut self, point: usize) {
        self.lowest.push(point);
    }
}

fn gather(all: &mut Vec<Part>, parts: &[Part]) {
    for part in parts {
        match all.iter_mut().find(|other| other.bone == part.bone) {
            Some(other) => other.share = from_fn(|k| other.share[k] + part.share[k]),
            None => all.push(*part),
        }
    }
}

pub struct Fit<'a> {
    figure: &'a Figure<'a>,
    rules: &'a Rules<'a>,
    skin: &'a Skin<'a>,
    light: &'a Skin<'a>,
    task: &'a Task<'a>,
    pub x: Vec<f64>,
    cloud: Cloud,
    standing: usize,
    centre: usize,
    regions: Vec<Region>,
    touches: Vec<Touch<'a>>,
    ruled: bool,
    learned: bool,
    now: Pose,
    asked: Vec<f64>,
    past: Vec<f64>,
    space: Space,
}

fn touch_of<'a>(figure: &Figure, task: &'a Task, skin: &Skin, cloud: &mut Cloud, t: usize) -> Touch<'a> {
    let linked = span(&task.first_linked, t).map(|k| {
        let parts = span(&task.first_part, k).map(|n| Part { bone: task.part_joint[n], share: task.part_share[n] });
        Linked { point: cloud.point(parts), at: task.linked_at[k], within: task.linked_within[k] }
    });
    let linked = linked.collect();
    let guided = span(&task.first_guided, t).map(|k| {
        let ([joint, region], [x, y, z, height]) = (task.guided[k], task.guided_rests[k]);
        Guided {
            point: cloud.point(std::iter::once(Part::of(joint, task.guided_place[k], 1.0))),
            at: task.guided_at[k],
            fixes: task.guided_fixes[k],
            rests: (region != NONE).then(|| Rests { region, normal: [x, y, z], height, met: Vec::new() }),
        }
    });
    let guided = guided.collect();
    let solids = span(&task.first_solid, t).map(|k| {
        let (near, watched) = (span(&task.first_near, k), span(&task.first_watched, k));
        let watched = task.watched[watched.clone()].iter().zip(&task.watched_at[watched]);
        let seen = |(vertex, at): (&usize, &Vector)| Watched {
            place: skin.place[*vertex],
            at: *at,
            off: 0.0,
            point: NONE,
            group: NONE,
        };
        Solid {
            numbers: &task.shapes[k],
            shape: Shape::of(&task.shapes[k]),
            round_it: &task.round_it[k * figure.joints()..][..figure.joints()],
            near: &task.near[near.clone()],
            near_off: &task.near_off[near],
            watched: watched.map(seen).collect(),
            groups: Vec::new(),
        }
    });
    Touch {
        floor: Floor {
            supports: &task.floor[span(&task.first_floor, t)],
            excluded: &task.excluded[span(&task.first_excluded, t)],
            watched: Vec::new(),
        },
        soles: span(&task.first_sole, t)
            .map(|k| {
                let [x, y, z] = task.across[k];
                cloud.point(std::iter::once(Part { bone: task.sole[k], share: [x, y, z, 0.0] }))
            })
            .collect(),
        turn: task.turns[t],
        hip: task.hips[t],
        adrift: task.adrift[t],
        over: task.over[t],
        loose: task.loose[t],
        stands: task.stands[t],
        linked,
        guided,
        solids: solids.collect(),
    }
}

impl<'a> Fit<'a> {
    pub fn of(
        figure: &'a Figure,
        rules: &'a Rules,
        masses: &'a Masses,
        (skin, light): (&'a Skin, &'a Skin),
        task: &'a Task,
    ) -> Self {
        let mut cloud = Cloud::default();
        let parts = masses.joints.iter().zip(masses.shares.iter()).zip(masses.offsets.iter());
        let centre = cloud.point(
            parts.map(|((joint, share), offset)| Part::of(*joint, plus(&figure.positions[*joint], offset), *share)),
        );
        let regions =
            (0..task.first_under.len() - 1).map(|k| Region::of(skin, &task.under[span(&task.first_under, k)]));
        let touches: Vec<Touch> = (0..task.turns.len()).map(|t| touch_of(figure, task, skin, &mut cloud, t)).collect();
        let joints = figure.joints();
        let mut fit = Self {
            figure,
            rules,
            skin,
            light,
            task,
            x: vec![0.0; ROOT * touches.len() + task.unit.len()],
            standing: cloud.many(),
            cloud,
            centre,
            regions: regions.collect(),
            touches,
            ruled: false,
            learned: false,
            now: Pose {
                light: crate::tiles::Changes::default(),
                changes: crate::tiles::Changes::default(),
                angles: task.base.to_vec(),
                composed: vec![STILL; joints],
                driven: task.base.to_vec(),
                q: vec![STILL; joints],
                world: vec![NOWHERE; joints],
                bones: vec![NOWHERE; joints],
            },
            asked: Vec::new(),
            past: vec![0.0; rules.terms()],
            space: Space::of(figure),
        };
        fit.watch();
        fit
    }

    pub fn roots(&self) -> usize {
        ROOT * self.touches.len()
    }

    fn watch(&mut self) {
        let Self { cloud, skin, touches, standing, .. } = self;
        cloud.cut(*standing);
        for solid in touches.iter_mut().flat_map(|touch| &mut touch.solids) {
            let mut leads: Vec<usize> = Vec::new();
            for k in 0..solid.watched.len() {
                let place = solid.watched[k].place;
                let (lead, off) = (skin.lead[place], solid.off_on_him(skin.vertex[place]));
                let seen = !solid.round_it[lead];
                let parts = skin.held(place).map(|(bone, share)| Part::of(bone, skin.points[place], share));
                let point = if seen { cloud.point(parts) } else { NONE };
                if seen && off < TOUCH {
                    leads.push(lead);
                }
                (solid.watched[k].off, solid.watched[k].point) = (off, point);
            }
            leads.sort_unstable();
            solid.groups = leads.chunk_by(|a, b| a == b).map(|own| own.len() as f64).collect();
            leads.dedup();
            for watched in &mut solid.watched {
                let bears = watched.point != NONE && watched.off < TOUCH;
                watched.group = if bears { leads.binary_search(&skin.lead[watched.place]).unwrap() } else { NONE };
            }
        }
    }

    fn turn_to(&mut self, x: &[f64]) {
        let Self { figure, task, now, cloud, .. } = self;
        let Pose { angles, composed, driven, q, world, bones, changes, light } = now;
        angles.copy_from_slice(&task.base);
        for (free, x) in x.iter().enumerate() {
            task.moved[span(&task.first_moved, free)].iter().for_each(|column| angles[*column] += x);
        }
        composed.iter_mut().enumerate().for_each(|(joint, q)| *q = figure.composed(joint, angles));
        composed[0] = STILL;
        driven.copy_from_slice(angles);
        q.copy_from_slice(composed);
        figure.driven(driven, q);
        figure.world(q, &figure.offsets[0].map(|x| -x), world);
        for ((bone, world), position) in bones.iter_mut().zip(world.iter()).zip(figure.positions.iter()) {
            *bone = world.map(|row| [row[0], row[1], row[2], row[3] - dot(&[row[0], row[1], row[2]], position)]);
        }
        if !self.skin.forms.spans.is_empty() {
            self.skin.shape(bones, changes);
            let skin = self.skin.changed(changes);
            let seen = self.touches.iter().flat_map(|touch| &touch.solids).flat_map(Solid::seen);
            for watched in seen {
                let at = skin.points[watched.place];
                let parts = &mut cloud.parts[cloud.first[watched.point]..];
                for (part, (bone, share)) in parts.iter_mut().zip(skin.held(watched.place)) {
                    *part = Part::of(bone, at, share);
                }
            }
        }
        self.light.shape(bones, light);
        cloud.pose(bones);
    }

    fn look<T: Taker>(&self, t: usize, own: &[f64], taker: &mut T) {
        let Self { cloud, skin, regions, now, task, .. } = self;
        let skin = &skin.changed(&now.changes);
        let touch = &self.touches[t];
        let root = Root::of(touch, own);
        let axis = |k: usize, unit: f64| -> Vector { from_fn(|n| if n == k { 1.0 / unit } else { 0.0 }) };
        for &sole in &touch.soles {
            let parts = cloud.of(sole);
            let sine = root.put(parts)[1].clamp(-1.0, 1.0);
            let cosine = (1.0 - sine * sine).sqrt().max(f64::EPSILON.sqrt());
            taker.row(&root, parts, &axis(1, cosine * task.level), sine.asin() / task.level);
        }
        if !touch.floor.watched.is_empty() {
            let light = &self.light.changed(&now.light);
            let mut ways = Vec::new();
            ways_along(&root.turn[1], &now.bones, &mut ways);
            ways.iter_mut().for_each(|way| way[3] += root.at[1]);
            let posed = |surface: &Skin, point| -> Vec<Part> {
                surface
                    .held(point)
                    .map(|(bone, share)| Part::of(bone, surface.points[point], share).posed(&now.bones))
                    .collect()
            };
            for (point, behind) in touch.floor.offsets(light, &ways) {
                taker.side(Side::Own, &root, &posed(light, point), || axis(1, -DEEPER), behind);
            }
            for &region in touch.floor.supports {
                let (low, point) = regions[region].lowest(skin, &ways);
                taker.row(&root, &posed(skin, point), &axis(1, task.held_within), low / task.held_within);
            }
        }
        for linked in &touch.linked {
            let parts = cloud.of(linked.point);
            let miss = minus(&root.put(parts), &linked.at);
            (0..3).for_each(|k| taker.row(&root, parts, &axis(k, linked.within), miss[k] / linked.within));
        }
        for guided in &touch.guided {
            let (parts, fixes, within) = (cloud.of(guided.point), &guided.fixes, task.held_within);
            let miss = minus(&root.put(parts), &guided.at);
            let fixed = rotated(fixes, &miss);
            for k in 0..3 {
                let way = minus(&axis(k, ALONG), &fixes[k].map(|x| x / ALONG));
                taker.row(&root, parts, &way, (miss[k] - fixed[k]) / ALONG);
            }
            let Some(rests) = &guided.rests else {
                (0..3).for_each(|k| taker.row(&root, parts, &fixes[k].map(|x| x / within), fixed[k] / within));
                continue;
            };
            let (mut ways, lift) = (Vec::new(), dot(&root.at, &rests.normal));
            ways_along(&root.seen(&rests.normal), &now.bones, &mut ways);
            ways.iter_mut().for_each(|way| way[3] += lift);
            let (lowest, point) = regions[rests.region].lowest(skin, &ways);
            taker.lowest(point);
            let posed = |point: usize| -> Vec<Part> {
                let parts = skin.held(point).map(|(bone, share)| Part::of(bone, skin.points[point], share));
                parts.map(|part| part.posed(&now.bones)).collect()
            };
            let (down, up) = (rests.normal.map(|x| x / within), rests.normal.map(|x| -x / within));
            taker.side(Side::Own, &root, &posed(point), || down, (lowest - rests.height) / within);
            let met = if T::SLOPES { &rests.met[..] } else { &[point] };
            for (k, met) in met.iter().enumerate() {
                let deepest = *met == point;
                let side = if k == 0 { Side::Deeper { deepest } } else { Side::OrDeeper { deepest } };
                let off = (rests.height - skin.high(*met, &ways)) / within;
                taker.side(side, &root, &posed(*met), || up, off);
            }
        }
        for solid in &touch.solids {
            let mut spread = vec![([0.0; 2], Vec::<Part>::new()); solid.groups.len()];
            for watched in solid.seen() {
                let parts = cloud.of(watched.point);
                let p = root.put(parts);
                let off = solid.shape.distance(&p);
                if watched.group == NONE {
                    let deep = lower(watched.off, SHALLOW) - off;
                    if deep > -REACHED {
                        let way = || solid.shape.away(&p).map(|x| -x / DEEPER);
                        taker.side(Side::Own, &root, parts, way, deep / DEEPER);
                    }
                    continue;
                }
                let way = if T::SLOPES { solid.shape.away(&p) } else { [0.0; 3] };
                taker.row(&root, parts, &way.map(|x| x / BEARS), (off - watched.off) / BEARS);
                if solid.is_floor() {
                    let (sums, all) = &mut spread[watched.group];
                    *sums = [sums[0] + p[0] - watched.at[0], sums[1] + p[2] - watched.at[2]];
                    if T::SLOPES {
                        gather(all, parts);
                    }
                }
            }
            if solid.is_floor() {
                for ((sums, parts), many) in spread.iter().zip(&solid.groups) {
                    let unit = many * SPREAD;
                    [0, 2].iter().zip(sums).for_each(|(k, sum)| taker.row(&root, parts, &axis(*k, unit), sum / unit));
                }
            }
        }
        let parts = cloud.of(self.centre);
        let at = root.put(parts);
        for (k, over) in [0, 2].iter().zip(touch.over) {
            taker.row(&root, parts, &axis(*k, CENTRE), (at[*k] - over) / CENTRE);
        }
    }

    fn drift(&self, t: usize, own: &[f64]) -> Vector {
        rotated(&self.touches[t].adrift, &from_fn(|k| own[3 + k] - self.task.put[k])).map(|x| x / self.task.held_within)
    }

    fn excess(&mut self, angles: &[f64], out: &mut [f64]) {
        let mut row = angles.to_vec();
        self.rules.excess(self.figure, &mut row, LIMIT, &mut self.space, out);
        out.iter_mut().zip(self.task.inside.iter()).for_each(|(out, inside)| *out += inside);
    }

    fn ruled_rows(&mut self, angles: &[f64], out: &mut [f64]) {
        self.excess(angles, out);
        out.iter_mut().zip(self.task.per.iter()).for_each(|(out, per)| *out /= per);
    }

    fn breaks_a_rule(&mut self, x: &[f64]) -> bool {
        self.turn_to(x);
        let (angles, mut past) = (self.now.angles.clone(), vec![0.0; self.rules.terms()]);
        self.excess(&angles, &mut past);
        past.iter().any(|past| *past > 0.0)
    }

    pub fn solve(&mut self) {
        let roots = (0..self.roots()).map(|_| [f64::NEG_INFINITY, f64::INFINITY]);
        let ends: Vec<[f64; 2]> = roots.chain(self.task.ends.iter().copied()).collect();
        let [low, high]: [Vec<f64>; 2] = from_fn(|side| ends.iter().map(|ends| ends[side]).collect());
        let (ends, mut x) = (Ends { low: &low, high: &high }, take(&mut self.x));
        least(self, &ends, &mut x, EVALUATIONS);
        if !self.ruled && self.breaks_a_rule(&x[self.roots()..]) {
            self.ruled = true;
            least(self, &ends, &mut x, EVALUATIONS);
        }
        self.x = x;
    }

    pub fn wrong(&mut self) -> bool {
        let x = take(&mut self.x);
        self.turn_to(&x[self.roots()..]);
        let mut found = false;
        let Self { task, skin, light, now, cloud, centre, touches, .. } = self;
        let skin = &skin.changed(&now.changes);
        let light = &light.changed(&now.light);
        for (touch, own) in touches.iter_mut().zip(x.chunks_exact(ROOT)) {
            let root = Root::of(touch, own);
            let bones: Vec<Place<3>> = now.bones.iter().map(|bone| root.under(bone)).collect();
            found |= touch.floor.watch(light, &bones);
            let shapes = touch.solids.iter().map(|solid| solid.numbers);
            if touch.stands
                && let Some((inside, Some(out))) = standing(light, &bones, shapes, &root.put(cloud.of(*centre)))
                && inside < 0.9 * task.steady
            {
                found = true;
                touch.over = from_fn(|k| touch.over[k] - (task.steady - inside) * out[k]);
            }
            for solid in &mut touch.solids {
                let known = |vertex: usize| solid.watched.iter().any(|watched| skin.vertex[watched.place] == vertex);
                let allowed = |vertex: usize| solid.off_on_him(vertex);
                let new = sunk(skin, &bones, solid.numbers, solid.round_it, allowed, known);
                found |= !new.is_empty();
                solid.watched.extend(new.into_iter().map(|one| Watched {
                    place: skin.place[one.vertex],
                    at: one.at,
                    off: NEAR,
                    point: NONE,
                    group: NONE,
                }));
            }
        }
        self.x = x;
        self.watch();
        found
    }
}

fn turning_of(way: &Vector) -> Rows {
    let angle = norm(way);
    let (once, twice) = if angle < 1e-4 {
        (0.5, 1.0 / 6.0)
    } else {
        ((1.0 - angle.cos()) / (angle * angle), (angle - angle.sin()) / (angle * angle * angle))
    };
    let [x, y, z] = *way;
    let turned = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    from_fn(|r| {
        from_fn(|c| {
            let straight = if r == c { 1.0 - twice * angle * angle } else { 0.0 };
            straight + once * turned[r][c] + twice * way[r] * way[c]
        })
    })
}

#[derive(Clone, Copy)]
struct Bend {
    free: usize,
    turn: Vector,
    push: Vector,
}

#[derive(Default)]
struct Group {
    frees: Vec<usize>,
    rows: Vec<f64>,
    off: Vec<f64>,
}

struct Bends {
    own: Vec<Vec<(usize, Vector)>>,
    along: Vec<Vec<Bend>>,
}

#[derive(Clone, Copy, Default)]
struct Load {
    moment: Rows,
    force: Vector,
}

impl Load {
    fn add(&mut self, other: &Load) {
        self.moment = from_fn(|r| plus(&self.moment[r], &other.moment[r]));
        self.force = plus(&self.force, &other.force);
    }

    fn turned_about(&self, at: &Vector, way: &Vector) -> Vector {
        let (pushed, [x, y, z]) = (dot(&self.force, way), self.moment);
        let along = x[0] + y[1] + z[2] - dot(at, &self.force);
        from_fn(|k| dot(&self.moment[k], way) - at[k] * pushed - along * way[k])
    }
}

struct Slopes<'a> {
    bends: Bends,
    loads: Vec<Load>,
    row: Vec<f64>,
    held: Vec<bool>,
    groups: Vec<Group>,
    turning: Rows,
    own: usize,
    roots: usize,
    model: &'a mut Model,
}

impl Slopes<'_> {
    fn along(&mut self, root: &Root, parts: &[Part], normal: &Vector, force: f64) -> [f64; ROOT] {
        let way = root.seen(normal);
        let (mut turned, mut whole) = ([0.0; 3], 0.0);
        let pushed = way.map(|x| force * x);
        for part in parts {
            let [x, y, z, share] = part.share;
            let turn = cross(&[x, y, z], &way);
            let load = Load { moment: [x, y, z].map(|x| pushed.map(|f| x * f)), force: pushed.map(|f| share * f) };
            self.loads[part.bone].add(&load);
            (turned, whole) = (plus(&turned, &turn), whole + share);
            for bend in &self.bends.along[part.bone] {
                self.row[bend.free] += dot(&bend.turn, &turn) + share * dot(&bend.push, &way);
                self.held[bend.free] = true;
            }
        }
        let turned = rotated(&root.turn, &turned);
        from_fn(|k| {
            if k < 3 { (0..3).fold(0.0, |sum, r| sum + self.turning[r][k] * turned[r]) } else { whole * normal[k - 3] }
        })
    }

    fn square(&mut self) {
        let (whole, Model { gram, pull, .. }) = (self.model.pull.len(), &mut *self.model);
        for group in self.groups.drain(..) {
            let wide = ROOT + group.frees.len();
            let place = |k: usize| if k < ROOT { self.own + k } else { self.roots + group.frees[k - ROOT] };
            let mut small = vec![0.0; wide * wide];
            for (row, off) in group.rows.chunks_exact(wide).zip(&group.off) {
                for k in 0..wide {
                    pull[place(k)] += off * row[k];
                    add(&mut small[k * wide + k..][..wide - k], row[k], &row[k..]);
                }
            }
            for k in 0..wide {
                for n in k..wide {
                    gram[place(k) * whole + place(n)] += small[k * wide + n];
                }
            }
        }
    }
}

impl Slopes<'_> {
    fn curve(&mut self, figure: &Figure, world: &[Place<3>], root: &Root) {
        let (whole, joints) = (self.model.pull.len(), figure.joints());
        let ways: [Vector; 3] = from_fn(|k| root.seen(&self.turning.map(|row| row[k])));
        for joint in (1..joints).rev() {
            let own = self.loads[joint];
            self.loads[figure.parents[joint] as usize].add(&own);
        }
        let curve = &mut self.model.curve;
        let mut both = |a: usize, b: usize, much: f64| {
            curve[a * whole + b] += much;
            curve[b * whole + a] += much;
        };
        for (k, way) in ways.iter().enumerate() {
            let turned = self.loads[0].turned_about(&[0.0; 3], way);
            ways.iter().enumerate().for_each(|(n, other)| both(self.own + n, self.own + k, 0.5 * dot(other, &turned)));
        }
        for (joint, own) in self.bends.own.iter().enumerate().skip(1) {
            let at = world[joint].map(|row| row[3]);
            for (free, way) in own {
                let turned = self.loads[joint].turned_about(&at, way);
                ways.iter()
                    .enumerate()
                    .for_each(|(n, other)| both(self.own + n, self.roots + free, dot(other, &turned)));
                for above in &self.bends.along[figure.parents[joint] as usize] {
                    both(self.roots + above.free, self.roots + free, dot(&above.turn, &turned));
                }
                for (other, beside) in own {
                    both(self.roots + other, self.roots + free, 0.5 * dot(beside, &turned));
                }
            }
        }
        self.loads.fill(Load::default());
    }
}

impl Taker for Slopes<'_> {
    const SLOPES: bool = true;

    fn row(&mut self, root: &Root, parts: &[Part], normal: &Vector, off: f64) {
        let own = self.along(root, parts, normal, off);
        let Self { row, held, groups, .. } = self;
        let is = |group: &Group| {
            let own = held.iter().enumerate().filter(|(_, held)| **held).map(|(k, _)| k);
            own.eq(group.frees.iter().copied())
        };
        let place = groups.iter().position(is).unwrap_or_else(|| {
            let frees = held.iter().enumerate().filter(|(_, held)| **held).map(|(k, _)| k);
            groups.push(Group { frees: frees.collect(), ..Group::default() });
            groups.len() - 1
        });
        let group = &mut groups[place];
        group.rows.extend(own);
        group.off.push(off);
        for free in &group.frees {
            group.rows.push(take(&mut row[*free]));
            held[*free] = false;
        }
    }

    fn side(&mut self, side: Side, root: &Root, parts: &[Part], normal: impl FnOnce() -> Vector, off: f64) {
        let pushes = !matches!(side, Side::OrDeeper { deepest: false } | Side::Deeper { deepest: false });
        let own = self.along(root, parts, &normal(), if pushes { higher(off, 0.0) } else { 0.0 });
        let out = match side {
            Side::Own | Side::Deeper { .. } => self.model.side(off),
            Side::OrDeeper { .. } => self.model.or_deeper(off),
        };
        out[self.own..][..ROOT].copy_from_slice(&own);
        out[self.roots..].copy_from_slice(&self.row);
        self.row.fill(0.0);
        self.held.fill(false);
    }

    fn lowest(&mut self, _: usize) {}
}

impl Fit<'_> {
    fn nudged(&self, free: usize, x: f64, angles: &mut [f64]) -> f64 {
        let step = if x + NUDGE < self.task.ends[free][1] { NUDGE } else { -NUDGE };
        angles.copy_from_slice(&self.now.angles);
        self.task.moved[span(&self.task.first_moved, free)].iter().for_each(|column| angles[*column] += step);
        step
    }

    fn bends(&self, x: &[f64]) -> Bends {
        let (figure, task, now) = (self.figure, self.task, &self.now);
        let mut own: Vec<Vec<(usize, Vector)>> = vec![Vec::new(); figure.joints()];
        let (mut angles, mut q) = (now.angles.clone(), now.composed.clone());
        for (free, x) in x.iter().enumerate() {
            let step = self.nudged(free, *x, &mut angles);
            q.copy_from_slice(&now.composed);
            for column in &task.moved[span(&task.first_moved, free)] {
                let joint = figure.first_axis.partition_point(|first| first <= column) - 1;
                q[joint] = figure.composed(joint, &angles);
            }
            figure.driven(&mut angles, &mut q);
            for (joint, (there, here)) in q.iter().zip(&now.q).enumerate().skip(1).filter(|(_, (a, b))| a != b) {
                let [x, y, z, w] = multiplied(*there, back(*here));
                let above = &now.world[figure.parents[joint] as usize];
                let turn = [x, y, z].map(|x| 2.0 * x * w.signum() / step);
                let turn = from_fn(|r| dot(&[above[r][0], above[r][1], above[r][2]], &turn));
                own[joint].push((free, turn));
            }
        }
        let mut along: Vec<Vec<Bend>> = vec![Vec::new(); figure.joints()];
        for joint in 1..figure.joints() {
            let (mut chain, at) = (along[figure.parents[joint] as usize].clone(), now.world[joint].map(|row| row[3]));
            for (free, turn) in &own[joint] {
                let bend = Bend { free: *free, turn: *turn, push: cross(&at, turn) };
                match chain.binary_search_by_key(free, |other| other.free) {
                    Ok(k) => {
                        chain[k].turn = plus(&chain[k].turn, &bend.turn);
                        chain[k].push = plus(&chain[k].push, &bend.push);
                    }
                    Err(k) => chain.insert(k, bend),
                }
            }
            along[joint] = chain;
        }
        Bends { own, along }
    }

    fn rule_slopes(&mut self, x: &[f64], roots: usize, model: &mut Model) {
        let (terms, mut angles) = (self.past.len(), self.now.angles.clone());
        let (mut there, mut steps) = (vec![0.0; terms * x.len()], vec![0.0; x.len()]);
        for (k, out) in there.chunks_exact_mut(terms).enumerate() {
            steps[k] = self.nudged(k, x[k], &mut angles);
            self.ruled_rows(&angles, out);
        }
        for (rule, here) in self.past.iter().enumerate().filter(|(_, here)| here.is_finite()) {
            let own = there.iter().skip(rule).step_by(terms).zip(&steps).map(|(there, step)| (there - here) / step);
            let slopes = model.side(*here)[roots..].iter_mut();
            slopes.zip(own).for_each(|(out, slope)| *out = if slope.is_finite() { slope } else { 0.0 });
        }
    }

    fn square_of_the_root(&self, t: usize, own: &[f64], whole: usize, gram: &mut [f64], pull: &mut [f64]) {
        let (touch, within) = (&self.touches[t], self.task.held_within);
        let away = self.drift(t, own);
        for k in 0..3 {
            let (much, turn, push) = (1.0_f64.to_degrees() / touch.loose, ROOT * t + k, ROOT * t + 3 + k);
            gram[turn * (whole + 1)] += much * much;
            pull[turn] += much * much * own[k];
            gram[push * (whole + 1)] += 1.0 / (SHIFT * SHIFT);
            pull[push] += own[3 + k] / (SHIFT * SHIFT);
            pull[push] += (0..3).fold(0.0, |sum, r| sum + touch.adrift[r][k] * away[r]) / within;
            for n in k..3 {
                let both = (0..3).fold(0.0, |sum, r| sum + touch.adrift[r][k] * touch.adrift[r][n]);
                gram[push * whole + ROOT * t + 3 + n] += both / (within * within);
            }
        }
    }
}

impl Problem for Fit<'_> {
    fn cost(&mut self, x: &[f64]) -> f64 {
        let roots = self.roots();
        self.asked.clear();
        self.asked.extend_from_slice(x);
        self.turn_to(&x[roots..]);
        let mut sum = x[roots..].iter().zip(self.task.unit.iter()).fold(0.0, |sum, (x, unit)| sum + (x / unit).powi(2));
        if self.ruled {
            let (angles, mut past) = (self.now.angles.clone(), take(&mut self.past));
            self.ruled_rows(&angles, &mut past);
            sum = past.iter().fold(sum, |sum, past| sum + higher(*past, 0.0).powi(2));
            self.past = past;
        }
        for (t, own) in x[..roots].chunks_exact(ROOT).enumerate() {
            let (loose, away) = (self.touches[t].loose, self.drift(t, own));
            let near = |k: usize| (own[k].to_degrees() / loose).powi(2) + (own[3 + k] / SHIFT).powi(2);
            let mut taken = Sum { of_squares: dot(&away, &away) + near(0) + near(1) + near(2), ..Sum::default() };
            self.look(t, own, &mut taken);
            sum += taken.of_squares;
            let rests = self.touches[t].guided.iter_mut().filter_map(|guided| guided.rests.as_mut());
            for (rests, lowest) in rests.zip(taken.lowest).filter(|(rests, lowest)| !rests.met.contains(lowest)) {
                rests.met.push(lowest);
                self.learned = true;
            }
        }
        0.5 * sum
    }

    fn slopes_there(&mut self, model: &mut Model) {
        let (roots, many, whole) = (self.roots(), self.task.unit.len(), model.pull.len());
        let x = take(&mut self.asked);
        self.learned = false;
        for (k, unit) in self.task.unit.iter().enumerate() {
            let much = 1.0 / unit;
            model.gram[(roots + k) * (whole + 1)] = much * much;
            model.pull[roots + k] = much * much * x[roots + k];
        }
        let (bends, groups) = (self.bends(&x[roots..]), Vec::new());
        let (row, held) = (vec![0.0; many], vec![false; many]);
        let loads = vec![Load::default(); self.figure.joints()];
        let mut slopes = Slopes { bends, loads, row, held, groups, turning: [[0.0; 3]; 3], own: 0, roots, model };
        for (t, own) in x[..roots].chunks_exact(ROOT).enumerate() {
            (slopes.turning, slopes.own) = (turning_of(&from_fn(|k| own[k])), ROOT * t);
            self.look(t, own, &mut slopes);
            slopes.square();
            slopes.curve(self.figure, &self.now.world, &Root::of(&self.touches[t], own));
            self.square_of_the_root(t, own, whole, &mut slopes.model.gram, &mut slopes.model.pull);
        }
        if self.ruled {
            self.rule_slopes(&x[roots..], roots, model);
        }
        for k in 0..whole {
            for n in 0..k {
                model.gram[k * whole + n] = model.gram[n * whole + k];
            }
        }
        self.asked = x;
    }

    fn learned(&mut self) -> bool {
        self.learned
    }
}
