#![allow(dead_code)]

use crate::algebra::dot as along;
use crate::bounded::{Ends, Problem, least};
use crate::figure::{
    Figure, LIMIT, Masses, Place, Rows, Rules, STILL, Space, Turn, Vector, about, dot, minus, multiplied, norm, plus,
    rotated, rows, span,
};
use crate::handed::{Given, higher, lower};
use crate::shapes::{Shape, Spot};
use crate::tiles::{Skin, ways_along};
use crate::touching::{NEAR, TOUCH, standing, sunk};
use std::array::from_fn;
use std::mem::take;

const ALONG: f64 = 2e-3;
const BEARS: f64 = 2e-3;
const SPREAD: f64 = 10e-3;
const CENTRE: f64 = 3e-3;
const DEEPER: f64 = 0.5e-3;
const SHIFT: f64 = 0.2;
const SHALLOW: f64 = 1e-3;
const INSIDE: f64 = 0.014;
const FINE: f64 = 0.15;
const ALIKE: f64 = 1e-9;
const NUDGE: f64 = 0.02;
const ROOT_NUDGE: f64 = 1e-4;
const EVALUATIONS: usize = 12;
const ROOT: usize = 6;
const NONE: usize = usize::MAX;
const NOWHERE: Place<3> = [[0.0; 4]; 3];

#[repr(C)]
pub struct Task<'a> {
    pub even: bool,
    pub ruled: bool,
    pub held_within: f64,
    pub base: Given<'a, f64>,
    pub first_moved: Given<'a, usize>,
    pub moved: Given<'a, usize>,
    pub ends: Given<'a, [f64; 2]>,
    pub unit: Given<'a, f64>,
    pub twin: Given<'a, usize>,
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

struct Region {
    points: Vec<usize>,
    tiles: Vec<[usize; 3]>,
}

impl Region {
    fn of(skin: &Skin, vertices: &[usize]) -> Self {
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

    fn lowest(&self, skin: &Skin, ways: &[[f64; 4]]) -> (f64, usize) {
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

struct Guided {
    point: usize,
    at: Vector,
    fixes: Rows,
    rests: Option<(usize, Vector, f64)>,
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

struct Touch<'a> {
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
    angles: Vec<f64>,
    composed: Vec<Turn>,
    driven: Vec<f64>,
    q: Vec<Turn>,
    world: Vec<Place<3>>,
    bones: Vec<Place<3>>,
}

pub struct Fit<'a> {
    figure: &'a Figure<'a>,
    rules: &'a Rules<'a>,
    skin: &'a Skin<'a>,
    light: &'a Skin<'a>,
    task: &'a Task<'a>,
    pub free: Vec<usize>,
    pub x: Vec<f64>,
    cloud: Cloud,
    standing: usize,
    centre: usize,
    regions: Vec<Region>,
    touches: Vec<Touch<'a>>,
    ruled: bool,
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
            rests: (region != NONE).then_some((region, [x, y, z], height)),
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
            free: (0..task.unit.len()).collect(),
            x: vec![0.0; ROOT * touches.len() + task.unit.len()],
            standing: cloud.many(),
            cloud,
            centre,
            regions: regions.collect(),
            touches,
            ruled: task.ruled,
            now: Pose {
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
        let Self { figure, task, now, free, cloud, .. } = self;
        let Pose { angles, composed, driven, q, world, bones } = now;
        angles.copy_from_slice(&task.base);
        for (own, x) in free.iter().zip(x) {
            task.moved[span(&task.first_moved, *own)].iter().for_each(|column| angles[*column] += x);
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
        cloud.pose(bones);
    }

    fn look(&self, t: usize, own: &[f64], mut row: impl FnMut(&Root, &[Part], &Vector, f64)) {
        let Self { cloud, skin, regions, now, task, .. } = self;
        let touch = &self.touches[t];
        let root = Root::of(touch, own);
        let mut row = |parts: &[Part], normal: &Vector, off: f64| row(&root, parts, normal, off);
        let axis = |k: usize, unit: f64| -> Vector { from_fn(|n| if n == k { 1.0 / unit } else { 0.0 }) };
        for linked in &touch.linked {
            let parts = cloud.of(linked.point);
            let miss = minus(&root.put(parts), &linked.at);
            (0..3).for_each(|k| row(parts, &axis(k, linked.within), miss[k] / linked.within));
        }
        for guided in &touch.guided {
            let (parts, fixes, within) = (cloud.of(guided.point), &guided.fixes, task.held_within);
            let miss = minus(&root.put(parts), &guided.at);
            let fixed = rotated(fixes, &miss);
            for k in 0..3 {
                let way = minus(&axis(k, ALONG), &fixes[k].map(|x| x / ALONG));
                row(parts, &way, (miss[k] - fixed[k]) / ALONG);
            }
            if let Some((region, normal, height)) = &guided.rests {
                let (mut ways, lift) = (Vec::new(), dot(&root.at, normal));
                ways_along(&root.seen(normal), &now.bones, &mut ways);
                ways.iter_mut().for_each(|way| way[3] += lift);
                let (lowest, point) = regions[*region].lowest(skin, &ways);
                let parts = skin.held(point).map(|(bone, share)| Part::of(bone, skin.points[point], share));
                let parts: Vec<Part> = parts.map(|part| part.posed(&now.bones)).collect();
                row(&parts, &normal.map(|x| x / within), (lowest - height) / within);
            } else {
                (0..3).for_each(|k| row(parts, &fixes[k].map(|x| x / within), fixed[k] / within));
            }
        }
        for solid in &touch.solids {
            let mut spread = vec![([0.0; 2], Vec::<Part>::new()); solid.groups.len()];
            for watched in solid.seen() {
                let parts = cloud.of(watched.point);
                let p = root.put(parts);
                let off = solid.shape.distance(&p);
                if watched.group == NONE {
                    let deep = lower(0.0, off - lower(watched.off, SHALLOW));
                    let way = if deep < 0.0 { solid.shape.away(&p) } else { [0.0; 3] };
                    row(parts, &way.map(|x| x / DEEPER), deep / DEEPER);
                    continue;
                }
                row(parts, &solid.shape.away(&p).map(|x| x / BEARS), (off - watched.off) / BEARS);
                if solid.is_floor() {
                    let (sums, all) = &mut spread[watched.group];
                    *sums = [sums[0] + p[0] - watched.at[0], sums[1] + p[2] - watched.at[2]];
                    for part in parts {
                        match all.iter_mut().find(|other| other.bone == part.bone) {
                            Some(other) => other.share = from_fn(|k| other.share[k] + part.share[k]),
                            None => all.push(*part),
                        }
                    }
                }
            }
            if solid.is_floor() {
                for ((sums, parts), many) in spread.iter().zip(&solid.groups) {
                    let unit = many * SPREAD;
                    [0, 2].iter().zip(sums).for_each(|(k, sum)| row(parts, &axis(*k, unit), sum / unit));
                }
            }
        }
        let parts = cloud.of(self.centre);
        let at = root.put(parts);
        [0, 2].iter().zip(touch.over).for_each(|(k, over)| row(parts, &axis(*k, CENTRE), (at[*k] - over) / CENTRE));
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
        out.iter_mut().zip(self.task.per.iter()).for_each(|(out, per)| *out = higher(*out, 0.0) / per);
    }

    fn breaks_a_rule(&mut self, x: &[f64]) -> bool {
        self.turn_to(x);
        let (angles, mut past) = (self.now.angles.clone(), vec![0.0; self.rules.terms()]);
        self.excess(&angles, &mut past);
        let contact = self.rules.terms() - self.rules.pairs.len();
        past.iter()
            .zip(self.task.per.iter())
            .enumerate()
            .any(|(k, (past, per))| *past > if k < contact { *per } else { 0.0 })
    }

    pub fn solve(&mut self) {
        let roots = (0..self.roots()).map(|_| [f64::NEG_INFINITY, f64::INFINITY]);
        let ends: Vec<[f64; 2]> = roots.chain(self.free.iter().map(|own| self.task.ends[*own])).collect();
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
        let Self { skin, light, now, cloud, centre, touches, .. } = self;
        for (touch, own) in touches.iter_mut().zip(x.chunks_exact(ROOT)) {
            let root = Root::of(touch, own);
            let bones: Vec<Place<3>> = now.bones.iter().map(|bone| root.under(bone)).collect();
            let shapes = touch.solids.iter().map(|solid| solid.numbers);
            if touch.stands
                && let Some((inside, Some(out))) = standing(light, &bones, shapes, &root.put(cloud.of(*centre)))
                && inside < 0.9 * INSIDE
            {
                found = true;
                touch.over = from_fn(|k| touch.over[k] - (INSIDE - inside) * out[k]);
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

    pub fn settled(&mut self) -> bool {
        let (roots, many) = (self.roots(), self.free.len());
        let fine: Vec<bool> = self.x[roots..].iter().map(|x| x.abs() >= FINE).collect();
        let twin = |own: usize| self.free.iter().position(|other| *other == self.task.twin[own]);
        let stays = |k: usize| fine[k] || self.task.even && twin(self.free[k]).is_some_and(|twin| fine[twin]);
        let kept: Vec<usize> = (0..many).filter(|k| stays(*k)).collect();
        self.x = self.x[..roots].iter().copied().chain(kept.iter().map(|k| self.x[roots + k])).collect();
        self.free = kept.iter().map(|k| self.free[*k]).collect();
        kept.len() < many
    }
}

fn far(rows: &[f64]) -> f64 {
    along(rows, rows)
}

impl Fit<'_> {
    fn rows_at(&self, t: usize, own: &[f64]) -> Vec<f64> {
        let mut out = Vec::new();
        self.look(t, own, |_, _, _, off| out.push(off));
        out
    }

    fn nudge_of(&self, k: usize, x: f64) -> f64 {
        if x + NUDGE < self.task.ends[self.free[k]][1] { NUDGE } else { -NUDGE }
    }
}

impl Problem for Fit<'_> {
    fn cost(&mut self, x: &[f64]) -> f64 {
        let roots = self.roots();
        self.asked.clear();
        self.asked.extend_from_slice(x);
        self.turn_to(&x[roots..]);
        let units = self.free.iter().map(|own| self.task.unit[*own]);
        let mut sum = x[roots..].iter().zip(units).fold(0.0, |sum, (x, unit)| sum + (x / unit).powi(2));
        if self.ruled {
            let (angles, mut past) = (self.now.angles.clone(), take(&mut self.past));
            self.ruled_rows(&angles, &mut past);
            sum += far(&past);
            self.past = past;
        }
        for (t, own) in x[..roots].chunks_exact(ROOT).enumerate() {
            let loose = self.touches[t].loose;
            let mut own_sum = far(&self.drift(t, own));
            own_sum +=
                (0..3).fold(0.0, |sum, k| sum + (own[k].to_degrees() / loose).powi(2) + (own[3 + k] / SHIFT).powi(2));
            self.look(t, own, |_, _, _, off| own_sum += off * off);
            sum += own_sum;
        }
        0.5 * sum
    }

    fn slopes_there(&mut self, gram: &mut [f64], pull: &mut [f64]) {
        let (roots, many, whole) = (self.roots(), self.free.len(), pull.len());
        gram.fill(0.0);
        pull.fill(0.0);
        let mut x = take(&mut self.asked);
        for (k, own) in self.free.iter().enumerate() {
            let much = 1.0 / self.task.unit[*own];
            gram[(roots + k) * (whole + 1)] = much * much;
            pull[roots + k] = much * much * x[roots + k];
        }
        let touches = self.touches.len();
        let here: Vec<Vec<f64>> = (0..touches).map(|t| self.rows_at(t, &x[ROOT * t..][..ROOT])).collect();
        let mut columns: Vec<Vec<f64>> = here.iter().map(|rows| vec![0.0; rows.len() * (ROOT + many)]).collect();
        for (t, columns) in columns.iter_mut().enumerate() {
            for (k, column) in columns.chunks_exact_mut(here[t].len()).take(ROOT).enumerate() {
                let mut own: [f64; ROOT] = from_fn(|n| x[ROOT * t + n]);
                own[k] += ROOT_NUDGE;
                slope(&self.rows_at(t, &own), &here[t], ROOT_NUDGE, column);
            }
        }
        let mut rules = vec![0.0; if self.ruled { self.past.len() * many } else { 0 }];
        for k in 0..many {
            let (was, step) = (x[roots + k], self.nudge_of(k, x[roots + k]));
            x[roots + k] = was + step;
            self.turn_to(&x[roots..]);
            x[roots + k] = was;
            for (t, columns) in columns.iter_mut().enumerate() {
                let there = self.rows_at(t, &x[ROOT * t..][..ROOT]);
                slope(&there, &here[t], step, &mut columns[(ROOT + k) * there.len()..][..there.len()]);
            }
            if self.ruled {
                let (angles, mut past) = (self.now.angles.clone(), vec![0.0; self.past.len()]);
                self.ruled_rows(&angles, &mut past);
                slope(&past, &self.past, step, &mut rules[k * past.len()..][..past.len()]);
            }
        }
        for (t, (columns, rows)) in columns.iter().zip(&here).enumerate() {
            square(columns, rows, |k| if k < ROOT { ROOT * t + k } else { roots + k - ROOT }, whole, gram, pull);
            self.square_of_the_root(t, &x[ROOT * t..][..ROOT], whole, gram, pull);
        }
        if self.ruled {
            square(&rules, &self.past, |k| roots + k, whole, gram, pull);
        }
        for k in 0..whole {
            for n in 0..k {
                gram[k * whole + n] = gram[n * whole + k];
            }
        }
        self.asked = x;
    }
}

impl Fit<'_> {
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

fn slope(there: &[f64], here: &[f64], step: f64, out: &mut [f64]) {
    for ((out, there), here) in out.iter_mut().zip(there).zip(here) {
        *out = (there - here) / step;
    }
}

fn square(
    columns: &[f64],
    rows: &[f64],
    place: impl Fn(usize) -> usize,
    whole: usize,
    gram: &mut [f64],
    pull: &mut [f64],
) {
    let columns: Vec<&[f64]> = columns.chunks_exact(rows.len()).collect();
    for (k, one) in columns.iter().enumerate() {
        pull[place(k)] += along(one, rows);
        for (n, other) in columns.iter().enumerate().skip(k) {
            gram[place(k) * whole + place(n)] += along(one, other);
        }
    }
}
