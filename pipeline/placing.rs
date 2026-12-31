mod algebra;
mod figure;
mod handed;
mod holding;
mod morphs;
mod points;
mod reaching;
mod regions;
mod resting;
mod shapes;
mod tiles;

use figure::{
    Figure, Masses, Place, STILL, Turn, Vector, back, between, minus, multiplied, plus, rotated, span, transposed,
};
use handed::{Filled, Given};
use holding::{Anchors, Body, Held, LINE, PLANE, POINT, Scratch, Target, axis, share_that_holds, turned};
use reaching::{Limb, Reaching, Trouble, turn_of};
use regions::Regions;
use std::array::from_fn;
use tiles::Skin;

const NONE: usize = usize::MAX;

#[repr(C)]
pub struct Limbs<'a> {
    pub joints: Given<'a, [usize; 3]>,
    pub arms: Given<'a, bool>,
    pub feet: Given<'a, [usize; 2]>,
    pub soles: Given<'a, [f64; 3]>,
    pub first_girdle: Given<'a, usize>,
    pub girdle: Given<'a, usize>,
}

#[repr(C)]
pub struct Targets<'a> {
    pub kinds: Given<'a, usize>,
    pub points: Given<'a, [f64; 3]>,
    pub directions: Given<'a, [f64; 3]>,
    pub tilted: Given<'a, bool>,
    pub halves: Given<'a, [f64; 3]>,
}

#[repr(C)]
pub struct Timeline<'a> {
    pub rate: f64,
    pub gravity: [f64; 3],
    pub frames: Given<'a, usize>,
    pub first_held: Given<'a, usize>,
    pub held: Given<'a, [usize; 2]>,
    pub first_reach: Given<'a, usize>,
    pub reach: Given<'a, usize>,
    pub moved: Given<'a, [usize; 3]>,
    pub keys: Given<'a, f64>,
    pub plumb_at: Given<'a, f64>,
    pub plumb: Given<'a, bool>,
}

type Hold = Vec<(usize, Option<Target>)>;
type Failure = (usize, Trouble);

struct Shift {
    from: usize,
    until: f64,
    by: Vector,
}

struct Fading {
    limb: usize,
    from: usize,
    until: f64,
    turns: Vec<(usize, Turn)>,
}

#[derive(Clone, Copy)]
struct Takeoff {
    frame: usize,
    turn: Turn,
}

struct State {
    fixed: Vec<Held>,
    pins: Vec<Held>,
    near: Vector,
    turn: Turn,
    bent: Vec<Limb>,
    soft: Vec<bool>,
    started: bool,
    fading: Vec<Fading>,
    shifts: Vec<Shift>,
    takeoff: Option<Takeoff>,
}

struct Placed<'a> {
    q: &'a mut [Turn],
    root: &'a mut [Vector],
}

struct Stage<'a> {
    body: Body<'a>,
    reaching: &'a Reaching<'a>,
    limbs: &'a Limbs<'a>,
    targets: &'a Targets<'a>,
    times: &'a Timeline<'a>,
}

fn ease(s: f64) -> f64 {
    s * s * (3.0 - 2.0 * s)
}

impl Targets<'_> {
    fn of(&self, n: usize) -> Target {
        Target {
            kind: self.kinds[n],
            point: self.points[n],
            direction: self.directions[n],
            tilted: self.tilted[n],
            half: self.halves[n],
        }
    }
}

fn alike(a: &Target, b: &Target) -> bool {
    a.kind == b.kind && a.point == b.point && a.direction == b.direction
}

fn eases_over(before: &[Held], now: &[Held], made: &[bool]) -> bool {
    let was = |anchor: usize| before.iter().find(|held| held.anchor == anchor);
    let taken = now.iter().filter(|held| was(held.anchor).is_none()).count();
    let changed = taken > 0 || before.len() > now.len() - taken;
    let steady = |held: &Held| was(held.anchor).map_or(made[held.anchor], |was| alike(&was.target, &held.target));
    !before.is_empty() && changed && now.iter().all(steady)
}

fn on_targets(hold: &Hold) -> Vec<Held> {
    hold.iter().filter_map(|(anchor, target)| target.map(|target| Held { anchor: *anchor, target })).collect()
}

fn anchor_in(held: &[Held], anchor: usize) -> Option<Held> {
    held.iter().find(|held| held.anchor == anchor).copied()
}

impl Stage<'_> {
    fn hold(&self, entry: usize) -> Hold {
        let own = &self.times.held[span(&self.times.first_held, entry)];
        own.iter().map(|[anchor, target]| (*anchor, (*target != NONE).then(|| self.targets.of(*target)))).collect()
    }

    fn reach(&self, entry: usize) -> &[usize] {
        &self.times.reach[span(&self.times.first_reach, entry)]
    }

    fn carries(&self, limb: usize, anchor: usize) -> bool {
        let (joint, top) = (self.body.anchors.joints[anchor], self.limbs.joints[limb][0]);
        joint >= 0 && self.body.figure.below(top).binary_search(&(joint as usize)).is_ok()
    }

    fn owned(&self, reach: &[usize], anchor: usize) -> bool {
        reach.iter().any(|limb| match self.limbs.arms[*limb] {
            true => self.carries(*limb, anchor),
            false => self.limbs.feet[*limb].contains(&anchor),
        })
    }

    fn soft(&self, reach: &[usize]) -> Vec<bool> {
        (0..self.body.anchors.joints.len()).map(|anchor| self.owned(reach, anchor)).collect()
    }

    fn legs(&self, reach: &[usize], fixed: &[Held], world: &[Place<3>], written: &Hold) -> Vec<Limb> {
        let limb = |limb: &usize| match self.limbs.arms[*limb] {
            true => self.arm(*limb, fixed, world, written),
            false => self.leg(*limb, fixed, world),
        };
        reach.iter().filter_map(limb).collect()
    }

    fn leg(&self, limb: usize, fixed: &[Held], world: &[Place<3>]) -> Option<Limb> {
        let (joints, sole) = (self.limbs.joints[limb], self.limbs.soles[limb]);
        let [heel, ball] = self.limbs.feet[limb].map(|anchor| anchor_in(fixed, anchor));
        let held = vec![heel?, ball?];
        let level = held.iter().find(|held| held.target.kind == PLANE).map(|held| [sole, held.target.direction]);
        let keep = level.is_none().then(|| [sole, rotated(&turn_of(&world[joints[2]]), &sole)]);
        let keep = keep.into_iter().collect();
        Some(Limb { joints: joints.to_vec(), held, keep, level, girdle: Vec::new(), knee: Some(joints[1]) })
    }

    fn arm(&self, limb: usize, fixed: &[Held], world: &[Place<3>], written: &Hold) -> Option<Limb> {
        let mut own = fixed.iter().filter(|held| self.carries(limb, held.anchor));
        let (Some(held), None) = (own.next().copied(), own.next()) else { return None };
        let last = self.body.anchors.joints[held.anchor] as usize;
        let above =
            |joint: &usize| (*joint != self.limbs.joints[limb][0]).then(|| self.body.figure.parents[*joint] as usize);
        let mut joints: Vec<usize> = std::iter::successors(Some(last), above).collect();
        joints.reverse();
        let ahead = turn_of(&world[last]);
        let own = transposed(&ahead);
        let source = written.iter().find(|(anchor, _)| *anchor == held.anchor);
        let source = source.map_or(Some(held.target), |(_, target)| *target);
        let along = |direction: Vector| vec![[rotated(&own, &direction), direction]];
        let keep = match source {
            Some(source) if source.kind == LINE => along(source.direction),
            Some(source) if source.tilted => Vec::new(),
            Some(source) if source.kind == PLANE && held.target.kind == PLANE => along(held.target.direction),
            _ => [0, 1].map(|k| [axis(k), own[k]]).to_vec(),
        };
        let held = if self.reaching.align && held.target.kind == LINE {
            let at = world[joints[0]].map(|r| r[3]);
            Held { target: Target::at(minus(&at, &held.target.off(&at))), ..held }
        } else {
            held
        };
        let girdle = self.limbs.girdle[span(&self.limbs.first_girdle, limb)].to_vec();
        Some(Limb { joints, held: vec![held], keep, level: None, girdle, knee: None })
    }

    fn time(&self, f: usize) -> f64 {
        f as f64 / self.times.rate
    }

    fn frame_of(&self, time: f64) -> usize {
        (time * self.times.rate).round_ties_even() as usize
    }

    fn next_key(&self, f: usize) -> f64 {
        self.times.keys.iter().copied().find(|key| self.frame_of(*key) > f).unwrap_or(self.time(f))
    }

    fn kept(&self, f: usize, from: usize, until: f64) -> f64 {
        let span = until - self.time(from);
        let since = (f - from) as f64 / self.times.rate;
        1.0 - ease(if span > 0.0 { (since / span).min(1.0) } else { f64::from(u8::from(f > from)) })
    }

    fn fade(&self, q: &mut [Turn], f: usize, fading: &mut Vec<Fading>) {
        for Fading { from, until, turns, .. } in fading.iter().filter(|fading| fading.from < f) {
            let kept = self.kept(f, *from, *until);
            for (joint, turn) in turns {
                q[*joint] = multiplied(between(STILL, *turn, kept), q[*joint]);
            }
            self.body.figure.eased_of(q, |joint| turns.iter().any(|(own, _)| *own == joint));
        }
        fading.retain(|fading| self.time(f) < fading.until);
    }

    fn fly(
        &self,
        rotations: &[Turn],
        placed: &mut Placed,
        from: Takeoff,
        to: usize,
        turn: Turn,
        scratch: &mut Scratch,
    ) {
        let joints = self.body.figure.joints();
        let own = |f: usize| f * joints..(f + 1) * joints;
        let [a, b] = [from.frame, to].map(|f| self.body.centre(&placed.q[own(f)], &placed.root[f], scratch));
        let whole = (to - from.frame) as f64 / self.times.rate;
        for f in from.frame + 1..to {
            let t = (f - from.frame) as f64 / self.times.rate;
            placed.q[f * joints] = multiplied(between(from.turn, turn, t / whole), rotations[f * joints]);
            let own = self.body.centre(&placed.q[own(f)], &[0.0; 3], scratch);
            let fallen = 0.5 * t * (t - whole);
            placed.root[f] = from_fn(|k| a[k] + (b[k] - a[k]) * t / whole + self.times.gravity[k] * fallen - own[k]);
        }
    }

    fn begin(
        &self,
        q: &[Turn],
        entry: usize,
        state: &mut State,
        placed: &Placed,
        made: &mut [bool],
        scratch: &mut Scratch,
    ) -> Result<(), Trouble> {
        let (hold, reach, first) = (self.hold(entry), self.reach(entry), !state.started);
        state.started = true;
        if first {
            state.fixed = on_targets(&hold);
            state.soft = self.soft(reach);
        }
        let (mut turn, mut root) = self.body.placement(q, &state.fixed, &state.near, state.turn, &state.soft, scratch);
        let mut own = turned(q, turn);
        self.body.stand(&own, &root, scratch);
        if first {
            state.bent = self.legs(reach, &state.fixed, &scratch.world, &hold);
        }
        if !state.bent.is_empty() {
            (turn, root, own) = self.body.settle(self.reaching, &state.bent, q, (turn, root), &state.fixed, scratch)?;
        }
        if let (true, Some(from)) = (first, state.takeoff) {
            let joints = self.body.figure.joints();
            let took = &placed.q[from.frame * joints..][..joints];
            let off = minus(
                &self.body.centre(took, &placed.root[from.frame], scratch),
                &self.body.centre(&own, &root, scratch),
            );
            let held = rotated(&share_that_holds(&state.fixed, &state.soft), &off);
            root = plus(&root, &minus(&off, &held));
        }
        let _ = turn;
        self.body.stand(&own, &root, scratch);
        if !first {
            let new = |anchor: usize| self.owned(reach, anchor) && anchor_in(&state.fixed, anchor).is_none();
            let taken = hold.iter().filter(|(anchor, _)| new(*anchor));
            let taken = taken.filter_map(|(anchor, target)| target.map(|target| Held { anchor: *anchor, target }));
            let taken: Vec<Held> = taken.collect();
            let all: Vec<Held> = state.fixed.iter().chain(&taken).copied().collect();
            let mut coming = self.legs(reach, &all, &scratch.world, &hold);
            coming.retain(|leg| leg.held.iter().any(|held| anchor_in(&taken, held.anchor).is_some()));
            if !coming.is_empty() {
                self.body.bend(self.reaching, &coming, &mut own, &root, scratch)?;
                self.body.stand(&own, &root, scratch);
            }
        }
        let pinned = |anchor: usize, target: &Option<Target>| {
            target.is_none_or(|target| target.kind != POINT && self.owned(reach, anchor))
        };
        let mut pins = Vec::new();
        for (anchor, _) in hold.iter().filter(|(anchor, target)| pinned(*anchor, target)) {
            let known = anchor_in(&state.pins, *anchor);
            made[*anchor] |= known.is_none();
            let point = || Target::at(self.body.point(*anchor, &scratch.world));
            pins.push(known.unwrap_or_else(|| Held { anchor: *anchor, target: point() }));
        }
        state.fixed = hold
            .iter()
            .map(|(anchor, target)| {
                anchor_in(&pins, *anchor).or(target.map(|target| Held { anchor: *anchor, target })).unwrap()
            })
            .collect();
        state.pins = pins;
        state.bent = self.legs(reach, &state.fixed, &scratch.world, &hold);
        state.soft.fill(false);
        state.bent.iter().flat_map(|leg| &leg.held).for_each(|held| state.soft[held.anchor] = true);
        Ok(())
    }

    fn frame(
        &self,
        rotations: &[Turn],
        f: usize,
        state: &mut State,
        placed: &mut Placed,
        scratch: &mut Scratch,
    ) -> Result<(), Trouble> {
        let joints = self.body.figure.joints();
        let own = f * joints..(f + 1) * joints;
        let q = &rotations[own.clone()];
        let begins: Vec<usize> = (0..self.times.frames.len()).filter(|entry| self.times.frames[*entry] == f).collect();
        if let Some(from) = state.takeoff {
            if begins.is_empty() {
                self.fade(&mut placed.q[own], f, &mut state.fading);
                return Ok(());
            }
            (state.near, state.turn, state.started) = (placed.root[from.frame], from.turn, false);
            state.pins.clear();
        }
        let (start, start_soft) = (state.fixed.clone(), state.soft.clone());
        let (mut reached, mut made) = (state.bent.clone(), vec![false; state.soft.len()]);
        let (mut changes, mut flies) = (false, false);
        for entry in begins {
            if self.times.first_held[entry] == self.times.first_held[entry + 1] {
                flies = true;
                continue;
            }
            changes = true;
            self.begin(q, entry, state, placed, &mut made, scratch)?;
            for leg in &state.bent {
                match reached.iter_mut().find(|own| own.joints[0] == leg.joints[0]) {
                    Some(own) => *own = leg.clone(),
                    None => reached.push(leg.clone()),
                }
            }
        }
        for [_, anchor, target] in self.times.moved.iter().filter(|[frame, ..]| *frame == f) {
            let held = state.fixed.iter_mut().chain(state.bent.iter_mut().flat_map(|leg| &mut leg.held));
            held.filter(|held| held.anchor == *anchor).for_each(|held| held.target = self.targets.of(*target));
        }
        let reaching = |limb: usize, legs: &[Limb]| legs.iter().any(|leg| leg.joints[0] == limb);
        reached.retain(|leg| changes && !reaching(leg.joints[0], &state.bent));
        let mut gone = reached;
        let before = (state.near, state.turn);
        let (mut turn, mut root) = self.body.placement(q, &state.fixed, &state.near, state.turn, &state.soft, scratch);
        if !flies && state.takeoff.is_none() && eases_over(&start, &state.fixed, &made) {
            let kept = self.body.placement(q, &start, &before.0, before.1, &start_soft, scratch).1;
            let by = rotated(&share_that_holds(&state.fixed, &state.soft), &minus(&kept, &root));
            state.shifts.push(Shift { from: f, until: self.next_key(f), by });
        }
        for Shift { from, until, by } in &state.shifts {
            let kept = self.kept(f, *from, *until);
            root = from_fn(|k| root[k] + kept * by[k]);
        }
        state.shifts.retain(|shift| self.time(f) < shift.until);
        let mut now = turned(q, turn);
        if !state.bent.is_empty() || !gone.is_empty() {
            let limbs: Vec<Limb> = state.bent.iter().chain(&gone).cloned().collect();
            (turn, root, now) = self.body.settle(self.reaching, &limbs, q, (turn, root), &state.fixed, scratch)?;
        }
        placed.q[own.clone()].copy_from_slice(&now);
        placed.root[f] = root;
        (state.near, state.turn) = (root, turn);
        if flies {
            gone.extend(state.bent.iter().cloned());
        }
        let replaced = |limb: usize| reaching(limb, &state.bent) || reaching(limb, &gone);
        state.fading.retain(|fading| !replaced(fading.limb));
        for leg in &gone {
            let turns = leg.joints.iter().map(|joint| (*joint, multiplied(now[*joint], back(q[*joint])))).collect();
            state.fading.push(Fading { limb: leg.joints[0], from: f, until: self.next_key(f), turns });
        }
        self.fade(&mut placed.q[own], f, &mut state.fading);
        if let Some(from) = state.takeoff.take() {
            self.fly(rotations, placed, from, f, turn, scratch);
        }
        if flies {
            state.takeoff = Some(Takeoff { frame: f, turn });
            state.shifts.clear();
        }
        Ok(())
    }

    fn clip(&self, rotations: &[Turn], placed: &mut Placed, scratch: &mut Scratch) -> Result<(), Failure> {
        let mut state = State {
            fixed: Vec::new(),
            pins: Vec::new(),
            near: [0.0; 3],
            turn: STILL,
            bent: Vec::new(),
            soft: vec![false; self.body.anchors.joints.len()],
            started: false,
            fading: Vec::new(),
            shifts: Vec::new(),
            takeoff: None,
        };
        let plumbed = self.times.plumb.iter().any(|plumb| *plumb);
        let mut holds = Vec::new();
        placed.q.copy_from_slice(rotations);
        for f in 0..placed.root.len() {
            let flown = state.takeoff.is_some() && !self.times.frames.contains(&f);
            self.frame(rotations, f, &mut state, placed, scratch).map_err(|trouble| (f, trouble))?;
            if plumbed {
                holds.push(if flown { Default::default() } else { (state.fixed.clone(), state.bent.clone()) });
            }
            if state.takeoff.is_some() {
                state.bent.clear();
                state.soft.fill(false);
            }
        }
        if plumbed { self.plumbed(placed, &holds, scratch) } else { Ok(()) }
    }

    fn plumbed(
        &self,
        placed: &mut Placed,
        holds: &[(Vec<Held>, Vec<Limb>)],
        scratch: &mut Scratch,
    ) -> Result<(), Failure> {
        let (at, joints) = (self.times.plumb_at.iter().map(|time| self.frame_of(*time)), self.body.figure.joints());
        let at: Vec<usize> = at.collect();
        let mut turned = |f: usize, placed: &Placed, angle: Option<f64>| {
            let (q, (held, limbs)) = (&placed.q[f * joints..][..joints], &holds[f]);
            self.body.plumb(q, &placed.root[f], held, limbs, angle, scratch).map_err(|trouble| (f, trouble))
        };
        let mut angles = Vec::new();
        for (f, plumb) in at.iter().zip(self.times.plumb.iter()) {
            angles.push(if *plumb { turned(*f, placed, None)?.2 } else { 0.0 });
        }
        for f in 0..placed.root.len() {
            let next = at.partition_point(|at| *at <= f).clamp(1, at.len().max(2) - 1).min(at.len() - 1);
            let k = next.saturating_sub(1);
            let whole = at[next] - at[k];
            let s = if whole > 0 { (f.saturating_sub(at[k]) as f64 / whole as f64).min(1.0) } else { 1.0 };
            let u = ease(s);
            if !(u < 1.0 && self.times.plumb[k] || u > 0.0 && self.times.plumb[next]) {
                continue;
            }
            let (q, root, _) = turned(f, placed, Some((1.0 - u) * angles[k] + u * angles[next]))?;
            placed.q[f * joints..][..joints].copy_from_slice(&q);
            placed.root[f] = root;
        }
        Ok(())
    }

    fn pose(&self, q: &[Turn], lift: f64, scratch: &mut Scratch) -> Result<(Vec<Turn>, Vector), Trouble> {
        let (hold, reach) = (self.hold(0), self.reach(0));
        let held: Vec<Held> =
            hold.iter().filter_map(|(anchor, target)| target.map(|target| Held { anchor: *anchor, target })).collect();
        let (mut turn, mut root) = (STILL, [0.0; 3]);
        if held.is_empty() {
            root = self.body.above_the_floor(q, lift, scratch);
        } else {
            (turn, root) = self.body.placement(q, &held, &root, turn, &self.soft(reach), scratch);
        }
        let mut own = turned(q, turn);
        self.body.stand(&own, &root, scratch);
        let bent = self.legs(reach, &held, &scratch.world, &hold);
        if !bent.is_empty() {
            (_, root, own) = self.body.settle(self.reaching, &bent, q, (turn, root), &held, scratch)?;
        }
        if self.times.plumb.iter().any(|plumb| *plumb) {
            (own, root, _) = self.body.plumb(&own, &root, &held, &bent, None, scratch)?;
        }
        Ok((own, root))
    }
}

fn told((frame, trouble): Failure, said: &mut [f64]) -> usize {
    said[0] = frame as f64;
    let mut say = |code: usize, limb: usize, about: usize, much: f64| {
        (said[1], said[2], said[3]) = (limb as f64, about as f64, much);
        code
    };
    match trouble {
        Trouble::Far { limb, anchor, metres } => say(1, limb, anchor, metres),
        Trouble::Turned { limb, sole, degrees } => say(2, limb, usize::from(sole), degrees),
        Trouble::Unheld => 3,
        Trouble::NoTurnFree => 4,
        Trouble::MoreThanOneTurnFree => 5,
        Trouble::AboutAnUprightAxis => 6,
        Trouble::FreeToSlide => 7,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn clip(
    figure: &Figure,
    masses: &Masses,
    skin: &Skin,
    regions: &Regions,
    anchors: &Anchors,
    reaching: &Reaching,
    limbs: &Limbs,
    targets: &Targets,
    times: &Timeline,
    rotations: Given<[f64; 4]>,
    mut out_q: Filled<[f64; 4]>,
    mut out: Filled<[f64; 3]>,
    mut said: Filled<f64>,
) -> usize {
    let stage = Stage { body: Body { figure, masses, skin, anchors, regions }, reaching, limbs, targets, times };
    let mut placed = Placed { q: &mut out_q, root: &mut out };
    stage.clip(&rotations, &mut placed, &mut Scratch::default()).map_or_else(|failure| told(failure, &mut said), |()| 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn pose(
    figure: &Figure,
    masses: &Masses,
    skin: &Skin,
    regions: &Regions,
    anchors: &Anchors,
    reaching: &Reaching,
    limbs: &Limbs,
    targets: &Targets,
    times: &Timeline,
    lift: f64,
    q: Given<[f64; 4]>,
    mut out_q: Filled<[f64; 4]>,
    mut out: Filled<[f64; 3]>,
    mut said: Filled<f64>,
) -> usize {
    let stage = Stage { body: Body { figure, masses, skin, anchors, regions }, reaching, limbs, targets, times };
    match stage.pose(&q, lift, &mut Scratch::default()) {
        Ok((q, root)) => {
            out_q.copy_from_slice(&q);
            out[0] = root;
            0
        }
        Err(trouble) => told((0, trouble), &mut said),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn placements(
    figure: &Figure,
    masses: &Masses,
    skin: &Skin,
    regions: &Regions,
    anchors: &Anchors,
    reaching: &Reaching,
    limbs: &Limbs,
    targets: &Targets,
    times: &Timeline,
    rotations: Given<[f64; 4]>,
    lift: Given<f64>,
    near: Given<[f64; 3]>,
    turns: Given<[f64; 4]>,
    mut out_turns: Filled<[f64; 4]>,
    mut out: Filled<[f64; 3]>,
) {
    let stage = Stage { body: Body { figure, masses, skin, anchors, regions }, reaching, limbs, targets, times };
    let mut scratch = Scratch::default();
    for (k, q) in rotations.chunks_exact(figure.joints()).enumerate() {
        let (held, soft) = (on_targets(&stage.hold(k)), stage.soft(stage.reach(k)));
        (out_turns[k], out[k]) = match held.is_empty() {
            true => (STILL, stage.body.above_the_floor(q, lift[k], &mut scratch)),
            false => stage.body.placement(q, &held, &near[k], turns[k], &soft, &mut scratch),
        };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn floor(
    figure: &Figure,
    skin: &Skin,
    regions: &Regions,
    lift: Given<f64>,
    rotations: Given<[f64; 4]>,
    mut out: Filled<[f64; 3]>,
) {
    let mut scratch = Scratch::default();
    let stands = rotations.chunks_exact(figure.joints()).zip(lift.iter());
    for ((q, lift), out) in stands.zip(out.iter_mut()) {
        *out = holding::above_the_floor(figure, skin, (regions, 0), q, *lift, &mut scratch);
    }
}
