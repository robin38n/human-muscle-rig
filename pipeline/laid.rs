mod handed;
mod lying;
mod simplex;

use handed::{Filled, Given};
use lying::{Field, POSES, Row, Spot, Touches, Way};
use simplex::{FEW, Shares};
use std::array::from_fn;
use std::ops::Range;

const NEAR: f64 = 0.001;
const STEEPEST: f64 = 1.732_050_8;
const SHORTER: f64 = 0.98;
const NEARLY: f64 = 0.9;
const THICKER: f64 = 0.05;
const TIE: f64 = 1e-10;
const RUNAWAY: f64 = 1.5;
const THOSE_IT_HAS: usize = usize::MAX;

type Stiff = [Row; 6];

const SQUARE: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
const EVERY_WAY: [usize; 3] = [0, 3, 5];
const STILL: Way = [[0.0; POSES]; 3];
const SOFT: Stiff = [[0.0; POSES]; 6];

#[repr(C)]
pub struct Sheet<'a> {
    points: usize,
    joints: usize,
    poses: usize,
    blocks: usize,
    stays: bool,
    moves: Given<'a, usize>,
    places: Given<'a, Posed>,
    springs: Given<'a, Spring>,
    cross: Given<'a, [usize; 3]>,
    walls: Given<'a, Wall>,
    fan: Given<'a, Part>,
    presses: Given<'a, Press<'a>>,
    ties: Given<'a, Tie>,
    theirs: Given<'a, Way>,
    beside_first: Given<'a, usize>,
    beside: Given<'a, Part>,
    back_first: Given<'a, usize>,
    back: Given<'a, Part>,
    alike: Given<'a, f64>,
    given: Given<'a, f64>,
    fair: Given<'a, f64>,
    stay: Given<'a, f64>,
    rest: f64,
    bulk: f64,
}

#[repr(C)]
pub struct Pulls<'a> {
    pub tied: Given<'a, usize>,
    pub theirs: Given<'a, [f64; 3]>,
    pub away: Given<'a, f64>,
    pub tie: Given<'a, f64>,
    pub rising: Given<'a, usize>,
    pub axis: Given<'a, usize>,
    pub least: Given<'a, f64>,
    pub rise: Given<'a, f64>,
}

#[repr(C)]
pub struct How<'a> {
    pub phases: Given<'a, [usize; 2]>,
    pub refresh: usize,
    pub most: usize,
    pub momentum: f64,
    pub stride: f64,
    pub ridge: f64,
    pub unlike: f64,
    pub margin: f64,
    pub taut: f64,
    pub tauter: f64,
}

#[inline(always)]
fn row(f: impl Fn(usize) -> f64) -> Row {
    from_fn(f)
}

#[inline(always)]
fn apart(a: &Way, b: &Way) -> Way {
    from_fn(|c| row(|p| a[c][p] - b[c][p]))
}

#[inline(always)]
fn dot(a: &Way, b: &Way) -> Row {
    row(|p| a[0][p].mul_add(b[0][p], a[1][p].mul_add(b[1][p], a[2][p] * b[2][p])))
}

#[inline(always)]
fn cross(a: &Way, b: &Way) -> Way {
    [(1, 2), (2, 0), (0, 1)].map(|(i, j)| row(|p| a[i][p].mul_add(b[j][p], -(a[j][p] * b[i][p]))))
}

#[inline(always)]
fn size(a: &Way) -> Row {
    dot(a, a).map(|square| (square + 1e-12).sqrt())
}

#[inline(always)]
fn sum(a: &Row) -> f64 {
    ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]))
}

#[inline(always)]
fn add(to: &mut Way, way: &Way, much: f64) {
    add_each(to, way, &[much; POSES]);
}

#[inline(always)]
fn add_each(to: &mut Way, way: &Way, much: &Row) {
    for (to, way) in to.iter_mut().zip(way) {
        for p in 0..POSES {
            to[p] = way[p].mul_add(much[p], to[p]);
        }
    }
}

#[inline(always)]
fn stiffen_along(to: &mut Stiff, way: &Way, much: &Row) {
    for (to, (i, j)) in to.iter_mut().zip(SQUARE) {
        for p in 0..POSES {
            to[p] = (way[i][p] * way[j][p]).mul_add(much[p], to[p]);
        }
    }
}

fn gather(moves: &[usize], sum: &[Way], slope: &mut [Way]) {
    for i in moves {
        add(&mut slope[*i], &sum[*i]);
    }
}

fn carried(
    s: &Sheet,
    press: &Press,
    block: usize,
    (cells, until): (&mut [Cell], &mut [f64]),
    (x, gone): (&[Way], &[f64]),
    slope: &mut [Way],
    (sum, settled): (&mut [Way], &mut [Way]),
) {
    let poses = (block * POSES, (s.poses - 1 - block * POSES).min(POSES - 1));
    sum.fill(STILL);
    if press.settled > 0.0 {
        settled.fill(STILL);
    }
    let (of_points, of_faces) = cells.split_at_mut(press.point.len());
    let (until_points, until_faces) = until.split_at_mut(press.point.len());
    let (spot_points, spot_faces) = press.spots.split_at(press.point.len());
    for (((i, spot), cell), until) in press.point.iter().zip(spot_points).zip(of_points).zip(until_points) {
        if gone[*i] > *until {
            *until = gone[*i] + pressed(press, spot, cell, poses, &x[*i], &mut sum[*i], &mut settled[*i]);
        }
    }
    let faces = press.face.iter().zip(press.share.iter());
    for ((((face, much), spot), cell), until) in faces.zip(spot_faces).zip(of_faces).zip(until_faces) {
        let went = much[0] * gone[face[0]] + much[1] * gone[face[1]] + much[2] * gone[face[2]];
        if went <= *until {
            continue;
        }
        let [a, b, c] = face.map(|i| &x[i]);
        let (mut at, mut way, mut more) = (STILL, STILL, STILL);
        for k in 0..3 {
            for p in 0..POSES {
                let two = added_as_scipy_rounds(much[0] * a[k][p], b[k][p], much[1]);
                at[k][p] = added_as_scipy_rounds(two, c[k][p], much[2]);
            }
        }
        *until = went + pressed(press, spot, cell, poses, &at, &mut way, &mut more);
        if *until > f64::NEG_INFINITY {
            continue;
        }
        spread(*face, much, &way, sum);
        if press.settled > 0.0 {
            spread(*face, much, &more, settled);
        }
    }
    gather(&s.moves, sum, slope);
    if press.settled > 0.0 {
        gather(&s.moves, settled, slope);
    }
}

fn enclosed(s: &Sheet, x: &[Way], crossing: &[Way], sum: &mut [Way], slope: &mut [Way]) {
    sum.fill(STILL);
    for (corners, normal) in s.cross.iter().zip(crossing) {
        for &v in corners {
            add(&mut sum[v], normal);
        }
    }
    let mut size = [0.0; POSES];
    for (point, gradient) in x.iter().zip(sum.iter_mut()) {
        for axis in gradient.iter_mut() {
            for value in axis {
                *value /= 6.0;
            }
        }
        let [a, b, c] = apart(point, &x[0]);
        for p in 0..POSES {
            size[p] += (a[p] * gradient[0][p] + c[p] * gradient[2][p]) + b[p] * gradient[1][p];
        }
    }
    let pressure = size.map(|v| s.bulk * (v / 3.0 / s.rest - 1.0));
    for (out, gradient) in slope.iter_mut().zip(sum) {
        for k in 0..3 {
            for p in 0..POSES {
                out[k][p] += pressure[p] * gradient[k][p];
            }
        }
    }
}

fn thickened(s: &Sheet, x: &[Way], crossing: &mut [Way], sum: &mut [Way]) {
    for (corners, out) in s.cross.iter().zip(crossing.iter_mut()) {
        let [a, b, c] = corners.map(|i| &x[i]);
        let (u, v) = (apart(b, a), apart(c, a));
        *out = [(1, 2), (2, 0), (0, 1)].map(|(i, j)| from_fn(|p| u[i][p] * v[j][p] - u[j][p] * v[i][p]));
    }
    sum.fill(STILL);
    for wall in s.walls.iter() {
        let (a, b, Wall { thick, thinner, thicker, .. }) = (&x[wall.a], &x[wall.b], *wall);
        let mut out = STILL;
        for part in &s.fan[wall.first..wall.last] {
            let way = &crossing[part.of];
            out = from_fn(|c| from_fn(|p| added_as_scipy_rounds(out[c][p], way[c][p], part.much)));
        }
        let [u, v, w] = apart(a, b);
        let much: Beam = from_fn(|p| {
            let change = added_as_scipy_rounds(u[p] * out[0][p], w[p], out[2][p]) + v[p] * out[1][p] - thick;
            (if change < 0.0 { thinner } else { thicker }) * change
        });
        out = out.map(|out| from_fn(|p| out[p] * much[p]));
        add(&mut sum[wall.a], &out);
        take(&mut sum[wall.b], &out);
    }
}

fn tied(ties: &[Tie], theirs: &[Way], x: &[Way], slope: &mut [Way]) {
    for (tie, to) in ties.iter().zip(theirs) {
        let (a, out) = (&x[tie.own], &mut slope[tie.own]);
        for p in 0..POSES {
            to[k][p] += much[p];
        }
    }
}

struct Back {
    first: Vec<usize>,
    of: Vec<usize>,
    share: Vec<f64>,
}

impl Back {
    fn of(from: &[usize], to: &[usize], shares: &[f64]) -> Self {
        let n = from.len() - 1;
        let mut first = vec![0; n + 1];
        to.iter().for_each(|to| first[to + 1] += 1);
        (0..n).for_each(|i| first[i + 1] += first[i]);
        let (mut next, mut of, mut share) = (first.clone(), vec![0; to.len()], vec![0.0; to.len()]);
        for i in 0..n {
            for k in from[i]..from[i + 1] {
                let at = next[to[k]];
                (of[at], share[at]) = (i, shares[k]);
                next[to[k]] += 1;
            }
        }
        Self { first, of, share }
    }

    fn spread(&self, rate: &[f64], moves: &[bool], first: &[usize], to: &[usize], share: &[f64]) -> Vec<f64> {
        let moves = |i: usize| if moves[i] { 1.0 } else { 0.0 };
        let around = |i: usize| moves(i) + (first[i]..first[i + 1]).map(|k| share[k].abs() * moves(to[k])).sum::<f64>();
        let round: Vec<f64> = (0..rate.len()).map(around).collect();
        let whole = |i: usize| {
            let others: f64 = self.at(i).map(|(k, share)| 2.0 * rate[k] * share.abs() * round[k]).sum();
            2.0 * rate[i] * round[i] + others
        };
        (0..rate.len()).map(whole).collect()
    }

    fn at(&self, i: usize) -> impl Iterator<Item = (usize, f64)> {
        let span = self.first[i]..self.first[i + 1];
        self.of[span.clone()].iter().copied().zip(self.share[span].iter().copied())
    }
}

struct Wall {
    a: usize,
    b: usize,
    fan: Range<usize>,
    of: usize,
}

#[derive(Clone, Copy)]
struct Face {
    out: Way,
    pull: Way,
    round: Row,
    press: Row,
    bend: Row,
}

const FLAT: Face = Face { out: STILL, pull: STILL, round: STILL[0], press: STILL[0], bend: STILL[0] };

struct Search<'a> {
    s: &'a Sheet<'a>,
    pulls: &'a Pulls<'a>,
    fields: [&'a Field<'a>; 2],
    how: &'a How<'a>,
    blocks: usize,
    moving: Vec<usize>,
    uneven: Vec<usize>,
    bends: Vec<usize>,
    pairs: Vec<usize>,
    walls: Vec<Wall>,
    back: Back,
    middle: Vec<Way>,
    places: Vec<Way>,
    alike: Vec<f64>,
    evenly: Vec<f64>,
    flatly: Vec<f64>,
    x: Vec<Way>,
    slope: Vec<Way>,
    stiff: Vec<Stiff>,
    faces: Vec<Face>,
    spots: Vec<Spot>,
    until: Vec<f64>,
    close: Vec<[u32; 2]>,
    gone: Vec<f64>,
    before: Vec<Way>,
    w: Vec<f64>,
    y: Vec<f64>,
    pulled: Vec<f64>,
    own: Vec<Shares>,
    stride: f64,
    load: f64,
}

impl<'a> Search<'a> {
    fn new(
        s: &'a Sheet<'a>,
        pulls: &'a Pulls<'a>,
        touches: &Touches,
        fields: [&'a Field<'a>; 2],
        how: &'a How<'a>,
        w: &[f64],
    ) -> Self {
        let (n, joints, blocks) = (s.moves.len(), s.joints, s.poses.div_ceil(POSES));
        let (mut places, mut middle) = (vec![STILL; n * joints * blocks], vec![STILL; blocks * n]);
        for i in 0..n {
            for b in 0..blocks {
                let given = |j: usize| -> Way {
                    from_fn(|c| row(|p| s.places[(i * joints + j) * s.poses + (b * POSES + p).min(s.poses - 1)][c]))
                };
                let (rows, middle) = ((0..joints).map(given).collect::<Vec<_>>(), &mut middle[b * n + i]);
                rows.iter().zip(&w[i * joints..]).for_each(|(row, w)| add(middle, row, *w));
                rows.iter().enumerate().for_each(|(j, row)| places[(i * joints + j) * blocks + b] = apart(row, middle));
            }
        }
        let back = Back::of(&s.like_first, &s.like, &s.like_share);
        let evenly = back.spread(&s.fair, &s.moves, &s.like_first, &s.like, &s.like_share);
        let evenly = evenly.iter().zip(s.stay.iter()).map(|(even, stay)| even + 2.0 * stay).collect();
        let flats = Back::of(&s.flat_first, &s.flat_to, &s.flat_share);
        let flatly = flats.spread(&s.flat, &s.moves, &s.flat_first, &s.flat_to, &s.flat_share);
        let mut bends = s.moves.to_vec();
        (0..n).filter(|i| s.moves[*i]).for_each(|i| flats.at(i).for_each(|(k, _)| bends[k] = true));
        let moving: Vec<usize> = (0..n).filter(|i| s.moves[*i]).collect();
        let mut uneven = s.moves.to_vec();
        moving.iter().for_each(|i| back.at(*i).for_each(|(k, _)| uneven[k] = true));
        let any = |some: &[usize]| some.iter().any(|i| s.moves[*i]);
        let walls = (0..s.through.len())
            .map(|of| Wall { a: s.through[of][0], b: s.through[of][1], fan: s.fan_first[of]..s.fan_first[of + 1], of })
            .filter(|wall| any(&s.through[wall.of]) || s.fan[wall.fan.clone()].iter().any(|f| any(&s.faces[*f])))
            .collect();
        let spots = touches.spots();
        let mut search = Self {
            alike: vec![0.0; n * joints * joints],
            uneven: (0..n).filter(|i| uneven[*i]).collect(),
            bends: (0..n).filter(|i| bends[*i] && s.flat[*i] > 0.0).collect(),
            pairs: (0..s.pairs.len()).filter(|k| any(&s.pairs[*k])).collect(),
            x: middle.clone(),
            before: middle.clone(),
            slope: vec![STILL; blocks * n],
            stiff: vec![SOFT; blocks * n],
            faces: vec![FLAT; s.faces.len()],
            until: vec![f64::NEG_INFINITY; spots.len() * s.poses],
            close: vec![],
            gone: vec![0.0; n * s.poses],
            w: w.to_vec(),
            y: w.to_vec(),
            pulled: vec![0.0; n * joints],
            own: moving.iter().map(|_| Shares::default()).collect(),
            stride: how.stride,
            load: 0.0,
            s,
            pulls,
            fields,
            how,
            blocks,
            moving,
            walls,
            back,
            middle,
            places,
            evenly,
            flatly,
            spots,
        };
        (0..search.uneven.len()).for_each(|k| search.likened(search.uneven[k]));
        search
    }
    if !s.ties.is_empty() {
        tied(&s.ties, &s.theirs[b * s.ties.len()..], x, slope);
    }
    thickened(s, x, &mut room.crossing, &mut room.sum);
    if s.bulk != 0.0 {
        enclosed(s, x, &room.crossing, &mut room.settled, slope);
    }
    gather(&s.moves, &room.sum, slope);
}

    fn likened(&mut self, i: usize) {
        let (joints, blocks, poses) = (self.s.joints, self.blocks, self.s.poses);
        let rows = &self.places[i * joints * blocks..][..joints * blocks];
        let alike = &mut self.alike[i * joints * joints..][..joints * joints];
        for j in 0..joints {
            for l in 0..=j {
                let mut same = [0.0; POSES];
                for b in 0..blocks {
                    let more = dot(&rows[j * blocks + b], &rows[l * blocks + b]);
                    (0..(poses - b * POSES).min(POSES)).for_each(|p| same[p] += more[p]);
                }
                let same = sum(&same) / poses as f64;
                (alike[j * joints + l], alike[l * joints + j]) = (same, same);
            }
        }
    }

    fn placed(&mut self) {
        let (n, joints, blocks) = (self.s.moves.len(), self.s.joints, self.blocks);
        for i in &self.moving {
            let (places, y) = (&self.places[i * joints * blocks..][..joints * blocks], &self.y[i * joints..][..joints]);
            for b in 0..blocks {
                let at = &mut self.x[b * n + i];
                *at = self.middle[b * n + i];
                for (j, y) in y.iter().enumerate().filter(|(_, y)| **y != 0.0) {
                    add(at, &places[j * blocks + b], *y);
                }
            }
        }
    }

    fn sprung(&mut self, b: usize, stiffly: bool) {
        let (s, n) = (self.s, self.s.moves.len());
        let (x, slope, stiff) = (&self.x[b * n..][..n], &mut self.slope[b * n..][..n], &mut self.stiff[b * n..][..n]);
        for k in &self.pairs {
            let ([i, j], length, longer, shorter) = (s.pairs[*k], s.length[*k], s.longer[*k], s.shorter[*k]);
            let (taut, tauter) = (self.how.taut * length, self.how.tauter);
            let off = apart(&x[i], &x[j]);
            let now = size(&off);
            let much = row(|p| {
                let (change, over) = (now[p] - length, (now[p] - taut).max(0.0));
                (if change > 0.0 { longer * tauter.mul_add(over, change) } else { shorter * change }) / now[p]
            });
            add_each(&mut slope[i], &off, &much);
            add_each(&mut slope[j], &off, &much.map(|much| -much));
            if stiffly {
                let over = row(|p| tauter * (now[p] - taut).max(0.0).powi(2));
                let least = |change: f64| if change > 0.0 { longer } else { shorter };
                self.load += sum(&row(|p| 0.5 * least(now[p] - length) * ((now[p] - length).powi(2) + over[p])));
                let ends = if s.moves[i] && s.moves[j] { 2.0 } else { 1.0 };
                let rate = row(|p| {
                    let more = if now[p] + NEAR > NEARLY * taut { tauter } else { 0.0 };
                    ends * if now[p] > SHORTER * length { longer * (1.0 + more) } else { shorter }
                });
                let aside = row(|p| ends * much[p].max(0.0));
                let straight = row(|p| (rate[p] - aside[p]) / (now[p] * now[p]));
                for end in [i, j] {
                    stiffen_along(&mut stiff[end], &off, &straight);
                    stiffen(&mut stiff[end], &aside);
                }
            }
        }
    }

    fn thickened(&mut self, b: usize, stiffly: bool) {
        let (s, n) = (self.s, self.s.moves.len());
        let (x, slope, stiff) = (&self.x[b * n..][..n], &mut self.slope[b * n..][..n], &mut self.stiff[b * n..][..n]);
        for (corners, face) in s.faces.iter().zip(&mut self.faces) {
            let [i, j, k] = corners.map(|i| &x[i]);
            let (u, v) = (apart(j, i), apart(k, i));
            (face.out, face.pull) = (cross(&u, &v), STILL);
            if stiffly {
                let sides = [size(&u), size(&apart(k, j)), size(&v)];
                face.round = row(|p| sides[0][p] + sides[1][p] + sides[2][p]);
                (face.press, face.bend) = ([0.0; POSES], [0.0; POSES]);
            }
        }
        for wall in &self.walls {
            let (fan, shares) = (&s.fan[wall.fan.clone()], &s.fan_share[wall.fan.clone()]);
            let (thinner, thicker, thick) = (s.thinner[wall.of], s.thicker[wall.of], s.thick[wall.of]);
            let (mut out, way) = (STILL, apart(&x[wall.a], &x[wall.b]));
            fan.iter().zip(shares).for_each(|(f, share)| add(&mut out, &self.faces[*f].out, *share));
            let change = dot(&way, &out).map(|now| now - thick);
            let much = row(|p| if change[p] < 0.0 { thinner * change[p] } else { thicker * change[p] });
            add_each(&mut slope[wall.a], &out, &much);
            add_each(&mut slope[wall.b], &out, &much.map(|much| -much));
            let pull: Way = from_fn(|c| row(|p| way[c][p] * much[p]));
            fan.iter().zip(shares).for_each(|(f, share)| add(&mut self.faces[*f].pull, &pull, *share));
            if stiffly {
                self.load += sum(&row(|p| 0.5 * much[p] * change[p]));
                let (long, wide, mut round) = (size(&way), size(&out), [0.0; POSES]);
                for (f, share) in fan.iter().zip(shares) {
                    (0..POSES).for_each(|p| round[p] += share * self.faces[*f].round[p]);
                }
                let rate = row(|p| if change[p] < THICKER * thick { thinner.max(thicker) } else { thicker });
                let whole = row(|p| rate[p] * (2.0 * wide[p] + long[p] * round[p]));
                for end in [wall.a, wall.b] {
                    stiffen_along(&mut stiff[end], &out, &row(|p| whole[p] / wide[p]));
                    stiffen(&mut stiff[end], &row(|p| much[p].abs() * round[p]));
                }
                for (f, share) in fan.iter().zip(shares) {
                    let face = &mut self.faces[*f];
                    for p in 0..POSES {
                        face.press[p] += whole[p] * long[p] * share;
                        face.bend[p] += much[p].abs() * share;
                    }
                }
            }
        }
        for (corners, face) in s.faces.iter().zip(&self.faces) {
            let [i, j, k] = *corners;
            let (u, v) = (apart(&x[j], &x[i]), apart(&x[k], &x[i]));
            let (by_u, by_v) = (cross(&v, &face.pull), cross(&face.pull, &u));
            add(&mut slope[j], &by_u, 1.0);
            add(&mut slope[k], &by_v, 1.0);
            add(&mut slope[i], &from_fn(|c| row(|p| by_u[c][p] + by_v[c][p])), -1.0);
            if stiffly {
                let wide = dot(&face.out, &face.out).map(|square| square + 1e-20);
                let round = row(|p| face.bend[p] * (face.round[p] + 0.01));
                for (end, side) in [(j, &v), (k, &u), (i, &apart(&v, &u))] {
                    let long = size(side);
                    let press = row(|p| face.press[p] / (long[p] * wide[p]));
                    stiffen_along(&mut stiff[end], &cross(&face.out, side), &press);
                    stiffen(&mut stiff[end], &round);
                }
            }
        }
    }

    fn flattened(&mut self, b: usize, stiffly: bool) {
        let (s, n) = (self.s, self.s.moves.len());
        let (x, slope, stiff) = (&self.x[b * n..][..n], &mut self.slope[b * n..][..n], &mut self.stiff[b * n..][..n]);
        for i in &self.bends {
            let around = s.flat_first[*i]..s.flat_first[i + 1];
            let mut off = x[*i];
            around.clone().for_each(|k| add(&mut off, &x[s.flat_to[k]], -s.flat_share[k]));
            let (now, rate) = (size(&off), 2.0 * s.flat[*i]);
            let over = row(|p| (now[p] - s.bent[*i]).max(0.0));
            if over.iter().all(|over| *over == 0.0) {
                continue;
            }
            let pull: Way = from_fn(|c| row(|p| off[c][p] * rate * over[p] / now[p]));
            add(&mut slope[*i], &pull, 1.0);
            around.for_each(|k| add(&mut slope[s.flat_to[k]], &pull, -s.flat_share[k]));
            if stiffly {
                self.load += sum(&row(|p| 0.5 * rate * over[p] * over[p]));
            }
        }
        if stiffly {
            self.moving.iter().for_each(|i| stiffen(&mut stiff[*i], &[self.flatly[*i]; POSES]));
        }
    }

    fn held(&mut self, b: usize, stiffly: bool) {
        let (pulls, poses) = (self.pulls, self.s.poses);
        let from = b * self.s.moves.len();
        let (x, slope, stiff) = (&self.x[from..], &mut self.slope[from..], &mut self.stiff[from..]);
        for (k, i) in pulls.tied.iter().enumerate() {
            let (length, rate, theirs) = (pulls.away[k], pulls.tie[k], &pulls.theirs[k * poses..][..poses]);
            let off: Way = from_fn(|c| row(|p| x[*i][c][p] - theirs[(b * POSES + p).min(poses - 1)][c]));
            let now = size(&off);
            add_each(&mut slope[*i], &off, &row(|p| rate * (now[p] - length) / now[p]));
            if stiffly {
                self.load += sum(&row(|p| 0.5 * rate * (now[p] - length).powi(2)));
                let aside = row(|p| rate * (1.0 - length / now[p]).max(0.0));
                stiffen_along(&mut stiff[*i], &off, &row(|p| (rate - aside[p]) / (now[p] * now[p])));
                stiffen(&mut stiff[*i], &aside);
            }
        }
        for (k, i) in pulls.rising.iter().enumerate() {
            let (c, rate) = (pulls.axis[k], pulls.rise[k]);
            for (p, least) in pulls.least[k * poses..][..poses].iter().skip(b * POSES).take(POSES).enumerate() {
                let under = least - x[*i][c][p];
                if under > 0.0 {
                    slope[*i][c][p] -= rate * under;
                    self.load += 0.5 * rate * under * under;
                }
                if stiffly && under > -NEAR {
                    stiff[*i][EVERY_WAY[c]][p] += rate;
                }
            }
        }
    }

    fn looked_round(&mut self) {
        let (n, poses) = (self.s.moves.len(), self.s.poses);
        for i in &self.moving {
            for b in 0..self.blocks {
                let (now, before) = (&self.x[b * n + i], &mut self.before[b * n + i]);
                let by = size(&apart(now, before));
                for p in 0..POSES.min(poses - b * POSES) {
                    self.gone[(b * POSES + p) * n + i] += by[p] + 1e-9;
                }
                *before = *now;
            }
        }
        self.close.clear();
        let many = self.spots.len();
        for pose in 0..poses {
            let (b, p) = (pose / POSES, pose % POSES);
            let (x, gone) = (&self.x[b * n..][..n], &self.gone[pose * n..][..n]);
            let until = &mut self.until[pose * many..][..many];
            for (at, (spot, until)) in self.spots.iter().zip(until).enumerate() {
                let went = spot.between(|i| gone[i]);
                if went < *until {
                    continue;
                }
                let felt = self.fields[usize::from(spot.above)].at(pose, spot.place(x, p));
                let room = spot.room(felt.off(), NEAR);
                if room > 0.0 {
                    *until = went + room / STEEPEST;
                    continue;
                }
                *until = f64::NEG_INFINITY;
                self.close.push([at as u32, pose as u32]);
                let (rate, way) = (spot.rate(felt.off(), NEAR), felt.way());
                for (i, share) in spot.corners.iter().zip(spot.shares).filter(|(_, share)| *share > 0.0) {
                    let stiff = &mut self.stiff[b * n + *i as usize];
                    for (to, (r, c)) in stiff.iter_mut().zip(SQUARE) {
                        to[p] += share * rate * way[r] * way[c];
                    }
                }
            }
        }
    }

    fn pressed(&mut self) {
        let n = self.s.moves.len();
        for [spot, pose] in &self.close {
            let (spot, pose) = (&self.spots[*spot as usize], *pose as usize);
            let (b, p) = (pose / POSES, pose % POSES);
            let felt = self.fields[usize::from(spot.above)].at(pose, spot.place(&self.x[b * n..][..n], p));
            let much = spot.pushed(felt.off());
            if much == 0.0 {
                continue;
            }
            self.load += spot.price(felt.off());
            let (way, slope) = (felt.way(), &mut self.slope[b * n..][..n]);
            for (i, share) in spot.corners.iter().zip(spot.shares) {
                let (slope, much) = (&mut slope[*i as usize], share * much);
                slope.iter_mut().zip(way).for_each(|(slope, way)| slope[p] = way.mul_add(much, slope[p]));
                if spot.shares[0] == 1.0 {
                    break;
                }
            }
        }
    }

    fn evened(&mut self) {
        let (s, joints) = (self.s, self.s.joints);
        let mut way = vec![0.0; joints];
        for i in &self.uneven {
            let own = i * joints;
            way.copy_from_slice(&self.y[own..][..joints]);
            for k in s.like_first[*i]..s.like_first[i + 1] {
                let (share, other) = (s.like_share[k], &self.y[s.like[k] * joints..][..joints]);
                way.iter_mut().zip(other).for_each(|(way, y)| *way = (-share).mul_add(*y, *way));
            }
            let out = &mut self.pulled[own..][..joints];
            out.fill(0.0);
            for (alike, way) in self.alike[own * joints..][..joints * joints].chunks_exact(joints).zip(&way) {
                out.iter_mut().zip(alike).for_each(|(out, alike)| *out = alike.mul_add(*way, *out));
            }
            let unlike = self.how.unlike * self.how.unlike;
            out.iter_mut().zip(&way).for_each(|(out, way)| *out = 2.0 * s.fair[*i] * way.mul_add(unlike, *out));
            self.load +=
                0.5 * s.poses as f64 * out.iter().zip(&way).fold(0.0, |sum, (out, way)| out.mul_add(*way, sum));
        }
    }

    fn feel(&mut self, stiffly: bool) {
        self.load = 0.0;
        self.slope.fill(STILL);
        if stiffly {
            self.stiff.fill(SOFT);
            self.looked_round();
        }
        for b in 0..self.blocks {
            self.sprung(b, stiffly);
            self.thickened(b, stiffly);
            self.held(b, stiffly);
            self.flattened(b, stiffly);
        }
        let (last, real) = ((self.blocks - 1) * self.s.moves.len(), self.s.poses - (self.blocks - 1) * POSES);
        self.slope[last..].iter_mut().flatten().for_each(|row| row[real..].fill(0.0));
        self.stiff[last..].iter_mut().flatten().for_each(|row| row[real..].fill(0.0));
        self.pressed();
        self.evened();
    }

    fn slope_of(&self, i: usize, may: &[usize], out: &mut Vec<f64>) {
        let (s, n, joints, blocks) = (self.s, self.s.moves.len(), self.s.joints, self.blocks);
        let own = i * joints;
        out.clear();
        for j in may {
            let mut all = [0.0; POSES];
            for (b, place) in self.places[(own + j) * blocks..][..blocks].iter().enumerate() {
                for (place, slope) in place.iter().zip(&self.slope[b * n + i]) {
                    for p in 0..POSES {
                        all[p] = place[p].mul_add(slope[p], all[p]);
                    }
                }
            }
            out.push(sum(&all) / s.poses as f64 + self.pulled[own + j]);
        }
        for (k, share) in self.back.at(i) {
            let pulled = &self.pulled[k * joints..][..joints];
            out.iter_mut().zip(may).for_each(|(out, j)| *out = (-share).mul_add(pulled[*j], *out));
        }
        if s.stay[i] > 0.0 {
            let (unlike, away) = (self.how.unlike * self.how.unlike, |j: usize| self.y[own + j] - s.given[own + j]);
            for (out, j) in out.iter_mut().zip(may) {
                let alike = &self.alike[(own + j) * joints..][..joints];
                let back = alike.iter().enumerate().fold(0.0, |sum, (l, alike)| alike.mul_add(away(l), sum));
                *out += 2.0 * s.stay[i] * (back + unlike * away(*j));
            }
        }
    }

    fn round(&self, i: usize) -> f64 {
        let n = self.s.moves.len();
        let each = (0..self.blocks).map(|b| &self.stiff[b * n + i]).map(|k| sum(&k[0]) + sum(&k[3]) + sum(&k[5]));
        each.sum::<f64>() / self.s.poses as f64
    }

    fn stiffness(&self, i: usize, own: &mut Shares) {
        let (n, joints, blocks) = (self.s.moves.len(), self.s.joints, self.blocks);
        let (m, per) = (own.may.len(), 1.0 / self.s.poses as f64);
        own.stiff.resize(m * m, 0.0);
        let mut pulls = vec![STILL; blocks];
        for (r, j) in own.may.iter().enumerate() {
            let places = &self.places[(i * joints + j) * blocks..][..blocks];
            for (b, (pull, way)) in pulls.iter_mut().zip(places).enumerate() {
                let [xx, xy, xz, yy, yz, zz] = &self.stiff[b * n + i];
                let by = |a: &Row, b: &Row, c: &Row| {
                    row(|p| a[p].mul_add(way[0][p], b[p].mul_add(way[1][p], c[p] * way[2][p])))
                };
                *pull = [by(xx, xy, xz), by(xy, yy, yz), by(xz, yz, zz)];
            }
            for (q, l) in own.may[..=r].iter().enumerate() {
                let mut all = [0.0; POSES];
                for (pull, other) in pulls.iter().zip(&self.places[(i * joints + l) * blocks..][..blocks]) {
                    for (pull, other) in pull.iter().zip(other) {
                        for p in 0..POSES {
                            all[p] = pull[p].mul_add(other[p], all[p]);
                        }
                    }
                }
                let same = self.alike[(i * joints + j) * joints + l];
                let value = self.stride * (sum(&all) * per + self.evenly[i] * same);
                (own.stiff[r * m + q], own.stiff[q * m + r]) = (value, value);
            }
        }
        let ridge = self.how.ridge * self.how.ridge * (self.round(i) / 3.0 + self.evenly[i]);
        let ridge = ridge + self.stride * self.evenly[i] * self.how.unlike * self.how.unlike;
        (0..m).for_each(|r| own.stiff[r * m + r] += ridge);
    }

    fn used_around(&self, i: usize, j: usize) -> bool {
        let around = &self.s.like[self.s.like_first[i]..self.s.like_first[i + 1]];
        around.iter().chain([&i]).any(|k| self.w[k * self.s.joints + j] > 0.0)
    }

    fn step(&mut self, stiffly: bool, keep: usize, fills: bool) {
        let joints = self.s.joints;
        let mut all = std::mem::take(&mut self.own);
        let (mut pull, mut now) = (vec![], vec![]);
        for (own, i) in all.iter_mut().zip(&self.moving) {
            let from = i * joints;
            let used = own.may.iter().filter(|j| self.w[from + **j] > 0.0).count();
            let room = fills && used < self.how.most;
            if room {
                own.may = (0..joints).filter(|j| self.used_around(*i, *j)).collect();
            }
            let on = if room || keep > 0 { 0.0 } else { self.how.momentum };
            let may = own.may.clone();
            self.slope_of(*i, &may, &mut pull);
            now.clear();
            now.extend(may.iter().map(|j| self.w[from + j]));
            if stiffly {
                self.stiffness(*i, own);
                own.begin(&now);
            }
            for (pull, stiff) in pull.iter_mut().zip(own.stiff.chunks_exact(may.len())) {
                *pull = stiff.iter().zip(&may).fold(-*pull, |sum, (d, j)| d.mul_add(self.y[from + j], sum));
            }
            if keep > 0 {
                own.choose(keep, &pull, TIE * self.round(*i), self.how.margin, &mut now);
            } else {
                own.settle(if room { self.how.most } else { joints }, &pull, &mut now);
            }
            if room {
                own.leave_the_rest();
            }
            for (j, now) in may.iter().zip(&now) {
                let w = &mut self.w[from + j];
                self.y[from + j] = on.mul_add(now - *w, *now);
                *w = *now;
            }
        }
        self.own = all;
        self.placed();
    }

    fn begin(&mut self, from: &[f64]) {
        self.w.copy_from_slice(from);
        self.y.copy_from_slice(from);
        self.placed();
    }

    fn allow(&mut self, those_it_has: bool) {
        let joints = self.s.joints;
        for (own, i) in self.own.iter_mut().zip(&self.moving) {
            own.may = (0..joints).filter(|j| !those_it_has || self.w[i * joints + j] > 0.0).collect();
        }
    }

    fn settle(&mut self, steps: usize, keep: usize) {
        let (mut least, mut safe) = (f64::INFINITY, self.w.clone());
        let only = keep == THOSE_IT_HAS;
        self.allow(only);
        let keep = if only { 0 } else { keep };
        self.begin(&safe);
        for k in 0..=steps {
            let look = k == steps || k % self.how.refresh == 0 || k.is_power_of_two();
            if k == steps {
                self.begin(&self.w.clone());
            }
            self.feel(look);
            if look && !(self.load <= RUNAWAY * least) {
                self.stride *= 2.0;
                self.begin(&safe);
                if only {
                    self.allow(only);
                }
                self.feel(true);
            } else if look && self.load < least {
                least = self.load;
                safe.copy_from_slice(&self.w);
            }
            if k < steps {
                self.step(look, if k == 0 { keep } else { 0 }, only && look);
            }
            if k == 0 && keep > 0 {
                least = f64::INFINITY;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn settled(
    sheet: &Sheet,
    pulls: &Pulls,
    touches: &Touches,
    beneath: &Field,
    above: &Field,
    how: &How,
    mut w: Filled<f64>,
) {
    assert!(how.phases.iter().all(|[_, keep]| *keep <= FEW || *keep == THOSE_IT_HAS));
    let mut search = Search::new(sheet, pulls, touches, [beneath, above], how, &w);
    how.phases.iter().for_each(|[steps, keep]| search.settle(*steps, *keep));
    w.copy_from_slice(&search.w);
}

#[unsafe(no_mangle)]
pub extern "C" fn felt(
    field: &Field,
    pose: usize,
    places: Given<[f64; 3]>,
    mut off: Filled<f64>,
    mut way: Filled<[f64; 3]>,
) {
    for ((place, off), way) in places.iter().zip(off.iter_mut()).zip(way.iter_mut()) {
        let felt = field.at(pose, *place);
        (*off, *way) = (felt.off(), felt.way());
    }
}
