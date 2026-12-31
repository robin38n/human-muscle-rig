#![allow(dead_code)]

use crate::figure::{Place, Vector, minus, norm};
use crate::handed::lower;
use crate::shapes::{Shape, Spot, hull, within};
use crate::tiles::{Skin, ways_along};

pub const NEAR: f64 = 0.015;
pub const TOUCH: f64 = 0.01;
const APART: f64 = 0.02;
const WATCHED: usize = 6;
const LOOKED_AT: usize = 400;
pub const SUNK: f64 = 0.0015;
const ALIKE: f64 = 1e-9;

pub struct Close {
    pub off: f64,
    pub vertex: usize,
    pub at: Vector,
}

pub fn close_to(skin: &Skin, bones: &[Place<3>], numbers: &[f64; 30], most: f64, mut each: impl FnMut(usize, Close)) {
    let (shape, floor) = (Shape::of(numbers), numbers[0] == 0.0);
    let mut ways = Vec::new();
    if floor {
        ways_along(&[0.0, 1.0, 0.0], bones, &mut ways);
    }
    let may = |tile: usize| {
        if floor {
            return skin.lowest_of(tile, &ways) <= most;
        }
        let (middle, radius) = skin.ball_of(tile, bones);
        shape.distance(&middle) - radius <= most
    };
    skin.tiles_that(may, |points| {
        for point in points {
            let at = skin.posed(point, bones);
            let off = shape.distance(&at);
            if off <= most {
                each(point, Close { off, vertex: skin.vertex[point], at });
            }
        }
    });
}

fn first_of(close: &[Close], most: usize, looked_at: usize, may: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..close.len()).collect();
    order.sort_unstable_by(|a, b| {
        let (a, b) = (&close[*a], &close[*b]);
        a.off.total_cmp(&b.off).then(a.vertex.cmp(&b.vertex))
    });
    let mut found: Vec<usize> = Vec::new();
    for k in 0..order.len().min(looked_at) {
        let least = close[order[k]].off;
        let alike = order[k..].iter().take_while(|one| close[**one].off <= least + ALIKE).enumerate();
        let first = alike.min_by_key(|(_, one)| close[**one].vertex).map_or(0, |(n, _)| n);
        order[k..=k + first].rotate_right(1);
        if found.len() == most {
            break;
        }
        let one = &close[order[k]];
        if may(one.vertex) && found.iter().all(|other| norm(&minus(&one.at, &close[*other].at)) > APART) {
            found.push(order[k]);
        }
    }
    found
}

pub fn few(skin: &Skin, close: &mut [Close], mut each: impl FnMut(&Close)) {
    let lead = |one: &Close| skin.lead[skin.place[one.vertex]];
    close.sort_by_key(|one| lead(one));
    for own in close.chunk_by(|a, b| lead(a) == lead(b)) {
        first_of(own, WATCHED, own.len(), |_| true).iter().for_each(|k| each(&own[*k]));
    }
}

pub fn sunk(
    skin: &Skin,
    bones: &[Place<3>],
    numbers: &[f64; 30],
    round_it: &[bool],
    allowed: impl Fn(usize) -> f64,
    known: impl Fn(usize) -> bool,
) -> Vec<Close> {
    let mut deep = Vec::new();
    close_to(skin, bones, numbers, -SUNK, |point, one| {
        let below = one.off - lower(0.0, allowed(one.vertex));
        if below <= -SUNK && !round_it[skin.lead[point]] {
            deep.push(Close { off: below, ..one });
        }
    });
    let found = first_of(&deep, 2 * WATCHED, LOOKED_AT, |vertex| !known(vertex));
    let mut deep: Vec<Option<Close>> = deep.into_iter().map(Some).collect();
    found.into_iter().filter_map(|k| deep[k].take()).collect()
}

pub fn standing<'a>(
    light: &Skin,
    bones: &[Place<3>],
    shapes: impl Iterator<Item = &'a [f64; 30]>,
    centre: &Vector,
) -> Option<(f64, Option<Spot>)> {
    let flat = shapes.filter(|numbers| numbers[0] < 2.0);
    let bearing: Vec<(Shape, f64)> = flat.map(|numbers| (Shape::of(numbers), numbers[2] + numbers[5])).collect();
    let mut under: Vec<Spot> = Vec::new();
    let may = |tile: usize| {
        let (middle, radius) = light.ball_of(tile, bones);
        let bears = |(shape, top): &(Shape, f64)| {
            middle[1] + radius > top - TOUCH && shape.distance(&middle).abs() < radius + TOUCH
        };
        bearing.iter().any(bears)
    };
    light.tiles_that(may, |points| {
        for p in points.map(|point| light.posed(point, bones)) {
            if bearing.iter().any(|(shape, top)| p[1] > top - TOUCH && shape.distance(&p).abs() < TOUCH) {
                under.push([p[0], p[2]]);
            }
        }
    });
    let mut corners = Vec::new();
    hull(&mut under, &mut corners);
    (!corners.is_empty()).then(|| within(&corners, &[centre[0], centre[2]]))
}
