#![allow(dead_code)]

use crate::figure::{Place, Vector, minus, norm, put, span};
use crate::handed::{Given, higher, lower};
use std::array::from_fn;
use std::ops::Range;

pub const TILE: usize = 32;
pub const BLOCK: usize = 512;
const ROUNDED: f64 = 1e-6;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Skin<'a> {
    pub forms: &'a crate::morphs::Forms<'a>,
    pub bounds: Given<'a, [usize; 2]>,
    pub points: Given<'a, [f64; 3]>,
    pub joints: Given<'a, [u16; 4]>,
    pub weights: Given<'a, [f64; 4]>,
    pub lead: Given<'a, usize>,
    pub vertex: Given<'a, usize>,
    pub place: Given<'a, usize>,
    pub first_point: Given<'a, usize>,
    pub first_tile: Given<'a, usize>,
    pub middle: Given<'a, [f64; 3]>,
    pub radius: Given<'a, f64>,
    pub first_bone: Given<'a, usize>,
    pub bones: Given<'a, usize>,
}

#[derive(Default)]
pub struct Changes {
    points: Vec<Vector>,
    radius: Vec<f64>,
}

impl Skin<'_> {
    pub fn shape(&self, bones: &[Place<3>], changes: &mut Changes) {
        if self.forms.spans.is_empty() {
            return;
        }
        let shares = self.forms.shares(bones);
        let Changes { points, radius } = changes;
        points.clear();
        points.extend_from_slice(&self.points);
        radius.clear();
        radius.extend_from_slice(&self.radius);
        for ((vertex, delta), bounds) in self.forms.shifts(&shares).zip(self.bounds.iter()) {
            if delta == [0.0; 3] {
                continue;
            }
            let point = self.place[vertex];
            let at = from_fn(|k| self.points[point][k] + delta[k]);
            points[point] = at;
            for &tile in bounds {
                let v = minus(&at, &self.middle[tile]);
                let d = crate::figure::dot(&v, &v);
                if d > radius[tile] * radius[tile] {
                    radius[tile] = d.sqrt();
                }
            }
        }
    }

    pub fn changed<'a>(&'a self, changes: &'a Changes) -> Skin<'a> {
        if self.forms.spans.is_empty() {
            return *self;
        }
        Skin { points: changes.points.as_slice().into(), radius: changes.radius.as_slice().into(), ..*self }
    }

    pub fn tiles(&self) -> usize {
        self.first_point.len() - 1
    }

    pub fn held(&self, point: usize) -> impl Iterator<Item = (usize, f64)> {
        let held = self.joints[point].iter().zip(&self.weights[point]);
        held.filter(|(_, weight)| **weight != 0.0).map(|(joint, weight)| (usize::from(*joint), *weight))
    }

    pub fn posed(&self, point: usize, bones: &[Place<3>]) -> Vector {
        let at = &self.points[point];
        self.held(point).fold([0.0; 3], |sum, (joint, weight)| {
            let moved = put(&bones[joint], at);
            from_fn(|k| weight.mul_add(moved[k], sum[k]))
        })
    }

    pub fn high(&self, point: usize, ways: &[[f64; 4]]) -> f64 {
        let at = &self.points[point];
        self.held(point).fold(0.0, |sum, (joint, weight)| weight.mul_add(reached(&ways[joint], at), sum))
    }

    pub fn lowest_of(&self, tile: usize, ways: &[[f64; 4]]) -> f64 {
        let (middle, bones) = (&self.middle[tile], &self.bones[span(&self.first_bone, tile)]);
        let lowest = bones.iter().fold(f64::INFINITY, |least, bone| lower(least, reached(&ways[*bone], middle)));
        lowest - self.radius[tile] - ROUNDED
    }

    pub fn ball_of(&self, tile: usize, bones: &[Place<3>]) -> (Vector, f64) {
        let (middle, own) = (&self.middle[tile], &self.bones[span(&self.first_bone, tile)]);
        let at = put(&bones[own[0]], middle);
        let apart = |bone: &usize| norm(&minus(&put(&bones[*bone], middle), &at));
        let wide = own[1..].iter().fold(0.0, |most, bone| higher(most, apart(bone)));
        (at, self.radius[tile] + wide + ROUNDED)
    }

    pub fn tiles_that(&self, may: impl Fn(usize) -> bool, mut each: impl FnMut(Range<usize>)) {
        for block in 0..self.first_tile.len() - 1 {
            if may(self.tiles() + block) {
                for tile in span(&self.first_tile, block).filter(|tile| may(*tile)) {
                    each(span(&self.first_point, tile));
                }
            }
        }
    }
}

fn reached(way: &[f64; 4], at: &Vector) -> f64 {
    way[2].mul_add(at[2], way[1].mul_add(at[1], way[0].mul_add(at[0], way[3])))
}

pub fn ways_along(normal: &Vector, bones: &[Place<3>], out: &mut Vec<[f64; 4]>) {
    out.clear();
    out.extend(
        bones.iter().map(|bone| {
            from_fn(|c| normal[2].mul_add(bone[2][c], normal[1].mul_add(bone[1][c], normal[0] * bone[0][c])))
        }),
    );
}

fn parted(points: &[Vector], own: &mut [usize], most: usize, ends: &mut Vec<usize>, begun: usize) {
    if own.len() <= most {
        own.sort_unstable();
        return ends.push(begun + own.len());
    }
    let side = |k: usize, one: fn(f64, f64) -> f64| own.iter().map(|n| points[*n][k]).reduce(one).unwrap();
    let wide: Vector = from_fn(|k| side(k, higher) - side(k, lower));
    let axis = (0..3).fold(0, |widest, k| if wide[k] > wide[widest] { k } else { widest });
    let half = own.len().div_ceil(most) / 2 * most;
    own.select_nth_unstable_by(half, |a, b| points[*a][axis].total_cmp(&points[*b][axis]).then(a.cmp(b)));
    let (one, other) = own.split_at_mut(half);
    parted(points, one, most, ends, begun);
    parted(points, other, most, ends, begun + half);
}

pub struct Laid {
    pub order: Vec<usize>,
    pub first_point: Vec<usize>,
    pub first_tile: Vec<usize>,
}

pub fn laid(points: &[Vector], lead: &[usize]) -> Laid {
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by_key(|n| lead[*n]);
    let (mut first_point, mut first_tile, mut begun) = (vec![0], vec![0], 0);
    for own in order.chunk_by_mut(|a, b| lead[*a] == lead[*b]) {
        let mut blocks = Vec::new();
        parted(points, own, BLOCK, &mut blocks, 0);
        let mut from = 0;
        for to in blocks {
            parted(points, &mut own[from..to], TILE, &mut first_point, begun + from);
            first_tile.push(first_point.len() - 1);
            from = to;
        }
        begun += own.len();
    }
    Laid { order, first_point, first_tile }
}
