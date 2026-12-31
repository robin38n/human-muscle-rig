#![allow(dead_code)]

use crate::figure::{Figure, Place, Vector, dot, put, span};
use crate::handed::Given;
use std::array::from_fn;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Points<'a> {
    pub forms: &'a crate::morphs::Forms<'a>,
    pub places: Given<'a, [f64; 3]>,
    pub first: Given<'a, usize>,
    pub joints: Given<'a, usize>,
    pub weights: Given<'a, f64>,
}

pub fn unbound<const ROWS: usize>(figure: &Figure, world: &[Place<ROWS>], out: &mut [Place<3>]) {
    for ((world, position), out) in world.iter().zip(figure.positions.iter()).zip(out) {
        *out = from_fn(|k| {
            let [x, y, z, at] = world[k];
            [x, y, z, at - dot(&[x, y, z], position)]
        });
    }
}

impl Points<'_> {
    pub fn shaped<'a>(&'a self, bones: &[Place<3>], points: &'a mut Vec<Vector>) -> Points<'a> {
        if self.forms.spans.is_empty() {
            return *self;
        }
        if points.is_empty() {
            points.extend_from_slice(&self.places);
        }
        let shares = self.forms.shares(bones);
        for (i, delta) in self.forms.shifts(&shares) {
            points[i] = from_fn(|k| self.places[i][k] + delta[k]);
        }
        Points { places: points.as_slice().into(), ..*self }
    }

    pub fn height(&self, n: usize, skin: &[Place<3>]) -> f64 {
        let (own, [x, y, z]) = (span(&self.first, n), self.places[n]);
        self.joints[own.clone()].iter().zip(&self.weights[own]).fold(0.0, |sum, (joint, weight)| {
            let [a, b, c, d] = skin[*joint][1];
            weight.mul_add(c.mul_add(z, b.mul_add(y, a.mul_add(x, d))), sum)
        })
    }

    pub fn posed(&self, n: usize, skin: &[Place<3>]) -> Vector {
        let (own, place) = (span(&self.first, n), &self.places[n]);
        self.joints[own.clone()].iter().zip(&self.weights[own]).fold([0.0; 3], |sum, (joint, weight)| {
            let at = put(&skin[*joint], place);
            from_fn(|k| weight.mul_add(at[k], sum[k]))
        })
    }
}
