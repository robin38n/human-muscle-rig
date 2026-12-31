use crate::handed::{Given, higher, lower};
use std::array::from_fn;

pub const POSES: usize = 8;
pub type Row = [f64; POSES];
pub type Way = [Row; 3];

#[repr(C)]
pub struct Field<'a> {
    pub values: Given<'a, f32>,
    pub shape: [usize; 3],
    pub low: [f64; 3],
    pub cells: f64,
    pub steep: f64,
}

#[repr(C)]
pub struct Touches<'a> {
    pub corners: Given<'a, [usize; 3]>,
    pub shares: Given<'a, [f64; 3]>,
    pub above: Given<'a, bool>,
    pub least: Given<'a, f64>,
    pub most: Given<'a, f64>,
    pub sink: Given<'a, f64>,
    pub lift: Given<'a, f64>,
    pub deep: f64,
    pub deeper: f64,
}

pub struct Felt {
    along: [[f64; 2]; 2],
    across: [f64; 2],
    near: f64,
    rise: f64,
    within: [f64; 3],
    steep: f64,
}

impl Field<'_> {
    #[inline(always)]
    pub fn at(&self, pose: usize, place: [f64; 3]) -> Felt {
        let [long, wide, tall] = self.shape;
        let (step, mut cell, mut within) = ([wide * tall, tall, 1], pose * long * wide * tall, [0.0; 3]);
        for k in 0..3 {
            let most = self.shape[k] as f64 - 1.001;
            let at = lower(higher(place[k].mul_add(self.cells, -self.low[k]), 0.0), most);
            let whole = at as u32;
            within[k] = at - f64::from(whole);
            cell += whole as usize * step[k];
        }
        let two = |at: usize| -> [f64; 2] {
            let two: &[f32; 2] = self.values[at..][..2].try_into().unwrap();
            two.map(f64::from)
        };
        let (from, to) = ([two(cell), two(cell + tall)], [two(cell + step[0]), two(cell + step[0] + tall)]);
        let along: [[f64; 2]; 2] = from_fn(|y| from_fn(|z| to[y][z] - from[y][z]));
        let sides: [[f64; 2]; 2] = from_fn(|y| from_fn(|z| within[0].mul_add(along[y][z], from[y][z])));
        let across: [f64; 2] = from_fn(|z| sides[1][z] - sides[0][z]);
        let [near, far]: [f64; 2] = from_fn(|z| within[1].mul_add(across[z], sides[0][z]));
        Felt { along, across, near, rise: far - near, within, steep: self.steep }
    }
}

impl Felt {
    #[inline(always)]
    pub fn off(&self) -> f64 {
        self.within[2].mul_add(self.rise, self.near)
    }

    #[inline(always)]
    pub fn way(&self) -> [f64; 3] {
        let [_, y, z] = self.within;
        let [near, far]: [f64; 2] = from_fn(|k| y.mul_add(self.along[1][k] - self.along[0][k], self.along[0][k]));
        [z.mul_add(far - near, near), z.mul_add(self.across[1] - self.across[0], self.across[0]), self.rise]
            .map(|way| way * self.steep)
    }
}

pub struct Spot {
    pub corners: [u32; 3],
    pub shares: [f64; 3],
    pub above: bool,
    pub least: f64,
    pub most: f64,
    pub sink: f64,
    pub lift: f64,
    pub deep: f64,
    pub deeper: f64,
}

impl Spot {
    #[inline(always)]
    pub fn between(&self, of: impl Fn(usize) -> f64) -> f64 {
        let ([i, j, k], [a, b, c]) = (self.corners, self.shares);
        if a == 1.0 { of(i as usize) } else { c.mul_add(of(k as usize), b.mul_add(of(j as usize), a * of(i as usize))) }
    }

    #[inline(always)]
    pub fn place(&self, x: &[Way], p: usize) -> [f64; 3] {
        let ([i, j, k], [a, b, c]) = (self.corners, self.shares);
        let i = &x[i as usize];
        if a == 1.0 {
            return from_fn(|axis| i[axis][p]);
        }
        let (j, k) = (&x[j as usize], &x[k as usize]);
        from_fn(|axis| c.mul_add(k[axis][p], b.mul_add(j[axis][p], a * i[axis][p])))
    }

    #[inline(always)]
    pub fn pushed(&self, off: f64) -> f64 {
        if off < self.least {
            let under = off - self.least;
            self.sink * self.deeper.mul_add(lower(under + self.deep, 0.0), under)
        } else if off > self.most {
            self.lift * (off - self.most)
        } else {
            0.0
        }
    }

    #[inline(always)]
    pub fn price(&self, off: f64) -> f64 {
        if off < self.least {
            let (under, far) = (off - self.least, lower(off - self.least + self.deep, 0.0));
            0.5 * self.sink * under.mul_add(under, self.deeper * far * far)
        } else {
            0.5 * self.lift * higher(off - self.most, 0.0).powi(2)
        }
    }

    pub fn room(&self, off: f64, near: f64) -> f64 {
        let under = if self.sink > 0.0 { off - self.least - near } else { f64::INFINITY };
        let over = if self.lift > 0.0 { self.most - near - off } else { f64::INFINITY };
        lower(under, over)
    }

    pub fn rate(&self, off: f64, near: f64) -> f64 {
        let deeper = if off - self.least + self.deep - 2.0 * near <= 0.0 { self.deeper } else { 0.0 };
        let sinks = if self.sink > 0.0 && off - self.least - near <= 0.0 { self.sink * (1.0 + deeper) } else { 0.0 };
        sinks + if off > self.most { self.lift } else { 0.0 }
    }
}

impl Touches<'_> {
    pub fn spots(&self) -> Vec<Spot> {
        let spot = |k: usize| Spot {
            corners: self.corners[k].map(|i| i as u32),
            shares: self.shares[k],
            above: self.above[k],
            least: self.least[k],
            most: self.most[k],
            sink: self.sink[k],
            lift: self.lift[k],
            deep: self.deep,
            deeper: self.deeper,
        };
        (0..self.corners.len()).map(spot).collect()
    }
}
