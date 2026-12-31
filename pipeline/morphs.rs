#![allow(dead_code)]

use crate::handed::Given;
use std::array::from_fn;

#[repr(C)]
pub struct Forms<'a> {
    pub sizes: Given<'a, [usize; 4]>,
    pub joints: Given<'a, [i64; 2]>,
    pub numbers: Given<'a, f64>,
    pub spans: Given<'a, [usize; 3]>,
    pub columns: Given<'a, usize>,
    pub delta: Given<'a, [f64; 3]>,
}

pub struct Owned {
    sizes: Vec<[usize; 4]>,
    joints: Vec<[i64; 2]>,
    numbers: Vec<f64>,
    spans: Vec<[usize; 3]>,
    columns: Vec<usize>,
    delta: Vec<[f64; 3]>,
}

impl Owned {
    pub fn from(forms: &Forms) -> Self {
        Self {
            sizes: forms.sizes.to_vec(),
            joints: forms.joints.to_vec(),
            numbers: forms.numbers.to_vec(),
            spans: forms.spans.to_vec(),
            columns: forms.columns.to_vec(),
            delta: forms.delta.to_vec(),
        }
    }

    pub fn view(&self) -> Forms<'_> {
        Forms {
            sizes: self.sizes.as_slice().into(),
            joints: self.joints.as_slice().into(),
            numbers: self.numbers.as_slice().into(),
            spans: self.spans.as_slice().into(),
            columns: self.columns.as_slice().into(),
            delta: self.delta.as_slice().into(),
        }
    }
}

fn local<const N: usize>(matrices: &[[[f64; 4]; N]], joints: [i64; 2]) -> [f64; 4] {
    let [joint, parent] =
        joints.map(|j| &matrices[if j < 0 { matrices.len() - j.unsigned_abs() as usize } else { j as usize }]);
    let rotation: [[f64; 3]; 3] = from_fn(|i| from_fn(|j| (0..3).map(|k| parent[k][i] * joint[k][j]).sum()));
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = rotation;
    let four = [1.0 + xx - yy - zz, 1.0 - xx + yy - zz, 1.0 - xx - yy + zz, 1.0 + xx + yy + zz];
    let best = (1..4).fold(0, |a, b| if four[b] > four[a] { b } else { a });
    let row = match best {
        0 => [four[0], xy + yx, xz + zx, zy - yz],
        1 => [xy + yx, four[1], yz + zy, xz - zx],
        2 => [xz + zx, yz + zy, four[2], yx - xy],
        _ => [zy - yz, xz - zx, yx - xy, four[3]],
    };
    let length = row.iter().map(|x| x * x).sum::<f64>().sqrt();
    row.map(|x| x / length)
}

fn take<'a, T>(source: &mut &'a [T], count: usize) -> &'a [T] {
    let (here, rest) = source.split_at(count);
    *source = rest;
    here
}

impl Forms<'_> {
    pub fn shares<const N: usize>(&self, matrices: &[[[f64; 4]; N]]) -> Vec<f64> {
        let (mut numbers, mut joints) = (&self.numbers[..], &self.joints[..]);
        let mut shares = Vec::new();
        let (mut rotations, mut off) = (Vec::new(), Vec::new());
        for &[n, r, g, k] in self.sizes.iter() {
            rotations.clear();
            rotations.extend(take(&mut joints, n).iter().map(|pair| local(matrices, *pair)));
            let poses = take(&mut numbers, r * n * 4);
            let scale = take(&mut numbers, g * n);
            let widths = take(&mut numbers, g);
            let offset = take(&mut numbers, k);
            let factors = take(&mut numbers, r * k);
            let start = shares.len();
            shares.resize(start + k, 0.0);
            let out = &mut shares[start..];
            for i in 0..r {
                off.clear();
                let row = &poses[i * n * 4..][..n * 4];
                for (pose, turn) in row.as_chunks::<4>().0.iter().zip(&rotations) {
                    let dot: f64 = pose.iter().zip(turn).map(|(x, y)| x * y).sum();
                    off.push(1.0 - dot * dot);
                }
                let radial: f64 = widths
                    .iter()
                    .enumerate()
                    .map(|(j, width)| {
                        let span: f64 = scale[j * n..].iter().zip(&off).map(|(x, y)| x * y).sum();
                        (span + width).max(0.0).sqrt()
                    })
                    .sum();
                for (value, factor) in out.iter_mut().zip(&factors[i * k..]) {
                    *value += radial * factor;
                }
            }
            for (value, base) in out.iter_mut().zip(offset) {
                *value += base;
                if value.abs() <= 1e-9 {
                    *value = 0.0;
                }
            }
        }
        shares
    }

    pub fn shifts<'a>(&'a self, shares: &'a [f64]) -> impl Iterator<Item = (usize, [f64; 3])> + 'a {
        self.spans.iter().map(|&[point, first, last]| {
            let mut delta = [0.0; 3];
            for (&column, change) in self.columns[first..last].iter().zip(&self.delta[first..last]) {
                let share = shares[column];
                if share != 0.0 {
                    for i in 0..3 {
                        delta[i] += share * change[i];
                    }
                }
            }
            (point, delta)
        })
    }
}
