mod handed;

use handed::{Filled, Given};
use std::array::from_fn;

#[unsafe(no_mangle)]
pub extern "C" fn pushes(a: Given<f64>, b: Given<f64>, mut f: Filled<f64>, count: usize, rounds: usize, tight: f64) {
    for _ in 0..rounds {
        let mut most = 0.0f64;
        for k in 0..count {
            let row = &a[k * count..][..count];
            let mut left = b[k];
            for j in 0..count {
                left -= row[j] * f[j]
            }
            let now = (f[k] + left / row[k]).max(0.0);
            most = most.max((now - f[k]).abs() * row[k]);
            f[k] = now;
        }
        if most < tight {
            break;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nearby(
    member: Given<i32>,
    shape: &[i64; 3],
    offsets: Given<[i64; 3]>,
    length: usize,
    near: Given<[i64; 3]>,
    count: usize,
    mut out: Filled<[i64; 3]>,
) -> bool {
    'points: for p in 0..count {
        for offset in &offsets[..length] {
            let q: [i64; 3] = from_fn(|k| near[p][k] + offset[k]);
            if (0..3).any(|k| q[k] < 0 || q[k] >= shape[k]) {
                continue;
            }
            if member[((q[0] * shape[1] + q[1]) * shape[2] + q[2]) as usize] >= 0 {
                out[p] = q;
                continue 'points;
            }
        }
        return false;
    }
    true
}
