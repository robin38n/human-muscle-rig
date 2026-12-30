use crate::handed::Real;

pub type Place = [f64; 3];
pub type Shape = [usize; 3];

#[derive(Clone, Copy)]
pub struct Between {
    pub low: usize,
    up: usize,
    share: [f64; 2],
}

impl Between {
    pub fn cells(at: f64, count: usize) -> Self {
        let last = (count - 1) as f64;
        let held = if at < 0.0 { 0.0 } else { at };
        let held = if held > last { last } else { held };
        let (low, less) = (held as usize, 1.0 - (held - held.floor()));
        Self { low, up: usize::from(low + 1 < count), share: [less, 1.0 - less] }
    }
}

pub fn corners<T: Real>(field: &[T], shape: &Shape, wide: usize, [x, y, z]: &[Between; 3]) -> [f64; 8] {
    let (line, plane) = (shape[2] * wide, shape[1] * shape[2] * wide);
    let first = x.low * plane + y.low * line + z.low * wide;
    let (x, y, z) = (x.up * plane, y.up * line, z.up * wide);
    assert!(first + x + y + z < field.len());
    [0, z, y, y + z, x, x + z, x + y, x + y + z].map(|more| unsafe { *field.get_unchecked(first + more) }.into())
}

pub fn mean(corners: &[f64; 8], [x, y, z]: &[Between; 3]) -> f64 {
    corners
        .iter()
        .enumerate()
        .fold(0.0, |sum, (k, corner)| sum + corner * x.share[k >> 2] * y.share[k >> 1 & 1] * z.share[k & 1])
}
