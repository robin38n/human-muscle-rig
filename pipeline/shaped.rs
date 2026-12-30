mod handed;
mod shapes;

use handed::{Filled, Given};
use shapes::{Shape, hull, within as inside};

#[unsafe(no_mangle)]
pub extern "C" fn distances(shape: &[f64; 30], points: Given<[f64; 3]>, mut out: Filled<f64>) {
    Shape::of(shape).distances(&points, &mut out);
}

#[unsafe(no_mangle)]
pub extern "C" fn within(mut points: Filled<[f64; 2]>, p: &[f64; 2], mut out: Filled<f64>) -> f64 {
    let mut corners = Vec::new();
    hull(&mut points, &mut corners);
    let (off, way) = inside(&corners, p);
    out.copy_from_slice(&way.unwrap_or([0.0; 2]));
    off
}
