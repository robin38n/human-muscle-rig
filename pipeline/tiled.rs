mod figure;
mod handed;
mod morphs;
mod tiles;

use handed::{Filled, Given, higher, lower};
use std::array::from_fn;
use tiles::laid as laid_out;

#[unsafe(no_mangle)]
pub extern "C" fn laid(
    points: Given<[f64; 3]>,
    lead: Given<usize>,
    mut order: Filled<usize>,
    mut first_point: Filled<usize>,
    mut first_tile: Filled<usize>,
    mut many: Filled<usize>,
) {
    let found = laid_out(&points, &lead);
    order.copy_from_slice(&found.order);
    first_point[..found.first_point.len()].copy_from_slice(&found.first_point);
    first_tile[..found.first_tile.len()].copy_from_slice(&found.first_tile);
    many.copy_from_slice(&[found.first_point.len(), found.first_tile.len()]);
}

#[unsafe(no_mangle)]
pub extern "C" fn bounded(
    points: Given<[f64; 3]>,
    joints: Given<[u16; 4]>,
    weights: Given<[f64; 4]>,
    first: Given<usize>,
    mut middle: Filled<[f64; 3]>,
    mut radius: Filled<f64>,
    mut first_bone: Filled<usize>,
    mut bones: Filled<usize>,
) -> usize {
    let mut many = 0;
    for (k, own) in first.windows(2).enumerate() {
        let own = own[0]..own[1];
        let side = |k: usize, one: fn(f64, f64) -> f64| points[own.clone()].iter().map(|p| p[k]).reduce(one).unwrap();
        middle[k] = from_fn(|k| 0.5 * (side(k, lower) + side(k, higher)));
        let off = |p: &[f64; 3]| (0..3).fold(0.0, |sum, n| sum + (p[n] - middle[k][n]).powi(2)).sqrt();
        radius[k] = points[own.clone()].iter().map(off).fold(0.0, higher);
        let mut held: Vec<(usize, f64)> = Vec::new();
        for (joint, weight) in joints[own.clone()].as_flattened().iter().zip(weights[own].as_flattened()) {
            let joint = usize::from(*joint);
            match held.iter_mut().find(|held| held.0 == joint) {
                _ if *weight == 0.0 => (),
                Some(held) => held.1 += weight,
                None => held.push((joint, *weight)),
            }
        }
        held.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        first_bone[k] = many;
        for (joint, _) in held {
            bones[many] = joint;
            many += 1;
        }
    }
    first_bone[first.len() - 1] = many;
    many
}
