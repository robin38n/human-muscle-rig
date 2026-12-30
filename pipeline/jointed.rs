mod handed;

use handed::{Filled, Given, added_as_scipy_rounds};
use std::array::from_fn;

type Matrix = [[f64; 4]; 4];

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    a.map(|[x, y, z, w]| {
        let even: [f64; 4] = from_fn(|k| added_as_scipy_rounds(x * b[0][k], z, b[2][k]));
        let odd: [f64; 4] = from_fn(|k| added_as_scipy_rounds(y * b[1][k], w, b[3][k]));
        from_fn(|k| even[k] + odd[k])
    })
}

#[inline(always)]
fn local([x, y, z, w]: [f64; 4], [right, up, front]: [f64; 3]) -> Matrix {
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), right],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), up],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), front],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

#[unsafe(no_mangle)]
pub extern "C" fn worlds(
    parents: Given<i64>,
    offsets: Given<[f64; 3]>,
    turns: Given<[f64; 4]>,
    roots: Given<[f64; 3]>,
    mut out: Filled<[[f64; 4]; 4]>,
) {
    let joints = parents.len();
    let poses = out.chunks_exact_mut(joints).zip(turns.chunks_exact(joints));
    for ((world, turns), root) in poses.zip(roots.iter()) {
        world[0] = local(turns[0], from_fn(|k| offsets[0][k] + root[k]));
        for j in 1..joints {
            world[j] = product(&world[parents[j] as usize], &local(turns[j], offsets[j]));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn moved(
    joints: Given<i64>,
    parents: Given<i64>,
    offsets: Given<[f64; 3]>,
    turns: Given<[f64; 4]>,
    mut world: Filled<[[f64; 4]; 4]>,
) {
    for j in joints.iter().map(|&j| j as usize) {
        world[j] = product(&world[parents[j] as usize], &local(turns[j], offsets[j]));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn unbound(worlds: Given<[[f64; 4]; 4]>, positions: Given<[f64; 3]>, mut out: Filled<[[f64; 4]; 4]>) {
    for (n, (world, out)) in worlds.iter().zip(out.iter_mut()).enumerate() {
        let [x, y, z] = positions[n % positions.len()];
        *out = product(world, &[[1.0, 0.0, 0.0, -x], [0.0, 1.0, 0.0, -y], [0.0, 0.0, 1.0, -z], [0.0, 0.0, 0.0, 1.0]]);
    }
}
