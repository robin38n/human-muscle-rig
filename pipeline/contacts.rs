mod handed;

use handed::{Filled, Given, added_as_scipy_rounds, higher};
use std::array::from_fn;

type Point = [f64; 3];

fn apart(a: &Point, b: &Point) -> Point {
    from_fn(|k| a[k] - b[k])
}

fn length(way: &Point) -> f64 {
    (way[0] * way[0] + way[1] * way[1] + way[2] * way[2]).sqrt()
}

#[unsafe(no_mangle)]
pub extern "C" fn contacts(
    points: Given<[f64; 3]>,
    corners: Given<usize>,
    own: Given<usize>,
    other: Given<usize>,
    first: Given<i32>,
    round: Given<i32>,
    one: Given<usize>,
    reach: f64,
    mut crossed: Filled<f64>,
) {
    let faces = corners.len() / 3;
    let across = |face: usize| {
        let [a, b, c] = from_fn(|k| &points[corners[k * faces + face]]);
        let (p, q) = (apart(b, a), apart(c, a));
        [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]]
    };
    let across: Vec<Point> = (0..faces).map(across).collect();
    for (n, crossed) in crossed.iter_mut().enumerate() {
        let between = apart(&points[other[n]], &points[own[n]]);
        *crossed = 0.0;
        if length(&between) >= reach {
            continue;
        }
        let round = round[first[n] as usize..first[n + 1] as usize].iter().map(|face| &across[*face as usize]);
        let whole = round.fold([0.0; 3], |sum, way| from_fn(|k| sum[k] + way[k]));
        let normal = [whole, across[one[n]], [0.0, 1.0, 0.0]].into_iter().find(|way| length(way) >= 1e-12).unwrap();
        let way = normal.map(|k| k / length(&normal));
        let gap = added_as_scipy_rounds(between[0] * way[0], between[2], way[2]) + between[1] * way[1];
        *crossed = higher(-gap, 0.0);
    }
}
