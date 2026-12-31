mod alike;
mod handed;

use alike::run;
use handed::{Filled, Given};
use std::array::from_fn;

const NOT_YET: u32 = u32::MAX;

fn put<T>(value: T, many: &mut usize, out: &mut [T]) {
    if let Some(place) = out.get_mut(*many) {
        *place = value;
    }
    *many += 1;
}

fn nearness(off: f64) -> f64 {
    1.0 / (f64::EPSILON + off.abs())
}

fn crossed(rows: [&[bool]; 4], ends: &mut [[u8; 2]], out: &mut [bool]) {
    let [a, b, c, d] = rows;
    for (ends, ((a, b), (c, d))) in ends.iter_mut().zip(a.iter().zip(b).zip(c.iter().zip(d))) {
        *ends = [u8::from(a | b | c | d), u8::from(a & b & c & d)];
    }
    for (out, [here, next]) in out.iter_mut().zip(ends.array_windows()) {
        *out = (here[0] | next[0]) & !(here[1] & next[1]) == 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cubes(
    field: Given<f32>,
    shape: &[usize; 3],
    level: f64,
    tiles: Given<[u8; 16]>,
    mut points: Filled<[f32; 3]>,
    mut faces: Filled<[i64; 3]>,
    mut many: Filled<usize>,
) -> bool {
    let [deep, wide, tall] = *shape;
    let steps = [wide * tall, tall, 1];
    let above: Vec<bool> = field.iter().map(|value| f64::from(*value) > level).collect();
    let mut cut = [vec![[NOT_YET; 3]; steps[0]], vec![[NOT_YET; 3]; steps[0]]];
    let (mut ends, mut here) = (vec![[0; 2]; tall], vec![false; tall - 1]);
    for x in 0..deep - 1 {
        for y in 0..wide - 1 {
            let rows: [usize; 4] = from_fn(|n| ((x + n / 2) * wide + y + n % 2) * tall);
            crossed(rows.map(|row| &above[row..row + tall]), &mut ends, &mut here);
            let mut z = run(false, &here);
            while z < here.len() {
                let code = (0..8).fold(0, |code, k| code | usize::from(above[rows[k / 2] + z + k % 2]) << k);
                let [edges, tile @ ..] = &tiles[code];
                if *edges == 0 {
                    return false;
                }
                for corners in tile[..*edges as usize].as_chunks::<3>().0 {
                    let face = corners.map(|edge| {
                        let (low, axis) = (edge as usize / 3, edge as usize % 3);
                        let place = [x + low / 4, y + low / 2 % 2, z + low % 2];
                        let number = &mut cut[place[0] % 2][place[1] * tall + place[2]][axis];
                        if *number == NOT_YET {
                            *number = many[0] as u32;
                            let at = (place[0] * wide + place[1]) * tall + place[2];
                            let [near, far] = [at, at + steps[axis]].map(|at| nearness(f64::from(field[at]) - level));
                            let mut point = place.map(|along| along as f64);
                            point[axis] += far / (near + far);
                            put(point.map(|along| along as f32), &mut many[0], &mut points);
                        }
                        i64::from(*number)
                    });
                    put(face, &mut many[1], &mut faces);
                }
                z += 1 + run(false, &here[z + 1..]);
            }
        }
        cut[x % 2].fill([NOT_YET; 3]);
    }
    true
}
