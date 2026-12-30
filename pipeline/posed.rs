mod handed;

use handed::{Filled, Given, added_as_scipy_rounds};

fn product<const FRAMES: usize>(
    first: &[i32],
    column: &[i32],
    value: &[f64],
    matrices: &[[f64; 3]],
    out: &mut [[f64; 3]],
) {
    let (points, (matrices, _)) = (first.len() - 1, matrices.as_chunks::<FRAMES>());
    for (n, span) in first.windows(2).enumerate() {
        let (mut sum, span) = ([[0.0; 3]; FRAMES], span[0] as usize..span[1] as usize);
        for (column, value) in column[span.clone()].iter().zip(&value[span]) {
            let row = matrices[*column as usize].as_flattened();
            for (sum, row) in sum.as_flattened_mut().iter_mut().zip(row) {
                *sum = added_as_scipy_rounds(*sum, *value, *row);
            }
        }
        for (f, sum) in sum.into_iter().enumerate() {
            out[f * points + n] = sum;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn posed(
    first: Given<i32>,
    column: Given<i32>,
    value: Given<f64>,
    matrices: Given<[f64; 3]>,
    mut out: Filled<[f64; 3]>,
) {
    match out.len().checked_div(first.len() - 1) {
        None => {}
        Some(1) => product::<1>(&first, &column, &value, &matrices, &mut out),
        Some(8) => product::<8>(&first, &column, &value, &matrices, &mut out),
        Some(frames) => panic!("{frames} frames at once"),
    }
}
