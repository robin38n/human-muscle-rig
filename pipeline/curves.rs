mod handed;

use handed::{Filled, Given};

fn end_slope(near: f64, far: f64, first: f64, second: f64) -> f64 {
    let slope = ((2.0 * near + far) * first - near * second) / (near + far);
    if sign(slope) != sign(first) {
        0.0
    } else if sign(first) != sign(second) && slope.abs() > 3.0 * first.abs() {
        3.0 * first
    } else {
        slope
    }
}

fn sign(x: f64) -> i8 {
    i8::from(x > 0.0) - i8::from(x < 0.0)
}

#[unsafe(no_mangle)]
pub extern "C" fn monotone(knots: Given<f64>, values: Given<f64>, mut out: Filled<f64>) {
    let step: Vec<f64> = knots.windows(2).map(|at| at[1] - at[0]).collect();
    let rise: Vec<f64> = values.windows(2).zip(&step).map(|(at, step)| (at[1] - at[0]) / step).collect();
    let last = step.len() - 1;
    if last == 0 {
        out.fill(rise[0]);
        return;
    }
    for k in 1..last + 1 {
        let (before, after) = (rise[k - 1], rise[k]);
        out[k] = if sign(before) != sign(after) || before == 0.0 {
            0.0
        } else {
            let (first, second) = (2.0 * step[k] + step[k - 1], step[k] + 2.0 * step[k - 1]);
            1.0 / ((first / before + second / after) / (first + second))
        };
    }
    out[0] = end_slope(step[0], step[1], rise[0], rise[1]);
    out[last + 1] = end_slope(step[last], step[last - 1], rise[last], rise[last - 1]);
}

fn tridiagonal(below: &[f64], middle: &[f64], above: &[f64], right: &mut [f64]) {
    let many = middle.len();
    let mut over = vec![0.0; many];
    let mut pivot = middle[0];
    right[0] /= pivot;
    for i in 1..many {
        over[i] = above[i - 1] / pivot;
        pivot = middle[i] - below[i] * over[i];
        right[i] = (right[i] - below[i] * right[i - 1]) / pivot;
    }
    for i in (0..many - 1).rev() {
        right[i] -= over[i + 1] * right[i + 1];
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn spline(knots: Given<f64>, values: Given<f64>, wide: usize, periodic: bool, mut out: Filled<f64>) {
    let many = knots.len();
    let step: Vec<f64> = knots.windows(2).map(|at| at[1] - at[0]).collect();
    let last = step.len() - 1;
    for c in 0..wide {
        let value = |k: usize| values[k * wide + c];
        let rise: Vec<f64> = (0..many - 1).map(|k| (value(k + 1) - value(k)) / step[k]).collect();
        let slopes: Vec<f64> = if periodic && many == 2 {
            vec![0.0; 2]
        } else if periodic && many == 3 {
            let weighed = rise[0] / step[0] + rise[1] / step[1];
            vec![weighed / (1.0 / step[0] + 1.0 / step[1]); 3]
        } else {
            let unknown = if periodic { many - 1 } else { many };
            let (mut below, mut middle, mut above) = (vec![0.0; unknown], vec![0.0; unknown], vec![0.0; unknown]);
            let mut right = vec![0.0; unknown];
            for k in 1..many - 1 {
                (below[k], middle[k], above[k]) = (step[k], 2.0 * (step[k - 1] + step[k]), step[k - 1]);
                right[k] = 3.0 * (step[k] * rise[k - 1] + step[k - 1] * rise[k]);
            }
            if periodic {
                (middle[0], above[0]) = (2.0 * (step[last] + step[0]), step[last]);
                right[0] = 3.0 * (step[0] * rise[last] + step[last] * rise[0]);
                let size = unknown - 1;
                let mut first = right[..size].to_vec();
                let mut second = vec![0.0; size];
                second[0] = -step[0];
                second[size - 1] = -step[last - 2];
                for x in [&mut first, &mut second] {
                    tridiagonal(&below[..size], &middle[..size], &above[..size], x);
                }
                let (corner, under) = (step[last - 1], step[last]);
                let own = (right[size] - corner * first[0] - under * first[size - 1])
                    / (2.0 * (step[last] + step[last - 1]) + corner * second[0] + under * second[size - 1]);
                let mut slopes: Vec<f64> = first.iter().zip(&second).map(|(a, b)| a + own * b).collect();
                slopes.extend([own, slopes[0]]);
                slopes
            } else {
                (middle[0], above[0]) = (2.0 * step[0], step[0]);
                right[0] = 3.0 * (value(1) - value(0));
                (below[many - 1], middle[many - 1]) = (step[last], 2.0 * step[last]);
                right[many - 1] = 3.0 * (value(many - 1) - value(many - 2));
                tridiagonal(&below, &middle, &above, &mut right);
                right
            }
        };
        for (k, slope) in slopes.iter().enumerate() {
            out[k * wide + c] = *slope;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cubic(
    knots: Given<f64>,
    values: Given<f64>,
    slopes: Given<f64>,
    periodic: bool,
    asked: Given<f64>,
    mut out: Filled<f64>,
) {
    let wide = values.len() / knots.len();
    let (first, round) = (knots[0], knots[knots.len() - 1] - knots[0]);
    for (asked, out) in asked.iter().zip(out.chunks_exact_mut(wide)) {
        let at = if periodic { first + (asked - first).rem_euclid(round) } else { *asked };
        let k = knots[1..knots.len() - 1].partition_point(|knot| *knot <= at);
        let (step, past) = (knots[k + 1] - knots[k], at - knots[k]);
        let square = past * past;
        for (c, out) in out.iter_mut().enumerate() {
            let (low, high) = (values[k * wide + c], values[(k + 1) * wide + c]);
            let (from, to) = (slopes[k * wide + c], slopes[(k + 1) * wide + c]);
            let rise = (high - low) / step;
            let turn = (from + to - 2.0 * rise) / step;
            *out = low + from * past + ((rise - from) / step - turn) * square + turn / step * (square * past);
        }
    }
}
