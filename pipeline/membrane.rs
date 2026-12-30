mod handed;
use handed::{Filled, Given};
use std::array::from_fn;

fn dot(x: [f64; 3], y: [f64; 3]) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

#[unsafe(no_mangle)]
pub extern "C" fn taut(
    x: Given<[f64; 3]>,
    faces: Given<[usize; 4]>,
    inverse: Given<[[f64; 2]; 2]>,
    scale: Given<f64>,
    mut force: Filled<[[f64; 3]; 4]>,
    mut stiffness: Filled<[[f64; 12]; 12]>,
) -> f64 {
    let mut total = 0.0;
    for (i, &[a, b, c, _]) in faces.iter().enumerate() {
        let v = inverse[i];
        let f: [[f64; 3]; 2] = from_fn(|m| from_fn(|k| (x[b][k] - x[a][k]) * v[0][m] + (x[c][k] - x[a][k]) * v[1][m]));
        let p = dot(f[0], f[0]) - 1.0;
        let q = dot(f[1], f[1]) - 1.0;
        let r = dot(f[0], f[1]);
        let d = 0.5 * (p - q);
        let s = 0.5 * (p + q);
        let len = (d * d + r * r).sqrt();
        let top = s + len;
        if top <= 0.0 {
            continue;
        }
        let bottom = (s - len).max(0.0);
        let (u, w) = if len == 0.0 {
            (1.0, 0.0)
        } else {
            let hi = (0.5 + 0.5 * d.abs() / len).sqrt();
            let lo = r / (2.0 * len * hi);
            if d >= 0.0 { (hi, lo) } else { (lo, hi) }
        };
        let direction = [[u, w], [-w, u]];
        let y: [[f64; 3]; 2] = direction.map(|[h, k]| from_fn(|j| h * f[0][j] + k * f[1][j]));
        let z = direction.map(|dir| {
            let [m, n] = v.map(|a| dir[0] * a[0] + dir[1] * a[1]);
            [-m - n, m, n]
        });
        let h = 0.5 * scale[i];
        total += 0.25 * h * (top * top + bottom * bottom);
        if bottom == 0.0 {
            let first: [f64; 9] = from_fn(|m| z[0][m / 3] * y[0][m % 3]);
            for m in 0..9 {
                force[i][m / 3][m % 3] = h * (top * first[m])
            }
            if stiffness.is_empty() {
                continue;
            }
            let off: [f64; 9] = from_fn(|m| z[0][m / 3] * y[1][m % 3] + z[1][m / 3] * y[0][m % 3]);
            let weight = top / (2.0 * len);
            let row = &mut stiffness[i];
            for m in 0..9 {
                let stretch = 2.0 * first[m];
                let turn = weight * off[m];
                for n in 0..=m {
                    let mut a = stretch * first[n] + turn * off[n];
                    if m % 3 == n % 3 {
                        a += top * z[0][m / 3] * z[0][n / 3]
                    }
                    row[m][n] = h * a;
                    row[n][m] = h * a;
                }
            }
            continue;
        }
        let mut first = [0.0; 9];
        let mut second = [0.0; 9];
        let mut off = [0.0; 9];
        for m in 0..9 {
            first[m] = z[0][m / 3] * y[0][m % 3];
            second[m] = z[1][m / 3] * y[1][m % 3];
            off[m] = z[0][m / 3] * y[1][m % 3] + z[1][m / 3] * y[0][m % 3];
            force[i][m / 3][m % 3] = h * (top * first[m] + bottom * second[m])
        }
        if stiffness.is_empty() {
            continue;
        }
        let weight = 1.0;
        let back = 2.0;
        let row = &mut stiffness[i];
        for m in 0..9 {
            for n in 0..=m {
                let mut a = 2.0 * first[m] * first[n] + back * second[m] * second[n] + weight * off[m] * off[n];
                if m % 3 == n % 3 {
                    a += top * z[0][m / 3] * z[0][n / 3] + bottom * z[1][m / 3] * z[1][n / 3]
                }
                row[m][n] = h * a;
                row[n][m] = h * a;
            }
        }
    }
    total
}
