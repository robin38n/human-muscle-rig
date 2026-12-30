mod handed;
#[cfg(unix)]
#[link(name = "m")]
unsafe extern "C" {
    fn cbrt(x: f64) -> f64;
}
fn cube_root(x: f64) -> f64 {
    #[cfg(unix)]
    {
        unsafe { cbrt(x) }
    }
    #[cfg(not(unix))]
    {
        x.cbrt()
    }
}

mod wide;

use handed::{Filled, Given};
use std::array::from_fn;
use wide::{Lane, Mask, ONE, Tangent, WIDTH, ZERO, definite, project};

type Axes = [Lane; 3];
type Directions = [Axes; 4];
type Matrix = [Lane; 9];
type Cube = [[Lane; 24]; 24];

#[inline(always)]
fn dot(a: &[Lane], b: Axes) -> Lane {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn bend(f: Matrix, scale: Lane, a: &mut Tangent) {
    for i in 0..3 {
        let k = (i + 1) % 3;
        let m = (i + 2) % 3;
        let (r, c) = (3 * i, 3 * k);
        for j in 0..3 {
            let (u, v) = ((j + 1) % 3, (j + 2) % 3);
            let value = scale * f[3 * m + j];
            a[r + u][c + v] += value;
            a[r + v][c + u] -= value;
            a[c + v][r + u] += value;
            a[c + u][r + v] -= value;
        }
    }
}

fn add(a: &Tangent, volume: Lane, d: &Directions, tet: [usize; 4], matrix: &mut Cube) {
    for n in 0..4 {
        let mut half = [[ZERO; 9]; 3];
        let [x, y, z] = d[n].map(|v| volume * v);
        for i in 0..3 {
            for q in 0..9 {
                half[i][q] = x * a[3 * i][q] + y * a[3 * i + 1][q] + z * a[3 * i + 2][q];
            }
        }
        for m in 0..4 {
            if tet[n] < tet[m] {
                continue;
            }
            for i in 0..3 {
                for j in 0..3 {
                    matrix[3 * tet[n] + i][3 * tet[m] + j] += dot(&half[i][3 * j..], d[m]);
                }
            }
        }
    }
}

fn unpack(from: &Cube, to: &mut [f64], many: usize) {
    for a in 0..8 {
        for b in 0..=a {
            for i in 0..3 {
                for j in 0..3 {
                    let (p, q) = (3 * a + i, 3 * b + j);
                    let v = from[p][q];
                    for n in 0..many {
                        let row = &mut to[576 * n..][..576];
                        row[24 * p + q] = v.0[n];
                        row[24 * q + p] = v.0[n];
                    }
                }
            }
        }
    }
}

struct Cells<'a> {
    x: &'a [[f64; 3]],
    corners: &'a [[i64; 8]],
    tets: &'a [[usize; 4]],
    inverse: &'a [[[[f64; 3]; 3]; 6]],
    volume: &'a [[f64; 6]],
    shapes: &'a [[[[f64; 3]; 3]; 6]],
    base: &'a [[f64; 6]],
    fibres: &'a [[[[f64; 3]; 2]; 6]],
    stiffness: &'a [[[f64; 2]; 6]],
    bulk: &'a [f64],
    loose: &'a [f64],
    firm: &'a [f64],
    padding: &'a [[f64; 6]],
    lift: &'a [f64],
    lifts: &'a [[f64; 6]],
    spare: f64,
    after: f64,
    below: f64,
    toes: &'a [f64; 2],
}

struct ResultOfStep<'a> {
    energy: &'a mut [f64],
    force: &'a mut [[f64; 24]],
    projected: &'a mut [f64],
    exact: &'a mut [f64],
}

#[inline(always)]
fn pull(over: Lane, toe: f64) -> (Lane, Lane, Lane) {
    let young = Mask(over.0.map(|x| x < toe));
    let cost = young.select(over * over * over / (6.0 * toe), over * over / 2.0 - toe * over / 2.0 + toe * toe / 6.0);
    let force = young.select(over * over / (2.0 * toe), over - toe / 2.0);
    (cost, force, young.select(over / toe, ONE))
}

fn fibres(
    a: &mut Tangent,
    axis: Axes,
    ya: Matrix,
    d: Matrix,
    co: Matrix,
    up: Lane,
    w: Lane,
    over_j: Lane,
    over_l: Lane,
    length: Lane,
) {
    let l3 = over_l * over_l * over_l;
    let mixed = over_j * over_l / 3.0;
    let own4 = 4.0 * length * over_j * over_j / 9.0;
    for p in 0..9 {
        for q in 0..=p {
            let mut k = -ya[p] * ya[q] * l3 - (ya[p] * co[q] + co[p] * ya[q]) * mixed + own4 * co[p] * co[q];
            if p / 3 == q / 3 {
                k += axis[p % 3] * axis[q % 3] * over_l
            }
            a[p][q] += up * d[p] * d[q] + w * k;
        }
    }
}

impl Cells<'_> {
    fn evaluate<const MODE: i32, const CUT: bool>(&self, start: usize, many: usize, out: &mut ResultOfStep) {
        let cube: [usize; WIDTH] = from_fn(|i| start + i.min(many - 1));
        let x: [Axes; 8] = from_fn(|c| {
            from_fn(|k| {
                Lane(cube.map(|i| {
                    let node = self.corners[i][c];
                    if node < 0 { 0.0 } else { self.x[node as usize][k] }
                }))
            })
        });
        let mut k = [[ZERO; 24]; 24];
        let mut exact = [[ZERO; 24]; 24];
        let (mut g, mut force) = ([ZERO; 24], [ZERO; 24]);
        let (mut total, mut mean) = (ZERO, ZERO);
        let mut flat = [false; WIDTH];
        let mut f = [[ZERO; 9]; 6];
        let mut co = [[ZERO; 9]; 6];
        let mut j = [ZERO; 6];
        let mut dirs = [[[ZERO; 3]; 4]; 6];
        let mut vol = [ZERO; 6];
        for t in 0..6 {
            let tet = self.tets[t];
            let volume = Lane(cube.map(|i| self.volume[i][t]));
            let on = volume.positive();
            let b: [Axes; 3] = from_fn(|r| from_fn(|s| Lane(cube.map(|i| self.inverse[i][t][r][s]))));
            dirs[t][0] = from_fn(|q| -(b[0][q] + b[1][q] + b[2][q]));
            dirs[t][1..].copy_from_slice(&b);
            for r in 0..3 {
                let [base, u, v, w] = tet.map(|c| x[c][r]);
                for q in 0..3 {
                    let value = (u - base) * b[0][q] + (v - base) * b[1][q] + (w - base) * b[2][q];
                    f[t][3 * r + q] = on.select(value, if r == q { ONE } else { ZERO });
                }
            }
            for r in 0..3 {
                let (u, v) = (3 * ((r + 1) % 3), 3 * ((r + 2) % 3));
                for q in 0..3 {
                    let (a, b) = ((q + 1) % 3, (q + 2) % 3);
                    co[t][3 * r + q] = f[t][u + a] * f[t][v + b] - f[t][u + b] * f[t][v + a];
                }
            }
            let det = dot(&f[t], [co[t][0], co[t][1], co[t][2]]);
            let good = det.positive();
            flat = from_fn(|i| flat[i] | !good.0[i]);
            j[t] = good.select(det, ONE);
            vol[t] = on.select(volume, ZERO);
            total += vol[t];
            mean += vol[t] * j[t];
        }
        mean = mean / total;
        let [bulk, loose, firm, lift] = [self.bulk, self.loose, self.firm, self.lift].map(|v| Lane(cube.map(|i| v[i])));
        let rest = bulk - loose;
        let push = rest * (mean - 1.0) + lift;
        let mut energy = total * (0.5 * rest * (mean - 1.0) + lift) * (mean - 1.0);
        for t in 0..6 {
            if MODE == 0 && many == 1 && flat[0] {
                break;
            }
            let tet = self.tets[t];
            let (v, f, co, j, dirs) = (vol[t], f[t], co[t], j[t], &dirs[t]);
            if !v.positive().any() {
                continue;
            }
            let shape: Matrix = from_fn(|r| Lane(cube.map(|i| self.shapes[i][t][r / 3][r % 3])));
            let own = Lane(cube.map(|i| self.lifts[i][t]));
            let base = Lane(cube.map(|i| self.base[i][t]));
            let mut fs = [ZERO; 9];
            let mut trace = ZERO;
            for r in 0..3 {
                for s in 0..3 {
                    fs[3 * r + s] = f[3 * r] * shape[s] + f[3 * r + 1] * shape[3 + s] + f[3 * r + 2] * shape[6 + s];
                    trace += fs[3 * r + s] * f[3 * r + s];
                }
            }
            let root = ONE / Lane(j.0.map(cube_root));
            let (scale, over_j) = (root * root, ONE / j);
            let mut each = loose * (j - 1.0) + push;
            let past = (j - 1.0).abs() - self.spare;
            let beyond = past.positive();
            let (cost, rate, slope) = pull(past, self.after);
            let mut held = beyond.select(firm * cost, ZERO);
            each += beyond.select(Mask(j.0.map(|x| x > 1.0)).select(firm, -firm) * rate, ZERO);
            let mut stiffer = beyond.select(firm * slope, ZERO);
            let thin = Mask(j.0.map(|x| x < self.below));
            if thin.any() {
                let z = thin.select(j / self.below, ONE);
                let left = ONE - z;
                let over = left / z;
                let ln = Lane(z.0.map(f64::ln));
                held -= bulk * left * left * ln;
                each += bulk * (2.0 * left * ln - left * over) / self.below;
                stiffer += thin.select(bulk * (4.0 * over - 2.0 * ln + over * over) / (self.below * self.below), ZERO);
            }
            each += own;
            energy += v * (0.5 * scale * trace - 1.5 * base + (0.5 * loose * (j - 1.0) + own) * (j - 1.0) + held);
            let (active, added, norm, d, shear) = if CUT {
                let missing = Lane(cube.map(|i| self.padding[i][t]));
                let mut norm = ZERO;
                for u in f {
                    norm += u * u
                }
                let over = scale * norm - 3.0;
                let active = over.positive().select(missing, ZERO);
                let added = active * over;
                energy += v * (0.25 * added * over);
                let d = norm * over_j / 3.0;
                let shear: Matrix = from_fn(|i| scale * (f[i] - d * co[i]));
                (active, added, norm, d, shear)
            } else {
                (ZERO, ZERO, ZERO, ZERO, [ZERO; 9])
            };
            let third = trace * over_j / 3.0;
            let mut stress: Matrix = from_fn(|i| scale * (fs[i] - third * co[i]) + each * co[i]);
            let mut bending = each - scale * third;
            if CUT {
                for i in 0..9 {
                    stress[i] += added * shear[i]
                }
                bending = bending - added * scale * d;
            }
            let mut a = [[ZERO; 9]; 9];
            if MODE != 0 {
                if CUT {
                    for i in 0..9 {
                        fs[i] += added * f[i]
                    }
                    trace += added * norm
                }
                let both = -2.0 * scale * over_j / 3.0;
                let twice = 5.0 * scale * trace * over_j * over_j / 9.0 + loose + stiffer;
                for p in 0..9 {
                    for q in 0..=p {
                        let mut z = both * (fs[p] * co[q] + co[p] * fs[q]) + twice * co[p] * co[q];
                        if p / 3 == q / 3 {
                            let mut value = shape[3 * (p % 3) + q % 3];
                            if CUT && p == q {
                                value += added
                            }
                            z += scale * value
                        }
                        a[p][q] = if CUT { z + 2.0 * active * shear[p] * shear[q] } else { z };
                    }
                }
            }
            for fibre in 0..2 {
                let stiff = Lane(cube.map(|i| self.stiffness[i][t][fibre]));
                if !stiff.positive().any() {
                    continue;
                }
                let axis: Axes = from_fn(|r| Lane(cube.map(|i| self.fibres[i][t][fibre][r])));
                let y: Axes = from_fn(|i| dot(&f[3 * i..], axis));
                let length = dot(&y, y).sqrt();
                let over = root * length - 1.0;
                let on = Mask(from_fn(|i| (over.0[i] > 0.0) & (stiff.0[i] > 0.0)));
                if !on.any() {
                    continue;
                }
                let length = on.select(length, ONE);
                let stiff = on.select(stiff, ZERO);
                let (cost, rate, slope) = pull(over, self.toes[fibre]);
                let over_l = ONE / length;
                let part = length * over_j / 3.0;
                let ya: Matrix = from_fn(|i| y[i / 3] * axis[i % 3]);
                let d: Matrix = from_fn(|i| root * (ya[i] * over_l - part * co[i]));
                for i in 0..9 {
                    stress[i] += stiff * rate * d[i]
                }
                energy += v * stiff * cost;
                if MODE == 0 {
                    continue;
                }
                let w = stiff * rate * root;
                bending -= w * part;
                fibres(&mut a, axis, ya, d, co, stiff * slope, w, over_j, over_l, length);
            }
            for n in 0..4 {
                let at = 3 * tet[n];
                for i in 0..3 {
                    force[at + i] += v * dot(&stress[3 * i..], dirs[n]);
                    g[at + i] += v * dot(&co[3 * i..], dirs[n]);
                }
            }
            if MODE == 0 {
                continue;
            }
            for p in 0..9 {
                for q in 0..p {
                    a[q][p] = a[p][q]
                }
            }
            bend(f, bending, &mut a);
            if MODE == 3 {
                add(&a, v, dirs, tet, &mut exact)
            }
            if MODE != 2 {
                let good = definite(&a);
                project(&mut a, Mask(from_fn(|n| good.0[n] | (v.0[n] <= 0.0) | flat[n])));
            }
            add(&a, v, dirs, tet, &mut k);
        }
        for n in 0..many {
            out.energy[cube[n]] = if flat[n] { f64::INFINITY } else { energy.0[n] };
            out.force[cube[n]] = if flat[n] { [0.0; 24] } else { force.map(|x| x.0[n]) };
        }
        if MODE != 0 {
            let share = rest / total;
            for p in 0..24 {
                for q in 0..=p + 2 - p % 3 {
                    let a = share * g[p] * g[q];
                    k[p][q] += a;
                    if MODE == 3 {
                        exact[p][q] += a
                    }
                }
            }
            unpack(&k, &mut out.projected[576 * start..], many);
            if MODE == 3 {
                unpack(&exact, &mut out.exact[576 * start..], many)
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cells(
    x: Given<[f64; 3]>,
    corners: Given<[i64; 8]>,
    tets: Given<[usize; 4]>,
    inverse: Given<[[[f64; 3]; 3]; 6]>,
    volume: Given<[f64; 6]>,
    shapes: Given<[[[f64; 3]; 3]; 6]>,
    base: Given<[f64; 6]>,
    fibres: Given<[[[f64; 3]; 2]; 6]>,
    stiffness: Given<[[f64; 2]; 6]>,
    bulk: Given<f64>,
    loose: Given<f64>,
    firm: Given<f64>,
    padding: Given<[f64; 6]>,
    lift: Given<f64>,
    lifts: Given<[f64; 6]>,
    spare: f64,
    after: f64,
    below: f64,
    toes: &[f64; 2],
    mode: i32,
    mut energy: Filled<f64>,
    mut force: Filled<[f64; 24]>,
    mut projected: Filled<f64>,
    mut exact: Filled<f64>,
) {
    let count = corners.len();
    let data = Cells {
        x: &x,
        corners: &corners,
        tets: &tets,
        inverse: &inverse,
        volume: &volume,
        shapes: &shapes,
        base: &base,
        fibres: &fibres,
        stiffness: &stiffness,
        bulk: &bulk,
        loose: &loose,
        firm: &firm,
        padding: &padding,
        lift: &lift,
        lifts: &lifts,
        spare,
        after,
        below,
        toes,
    };
    let mut out = ResultOfStep { energy: &mut energy, force: &mut force, projected: &mut projected, exact: &mut exact };
    for start in (0..count).step_by(WIDTH) {
        let many = WIDTH.min(count - start);
        match (padding.is_empty(), mode) {
            (true, 0) => data.evaluate::<0, false>(start, many, &mut out),
            (true, 1) => data.evaluate::<1, false>(start, many, &mut out),
            (true, 2) => data.evaluate::<2, false>(start, many, &mut out),
            (true, _) => data.evaluate::<3, false>(start, many, &mut out),
            (false, 0) => data.evaluate::<0, true>(start, many, &mut out),
            (false, 1) => data.evaluate::<1, true>(start, many, &mut out),
            (false, 2) => data.evaluate::<2, true>(start, many, &mut out),
            (false, _) => data.evaluate::<3, true>(start, many, &mut out),
        }
    }
}
