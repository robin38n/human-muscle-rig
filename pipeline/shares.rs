mod algebra;
mod handed;

use algebra::{cholesky, solve};
use handed::{Filled, Given, higher, lower};

const ENOUGH: f64 = 1e-4;
const DAMPING: f64 = 1e-9;
const RISES: f64 = 1e-4;
const LEAST_STEP: f64 = 1e-6;

struct Lines {
    from: Vec<usize>,
    row: Vec<usize>,
    value: Vec<f64>,
}

impl Lines {
    fn of(columns: &[f64], tall: usize) -> Self {
        let mut out = Self { from: vec![0], row: Vec::new(), value: Vec::new() };
        for column in columns.chunks_exact(tall) {
            for (row, value) in column.iter().enumerate().filter(|(_, value)| **value != 0.0) {
                out.row.push(row);
                out.value.push(*value);
            }
            out.from.push(out.row.len());
        }
        out
    }

    fn column(&self, j: usize) -> (&[usize], &[f64]) {
        let own = self.from[j]..self.from[j + 1];
        (&self.row[own.clone()], &self.value[own])
    }

    fn across(&self, by: &[f64], out: &mut [f64]) {
        for (j, out) in out.iter_mut().enumerate() {
            let (rows, values) = self.column(j);
            *out = rows.iter().zip(values).fold(0.0, |sum, (row, value)| sum + value * by[*row]);
        }
    }
}

struct Cost<'a> {
    weights: &'a [f64],
    most: &'a [f64],
    cubic: &'a [bool],
    small: f64,
}

impl Cost<'_> {
    fn taken(&self, pulled: &[f64], x: &mut [f64]) {
        for (j, (x, pulled)) in x.iter_mut().zip(pulled).enumerate() {
            let g = higher(*pulled, 0.0) / self.weights[j];
            let free = if self.cubic[j] { ((self.small * self.small + 4.0 * g).sqrt() - self.small) / 2.0 } else { g };
            *x = lower(free, self.most[j]);
        }
    }

    fn give(&self, pulled: f64, x: f64, j: usize) -> f64 {
        if pulled <= 0.0 || x >= self.most[j] {
            return 0.0;
        }
        1.0 / (self.weights[j] * if self.cubic[j] { 2.0 * x + self.small } else { 1.0 })
    }

    fn of(&self, x: f64, j: usize) -> f64 {
        let shape = if self.cubic[j] { x / 3.0 + self.small / 2.0 } else { 0.5 };
        self.weights[j] * x * x * shape
    }

    fn dual(&self, asked: &[f64], soft: &[f64], by: &[f64], pulled: &[f64], x: &[f64]) -> f64 {
        let asked = asked.iter().zip(by).fold(0.0, |sum, (asked, by)| sum + asked * by);
        let slack = soft.iter().zip(by).fold(0.0, |sum, (soft, by)| sum + soft * by * by);
        let taken =
            pulled.iter().zip(x).enumerate().fold(0.0, |sum, (j, (pulled, x))| sum + (pulled * x - self.of(*x, j)));
        asked - slack / 2.0 - taken
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn shared(
    columns: Given<f64>,
    asked: Given<f64>,
    weights: Given<f64>,
    most: Given<f64>,
    sigma: Given<f64>,
    cubic: Given<bool>,
    small: f64,
    rounds: usize,
    mut taken: Filled<f64>,
    mut multipliers: Filled<f64>,
) -> bool {
    let (tall, wide) = (asked.len(), weights.len());
    let lines = Lines::of(&columns, tall);
    let cost = Cost { weights: &weights, most: &most, cubic: &cubic, small };
    let soft: Vec<f64> = sigma.iter().map(|sigma| sigma * sigma).collect();
    let (mut by, mut there) = (multipliers.to_vec(), vec![0.0; tall]);
    let (mut pulled, mut turned, mut beyond) = (vec![0.0; wide], vec![0.0; wide], vec![0.0; wide]);
    let (mut x, mut tried) = (vec![0.0; wide], vec![0.0; wide]);
    let (mut hill, mut left) = (vec![0.0; tall * tall], vec![0.0; tall]);
    lines.across(&by, &mut pulled);
    cost.taken(&pulled, &mut x);
    let mut height = cost.dual(&asked, &soft, &by, &pulled, &x);
    for _ in 0..rounds {
        for (row, left) in left.iter_mut().enumerate() {
            *left = asked[row] - soft[row] * by[row];
        }
        for (j, x) in x.iter().enumerate().filter(|(_, x)| **x != 0.0) {
            let (rows, values) = lines.column(j);
            rows.iter().zip(values).for_each(|(row, value)| left[*row] -= value * x);
        }
        if left.iter().zip(sigma.iter()).all(|(left, sigma)| (left / sigma).abs() < ENOUGH) {
            break;
        }
        hill.fill(0.0);
        for j in 0..wide {
            let give = cost.give(pulled[j], x[j], j);
            if give == 0.0 {
                continue;
            }
            let (rows, values) = lines.column(j);
            for (k, (column, value)) in rows.iter().zip(values).enumerate() {
                let (much, below) = (give * value, &mut hill[column * tall..(column + 1) * tall]);
                rows[k..].iter().zip(&values[k..]).for_each(|(row, value)| below[*row] += much * value);
            }
        }
        for (row, soft) in soft.iter().enumerate() {
            hill[row * tall + row] += soft + DAMPING;
        }
        if !cholesky(&mut hill, tall) {
            return false;
        }
        let mut step = left.clone();
        solve(&hill, &mut step);
        let rise = left.iter().zip(&step).fold(0.0, |sum, (left, step)| sum + left * step);
        lines.across(&step, &mut turned);
        let mut share = 1.0;
        let next = loop {
            there.iter_mut().zip(by.iter().zip(&step)).for_each(|(there, (by, step))| *there = by + share * step);
            beyond.iter_mut().zip(pulled.iter().zip(&turned)).for_each(|(out, (from, way))| *out = from + share * way);
            cost.taken(&beyond, &mut tried);
            let next = cost.dual(&asked, &soft, &there, &beyond, &tried);
            if next >= height + RISES * share * rise || share < LEAST_STEP {
                break next;
            }
            share *= 0.5;
        };
        by.copy_from_slice(&there);
        lines.across(&by, &mut pulled);
        cost.taken(&pulled, &mut x);
        height = next;
    }
    taken.copy_from_slice(&x);
    multipliers.copy_from_slice(&by);
    true
}
