mod algebra;
mod handed;

use algebra::{add, dot};
use handed::{Filled, Given};

fn narrow_order(near: &[Vec<usize>]) -> Vec<usize> {
    let mut starts: Vec<usize> = (0..near.len()).collect();
    starts.sort_by_key(|at| (near[*at].len(), *at));
    let (mut order, mut seen) = (Vec::with_capacity(near.len()), vec![false; near.len()]);
    let mut next = Vec::new();
    for start in starts {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut read = order.len();
        order.push(start);
        while read < order.len() {
            next.clear();
            next.extend(near[order[read]].iter().copied().filter(|at| !std::mem::replace(&mut seen[*at], true)));
            next.sort_by_key(|at| (near[*at].len(), *at));
            order.extend_from_slice(&next);
            read += 1;
        }
    }
    order.reverse();
    order
}

struct Rows {
    first: Vec<usize>,
    begin: Vec<usize>,
    values: Vec<f64>,
}

impl Rows {
    fn row(&self, i: usize) -> &[f64] {
        &self.values[self.begin[i]..self.begin[i + 1]]
    }

    fn factored(&mut self) -> bool {
        for i in 0..self.first.len() {
            let (done, rest) = self.values.split_at_mut(self.begin[i]);
            let (own, from) = (&mut rest[..self.begin[i + 1] - self.begin[i]], self.first[i]);
            for j in from..i {
                let other = &done[self.begin[j]..self.begin[j + 1]];
                let shared = from.max(self.first[j]);
                let part = dot(&own[shared - from..j - from], &other[shared - self.first[j]..j - self.first[j]]);
                own[j - from] = (own[j - from] - part) / other[j - self.first[j]];
            }
            let (own, last) = own.split_at_mut(i - from);
            let square = last[0] - dot(own, own);
            if square.is_nan() || square <= 0.0 {
                return false;
            }
            last[0] = square.sqrt();
        }
        true
    }

    fn solve(&self, x: &mut [f64], wide: usize) {
        for i in 0..self.first.len() {
            let (done, rest) = x.split_at_mut(i * wide);
            let (own, row) = (&mut rest[..wide], self.row(i));
            for (part, other) in row.iter().zip(done[self.first[i] * wide..].chunks_exact(wide)) {
                add(own, -part, other);
            }
            own.iter_mut().for_each(|own| *own /= row[row.len() - 1]);
        }
        for i in (0..self.first.len()).rev() {
            let (done, rest) = x.split_at_mut(i * wide);
            let (own, row) = (&mut rest[..wide], self.row(i));
            own.iter_mut().for_each(|own| *own /= row[row.len() - 1]);
            for (part, other) in row.iter().zip(done[self.first[i] * wide..].chunks_exact_mut(wide)) {
                add(other, -part, own);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn solved(
    rows: Given<usize>,
    columns: Given<usize>,
    values: Given<f64>,
    right: Given<f64>,
    wide: usize,
    mut out: Filled<f64>,
) -> bool {
    let many = right.len() / wide;
    let entries = || rows.iter().zip(columns.iter()).zip(values.iter()).filter(|((row, column), _)| row >= column);
    let mut near = vec![Vec::new(); many];
    for ((row, column), _) in entries().filter(|((row, column), _)| row != column) {
        near[*row].push(*column);
        near[*column].push(*row);
    }
    near.iter_mut().for_each(|near| {
        near.sort_unstable();
        near.dedup();
    });
    let order = narrow_order(&near);
    let mut place = vec![0; many];
    order.iter().enumerate().for_each(|(i, at)| place[*at] = i);
    let first: Vec<usize> = (0..many).map(|i| near[order[i]].iter().map(|at| place[*at]).fold(i, usize::min)).collect();
    let mut begin = vec![0; many + 1];
    (0..many).for_each(|i| begin[i + 1] = begin[i] + i - first[i] + 1);
    let mut held = Rows { values: vec![0.0; begin[many]], first, begin };
    for ((row, column), value) in entries() {
        let (i, j) = (place[*row].max(place[*column]), place[*row].min(place[*column]));
        held.values[held.begin[i] + j - held.first[i]] += value;
    }
    if !held.factored() {
        return false;
    }
    let mut x = Vec::with_capacity(right.len());
    for at in &order {
        x.extend_from_slice(&right[at * wide..][..wide]);
    }
    held.solve(&mut x, wide);
    for (at, x) in order.iter().zip(x.chunks_exact(wide)) {
        out[at * wide..][..wide].copy_from_slice(x);
    }
    true
}
