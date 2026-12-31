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
    fn empty(first: Vec<usize>) -> Self {
        let mut begin = vec![0; first.len() + 1];
        for (i, from) in first.iter().enumerate() {
            begin[i + 1] = begin[i] + i - from + 1;
        }
        Self { values: vec![0.0; begin[first.len()]], first, begin }
    }

    #[inline(always)]
    fn answered(&mut self, order: &[usize], right: &[f64], wide: usize, out: &mut [f64]) -> bool {
        if !self.factored() {
            return false;
        }
        answer(order, &self.first, &self.begin, &self.values, right, wide, out);
        true
    }

    #[inline(always)]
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
}

fn solve(first: &[usize], begin: &[usize], values: &[f64], x: &mut [f64], wide: usize) {
    if wide == 1 {
        for (i, &from) in first.iter().enumerate() {
            let row = &values[begin[i]..begin[i + 1]];
            let mut answer = x[i];
            for (part, other) in row.iter().zip(&x[from..i]) {
                answer = (-part).mul_add(*other, answer);
            }
            x[i] = answer / row[row.len() - 1];
        }
        for (i, &from) in first.iter().enumerate().rev() {
            let row = &values[begin[i]..begin[i + 1]];
            x[i] /= row[row.len() - 1];
            let answer = x[i];
            for (part, other) in row.iter().zip(&mut x[from..i]) {
                *other = (-part).mul_add(answer, *other);
            }
        }
        return;
    }
    for i in 0..first.len() {
        let (done, rest) = x.split_at_mut(i * wide);
        let (own, row) = (&mut rest[..wide], &values[begin[i]..begin[i + 1]]);
        for (part, other) in row.iter().zip(done[first[i] * wide..].chunks_exact(wide)) {
            add(own, -part, other);
        }
        own.iter_mut().for_each(|own| *own /= row[row.len() - 1]);
    }
    for i in (0..first.len()).rev() {
        let (done, rest) = x.split_at_mut(i * wide);
        let (own, row) = (&mut rest[..wide], &values[begin[i]..begin[i + 1]]);
        own.iter_mut().for_each(|own| *own /= row[row.len() - 1]);
        for (part, other) in row.iter().zip(done[first[i] * wide..].chunks_exact_mut(wide)) {
            add(other, -part, own);
        }
    }
}

fn answer(
    order: &[usize],
    first: &[usize],
    begin: &[usize],
    values: &[f64],
    right: &[f64],
    wide: usize,
    out: &mut [f64],
) {
    let mut x = Vec::with_capacity(right.len());
    for at in order {
        x.extend_from_slice(&right[at * wide..][..wide]);
    }
    solve(first, begin, values, &mut x, wide);
    for (at, x) in order.iter().zip(x.chunks_exact(wide)) {
        out[at * wide..][..wide].copy_from_slice(x);
    }
}

fn profile(rows: &[usize], columns: &[usize], many: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut near = vec![Vec::new(); many];
    for (row, column) in rows.iter().zip(columns.iter()).filter(|(row, column)| row > column) {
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

    (order, place, first)
}

fn fill(held: &mut Rows, place: &[usize], rows: &[usize], columns: &[usize], values: &[f64]) {
    for ((row, column), value) in
        rows.iter().zip(columns.iter()).zip(values.iter()).filter(|((row, column), _)| row >= column)
    {
        let (i, j) = (place[*row].max(place[*column]), place[*row].min(place[*column]));
        held.values[held.begin[i] + j - held.first[i]] += value;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn layout(
    rows: Given<usize>,
    columns: Given<usize>,
    mut order: Filled<usize>,
    mut place: Filled<usize>,
    mut first: Filled<usize>,
) {
    let (a, b, c) = profile(&rows, &columns, order.len());
    order.copy_from_slice(&a);
    place.copy_from_slice(&b);
    first.copy_from_slice(&c);
}

#[unsafe(no_mangle)]
pub extern "C" fn factor(
    rows: Given<usize>,
    columns: Given<usize>,
    values: Given<f64>,
    place: Given<usize>,
    first: Given<usize>,
    mut begin: Filled<usize>,
    mut packed: Filled<f64>,
) -> bool {
    let mut held = Rows::empty(first.to_vec());
    fill(&mut held, &place, &rows, &columns, &values);
    if !held.factored() {
        return false;
    }
    begin.copy_from_slice(&held.begin);
    packed.copy_from_slice(&held.values);
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn substitute(
    order: Given<usize>,
    first: Given<usize>,
    begin: Given<usize>,
    packed: Given<f64>,
    right: Given<f64>,
    wide: usize,
    mut out: Filled<f64>,
) {
    answer(&order, &first, &begin, &packed, &right, wide, &mut out);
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

    let (order, place, first) = profile(&rows, &columns, many);
    let mut held = Rows::empty(first);
    fill(&mut held, &place, &rows, &columns, &values);
    held.answered(&order, &right, wide, &mut out)
}

fn order_of_shared_rows(first: &[usize], to: &[usize], many: usize) -> Vec<usize> {
    let mut held = vec![Vec::new(); many];
    for (row, own) in first.array_windows::<2>().enumerate() {
        to[own[0]..own[1]].iter().for_each(|column| held[*column].push(row));
    }
    let narrow = |at: &usize| (held[*at].len(), *at);
    let mut starts: Vec<usize> = (0..many).collect();
    starts.sort_by_key(narrow);
    let (mut order, mut seen) = (Vec::with_capacity(many), vec![false; many]);
    let mut walked = vec![false; first.len() - 1];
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
            for row in &held[order[read]] {
                if std::mem::replace(&mut walked[*row], true) {
                    continue;
                }
                let columns = &to[first[*row]..first[*row + 1]];
                next.extend(columns.iter().copied().filter(|at| !std::mem::replace(&mut seen[*at], true)));
            }
            next.sort_by_key(narrow);
            order.extend_from_slice(&next);
            read += 1;
        }
    }
    order.reverse();
    order
}

#[unsafe(no_mangle)]
pub extern "C" fn normal(
    first: Given<usize>,
    to: Given<usize>,
    value: Given<f64>,
    weight: Given<f64>,
    diagonal: Given<f64>,
    right: Given<f64>,
    wide: usize,
    mut out: Filled<f64>,
) -> bool {
    let many = diagonal.len();
    let order = order_of_shared_rows(&first, &to, many);
    let mut place = vec![0; many];
    order.iter().enumerate().for_each(|(i, at)| place[*at] = i);
    let mut reach: Vec<usize> = (0..many).collect();
    for own in first.array_windows::<2>() {
        let columns = &to[own[0]..own[1]];
        let least = columns.iter().map(|at| place[*at]).min().unwrap_or(0);
        columns.iter().for_each(|at| reach[place[*at]] = reach[place[*at]].min(least));
    }
    let mut held = Rows::empty(reach);
    let (mut entries, mut spread) = (Vec::new(), Vec::new());
    for (own, weight) in first.array_windows::<2>().zip(weight.iter()) {
        entries.clear();
        entries.extend(to[own[0]..own[1]].iter().zip(&value[own[0]..own[1]]).map(|(at, value)| (place[*at], *value)));
        let Some(low) = entries.iter().map(|(at, _)| *at).min() else { continue };
        let high = entries.iter().map(|(at, _)| *at).max().unwrap_or(low);
        spread.clear();
        spread.resize(high - low + 1, 0.0);
        entries.iter().for_each(|(at, value)| spread[at - low] += value);
        for (row, value) in (low..).zip(&spread).filter(|(_, value)| **value != 0.0) {
            let into = &mut held.values[held.begin[row] + low - held.first[row]..held.begin[row + 1]];
            add(into, weight * value, &spread[..row - low + 1]);
        }
    }
    for (at, i) in place.iter().enumerate() {
        held.values[held.begin[i + 1] - 1] += diagonal[at];
    }
    held.answered(&order, &right, wide, &mut out)
}
