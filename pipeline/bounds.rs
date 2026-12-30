mod handed;

use handed::{Filled, Given, higher, lower};
use std::array::from_fn;

type Point = [f64; 3];

#[derive(Clone, Copy)]
struct Bounds {
    low: Point,
    high: Point,
}

const EMPTY: Bounds = Bounds { low: [f64::INFINITY; 3], high: [f64::NEG_INFINITY; 3] };

impl Bounds {
    #[inline(always)]
    fn meets(self, other: Self) -> bool {
        (0..3).all(|i| self.low[i] <= other.high[i] && self.high[i] >= other.low[i])
    }

    fn extend(&mut self, by: Self) {
        for i in 0..3 {
            self.low[i] = lower(by.low[i], self.low[i]);
            self.high[i] = higher(by.high[i], self.high[i]);
        }
    }
}

struct Grid {
    origin: Point,
    cell: f64,
    shape: [usize; 3],
    count: usize,
}

impl Grid {
    fn new(bounds: Bounds, mut cell: f64, limit: usize) -> Option<Self> {
        if cell <= 0.0 || !cell.is_finite() {
            return None;
        }
        let origin = bounds.low;
        'grow: loop {
            let mut shape = [0; 3];
            let mut count = 1;
            for i in 0..3 {
                let span = (bounds.high[i] - origin[i]) / cell;
                if !span.is_finite() || span < 0.0 {
                    return None;
                }
                if span >= (limit / count) as f64 {
                    cell *= 1.25;
                    continue 'grow;
                }
                shape[i] = span as usize + 1;
                count *= shape[i];
            }
            return Some(Self { origin, cell, shape, count });
        }
    }

    #[inline(always)]
    fn visit(&self, bounds: Bounds, mut act: impl FnMut(usize, usize) -> bool) -> bool {
        let start: [usize; 3] = from_fn(|i| ((bounds.low[i] - self.origin[i]) / self.cell) as usize);
        let end: [usize; 3] =
            from_fn(|i| self.shape[i].min((((bounds.high[i] - self.origin[i]) / self.cell).floor() + 1.0) as usize));
        for i in start[0]..end[0] {
            for j in start[1]..end[1] {
                let row = (i * self.shape[1] + j) * self.shape[2];
                let beyond = usize::from(i > start[0]) | (usize::from(j > start[1]) << 1);
                for k in start[2]..end[2] {
                    if act(row + k, beyond | (usize::from(k > start[2]) << 2)) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn boxes(
    low: Given<[f64; 3]>,
    high: Given<[f64; 3]>,
    of: Given<usize>,
    arity: usize,
    mut lowest: Filled<[f64; 3]>,
    mut highest: Filled<[f64; 3]>,
) {
    for (n, item) in of.chunks_exact(arity).enumerate() {
        let first = item[0];
        let mut b = Bounds { low: low[first], high: high[first] };
        for &i in &item[1..] {
            b.extend(Bounds { low: low[i], high: high[i] })
        }
        lowest[n] = b.low;
        highest[n] = b.high;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn beside_boxes(
    low: Given<[f64; 3]>,
    high: Given<[f64; 3]>,
    cell: f64,
    lowest: Given<[f64; 3]>,
    highest: Given<[f64; 3]>,
    mut flag: Filled<i64>,
) -> i64 {
    if low.is_empty() {
        flag.fill(0);
        return 0;
    }
    let mut bounds = EMPTY;
    for i in 0..low.len() {
        bounds.extend(Bounds { low: low[i], high: high[i] })
    }
    let Some(grid) = Grid::new(bounds, cell, 4 * low.len() + 4 * lowest.len() + 4096) else { return -1 };
    let mut on = vec![false; grid.count];
    for i in 0..low.len() {
        grid.visit(Bounds { low: low[i], high: high[i] }, |k, _| {
            on[k] = true;
            false
        });
    }
    let mut found = 0;
    for i in 0..lowest.len() {
        let b = Bounds { low: lowest[i], high: highest[i] };
        flag[i] = i64::from(grid.visit(b, |k, _| on[k]));
        found += flag[i];
    }
    found
}

struct Pieces<'a> {
    low: &'a [Point],
    high: &'a [Point],
    of: &'a [usize],
    arity: usize,
    rigid: &'a [i64],
}

impl Pieces<'_> {
    #[inline(always)]
    fn bounds(&self, i: usize) -> Bounds {
        Bounds { low: self.low[i], high: self.high[i] }
    }

    #[inline(always)]
    fn nodes(&self, i: usize) -> &[usize] {
        &self.of[self.arity * i..][..self.arity]
    }

    #[inline(always)]
    fn held(&self, i: usize) -> bool {
        self.rigid[self.of[self.arity * i]] != 0
    }

    fn soft(&self) -> Bounds {
        let mut b = EMPTY;
        for i in 0..self.low.len() {
            if !self.held(i) {
                b.extend(self.bounds(i))
            }
        }
        b
    }
}

struct Ties<'a> {
    body: &'a [i64],
    tied: &'a [[i64; 8]],
    mask: Vec<u128>,
}

impl Ties<'_> {
    #[inline(always)]
    fn joined(&self, a: &[usize], b: &[usize]) -> bool {
        let (one, two) = (self.body[a[0]], self.body[b[0]]);
        if one == two && a.iter().any(|i| b.contains(i)) {
            return true;
        }
        if ((one | two) as u64) < 128 {
            let at = |nodes: &[usize]| nodes.iter().fold(0, |mask, &i| mask | self.mask[i]);
            ((at(a) >> two) | (at(b) >> one)) & 1 != 0
        } else {
            a.iter().any(|&i| self.tied[i].contains(&two)) || b.iter().any(|&i| self.tied[i].contains(&one))
        }
    }
}
struct Buckets {
    grid: Grid,
    bounds: Bounds,
    start: Vec<[usize; 2]>,
    items: Vec<usize>,
}

impl Buckets {
    fn build(a: &Pieces, b: &Pieces, soft: Bounds, cell: f64) -> Result<Option<Self>, ()> {
        let mut bounds = EMPTY;
        let mut used = Vec::new();
        for i in 0..b.low.len() {
            let at = b.bounds(i);
            let held = b.held(i);
            if !held || soft.meets(at) {
                bounds.extend(at);
                used.push((i, held));
            }
        }
        if used.is_empty() {
            return Ok(None);
        }
        let grid = Grid::new(bounds, cell, 4 * used.len() + 4096).ok_or(())?;
        let mut occupied = vec![false; grid.count];
        for i in 0..a.low.len() {
            if !a.held(i) {
                grid.visit(a.bounds(i), |k, _| {
                    occupied[k] = true;
                    false
                });
            }
        }
        let mut start = vec![[0, 0]; grid.count + 1];
        for &(i, held) in &used {
            grid.visit(b.bounds(i), |k, _| {
                if !held || occupied[k] {
                    start[k][held as usize] += 1
                }
                false
            });
        }
        let mut count = 0;
        for pair in &mut start {
            for n in pair {
                let next = count + *n;
                *n = count;
                count = next;
            }
        }
        let mut items = Vec::new();
        items.try_reserve_exact(count).map_err(|_| ())?;
        items.resize(count, 0);
        let mut pos = start.clone();
        for (i, held) in used {
            grid.visit(b.bounds(i), |k, beyond| {
                if !held || occupied[k] {
                    let p = &mut pos[k][held as usize];
                    items[*p] = (i << 3) | beyond;
                    *p += 1;
                }
                false
            });
        }
        Ok(Some(Self { grid, bounds, start, items }))
    }

    fn search(&self, a: &Pieces, b: &Pieces, soft: Bounds, same: bool, ties: &Ties, out: &mut [[usize; 2]]) -> usize {
        let mut count = 0;
        for n in 0..a.low.len() {
            let held = a.held(n);
            if same && held {
                continue;
            }
            let at = a.bounds(n);
            if !at.meets(if held { soft } else { self.bounds }) {
                continue;
            }
            let one = a.nodes(n);
            let before = count;
            self.grid.visit(at, |k, beyond| {
                let [start, mid] = self.start[k];
                let end = if held { mid } else { self.start[k + 1][0] };
                for h in start..end {
                    let item = self.items[h];
                    if item & beyond != 0 {
                        continue;
                    }
                    let m = item >> 3;
                    if same && h < mid && m <= n {
                        continue;
                    }
                    if !at.meets(b.bounds(m)) || ties.joined(one, b.nodes(m)) {
                        continue;
                    }
                    if count < out.len() {
                        out[count] = if same && m < n { [m, n] } else { [n, m] };
                    }
                    count += 1;
                }
                false
            });
            if !same && count <= out.len() {
                out[before..count].sort_unstable_by_key(|item| item[1]);
            }
        }
        if same && count <= out.len() {
            ordered(&mut out[..count], a.low.len())
        }
        count
    }
}

fn ordered(items: &mut [[usize; 2]], many: usize) {
    let mut end = vec![0; many];
    for &[a, _] in items.iter() {
        end[a] += 1
    }
    let mut start = 0;
    for n in &mut end {
        let next = start + *n;
        *n = start;
        start = next;
    }
    let mut at = vec![0; items.len()];
    for &[a, b] in items.iter() {
        at[end[a]] = b;
        end[a] += 1;
    }
    start = 0;
    for (n, next) in end.into_iter().enumerate() {
        if next > start {
            at[start..next].sort_unstable();
            for i in start..next {
                items[i] = [n, at[i]]
            }
            start = next;
        }
    }
}

fn diameter(low: &[Point], high: &[Point]) -> f64 {
    let mut spans: Vec<_> =
        low.iter().zip(high).map(|(a, b)| (b[0] - a[0]).max(b[1] - a[1]).max(b[2] - a[2])).collect();
    let n = spans.len();
    let (left, mid, _) = spans.select_nth_unstable_by(n / 2, f64::total_cmp);
    let median = if n % 2 == 0 { (*mid + left.iter().copied().fold(f64::NEG_INFINITY, f64::max)) * 0.5 } else { *mid };
    (1.5 * median).max(1e-9)
}

#[unsafe(no_mangle)]
pub extern "C" fn overlaps(
    low: Given<[f64; 3]>,
    high: Given<[f64; 3]>,
    a: Given<usize>,
    na: usize,
    lowest: Given<[f64; 3]>,
    highest: Given<[f64; 3]>,
    b: Given<usize>,
    nb: usize,
    same: bool,
    body: Given<i64>,
    rigid: Given<i64>,
    tied: Given<[i64; 8]>,
    mut out: Filled<[usize; 2]>,
) -> i64 {
    if low.is_empty() || lowest.is_empty() {
        return 0;
    }
    let a = Pieces { low: &low, high: &high, of: &a, arity: na, rigid: &rigid };
    let b = Pieces { low: &lowest, high: &highest, of: &b, arity: nb, rigid: &rigid };
    let cell = diameter(&lowest, &highest);
    let first = a.soft();
    let second = if same { first } else { b.soft() };
    let buckets = match Buckets::build(&a, &b, first, cell) {
        Ok(Some(v)) => v,
        Ok(None) => return 0,
        Err(()) => return -1,
    };
    let mask = tied
        .iter()
        .map(|row| {
            let mut bits = 0_u128;
            for &i in row {
                if (i as u64) < 128 {
                    bits |= 1_u128 << i
                }
            }
            bits
        })
        .collect();
    let ties = Ties { body: &body, tied: &tied, mask };
    buckets.search(&a, &b, second, same, &ties, &mut out) as i64
}
