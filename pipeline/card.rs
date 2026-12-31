mod handed;

use handed::{Filled, Given, higher};
use std::collections::BTreeMap;
use std::ops::Range;

const NONE: usize = usize::MAX;
const SIDE: usize = 16;
const SHEET: usize = 16;
const OFTEN: f64 = 0.02;
const SMALL: f64 = 0.05;
const NOTHING: f64 = 1e-4;
const SCALE: f64 = 0.25;

type Row = Vec<(usize, f64)>;

fn root(up: &mut [usize], mut a: usize) -> usize {
    while up[a] != a {
        up[a] = up[up[a]];
        a = up[a]
    }
    a
}

fn less(row: &mut [f64], by: &[f64], at: usize) {
    let times = row[at];
    if times != 0.0 {
        for (value, own) in row.iter_mut().zip(by) {
            *value -= times * own
        }
        row[at] = 0.0
    }
}

fn solved_for_the_held(rows: &[&Row], own: &mut [Option<Row>]) {
    let mut ids: Vec<usize> = rows.iter().flat_map(|row| row.iter().map(|e| e.0)).collect();
    ids.sort_unstable();
    ids.dedup();
    let count = ids.len();
    let mut left: Vec<Vec<f64>> = vec![vec![0.0; count + rows.len()]; rows.len()];
    for (a, row) in rows.iter().enumerate() {
        for &(node, weight) in *row {
            left[a][ids.binary_search(&node).unwrap()] = weight
        }
        left[a][count + a] = 1.0
    }
    let before = left.clone();
    let uses = |b: usize| before.iter().filter(|row| row[b] != 0.0).count() as f64;
    let worth: Vec<f64> = (0..count).map(|b| 1.0 / (1.0 + OFTEN * (uses(b) - 1.0))).collect();
    let mut found: Vec<(usize, usize, Vec<f64>)> = Vec::new();
    for _ in 0..rows.len().min(count) {
        let (mut most, mut at) = (0.0, (0, 0));
        for (a, row) in left.iter().enumerate() {
            for b in 0..count {
                if row[b].abs() * worth[b] > most {
                    (most, at) = (row[b].abs() * worth[b], (a, b))
                }
            }
        }
        let (a, b) = at;
        if most == 0.0 || left[a][b].abs() < SMALL {
            break;
        }
        let mut pivot = std::mem::replace(&mut left[a], vec![0.0; count + rows.len()]);
        let over = 1.0 / pivot[b];
        pivot.iter_mut().for_each(|value| *value *= over);
        left.iter_mut().for_each(|row| less(row, &pivot, b));
        found.iter_mut().for_each(|(_, _, row)| less(row, &pivot, b));
        found.push((a, b, pivot))
    }
    for (_, b, row) in &found {
        let held = found.iter().map(|&(a, c, _)| (ids[c], row[count + a] * higher(before[a][c].abs(), SCALE)));
        let rest = (0..count).filter(|k| found.iter().all(|f| f.1 != *k)).map(|k| (ids[k], -row[k]));
        own[ids[*b]] = Some(held.chain(rest).filter(|e| e.1.abs() > NOTHING).collect())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn turned(
    nodes: Given<[i64; 4]>,
    share: Given<[f64; 4]>,
    free: Given<bool>,
    mut first: Filled<i64>,
    mut to: Filled<i64>,
    mut much: Filled<f64>,
) -> i64 {
    let mut up: Vec<usize> = (0..free.len()).collect();
    let mut rows: Vec<Row> = Vec::with_capacity(nodes.len());
    for (nodes, share) in nodes.iter().zip(share.iter()) {
        let mut row = BTreeMap::new();
        for (&v, &s) in nodes.iter().zip(share).filter(|&(&v, &s)| v >= 0 && s != 0.0 && free[v as usize]) {
            *row.entry(v as usize).or_insert(0.0) += s
        }
        let row: Row = row.into_iter().collect();
        for pair in row.windows(2) {
            let (a, b) = (root(&mut up, pair[0].0), root(&mut up, pair[1].0));
            up[a.max(b)] = a.min(b)
        }
        rows.push(row)
    }
    let mut groups: BTreeMap<usize, Vec<&Row>> = BTreeMap::new();
    for row in rows.iter().filter(|row| !row.is_empty()) {
        groups.entry(root(&mut up, row[0].0)).or_default().push(row)
    }
    let mut own: Vec<Option<Row>> = vec![None; free.len()];
    groups.values().for_each(|rows| solved_for_the_held(rows, &mut own));
    let mut at = 0;
    for v in 0..free.len() {
        first[v] = at as i64;
        if free[v] {
            for (node, weight) in own[v].take().unwrap_or_else(|| vec![(v, 1.0)]) {
                if at < to.len() {
                    (to[at], much[at]) = (node as i64, weight)
                }
                at += 1
            }
        }
    }
    first[free.len()] = at as i64;
    at as i64
}

struct Front<'a> {
    own: Range<usize>,
    beyond: &'a [usize],
    kids: Range<usize>,
    pivots: usize,
    tiles: usize,
    lower: usize,
    inverse: usize,
    under: usize,
    vector: usize,
    wave: usize,
    level: usize,
    rank: usize,
}

impl Front<'_> {
    fn tile(&self, i: usize, j: usize) -> usize {
        self.lower + j * self.tiles - j * (j + 1) / 2 + i
    }

    fn places(&self) -> impl FnMut(usize) -> usize {
        let (mut q, start, end, beyond) = (0, self.own.start, self.own.end, self.beyond);
        let after = self.pivots * SIDE;
        move |node| {
            if node < end {
                return node - start;
            }
            while beyond[q] < node {
                q += 1
            }
            after + q
        }
    }

    fn sums(&self, chunk: usize, mut put: impl FnMut(usize, [usize; 5], usize)) {
        let (k, m, wave) = (self.pivots, self.tiles, self.wave);
        let mut sum = |kind: usize, i: usize, j: usize, terms: Range<usize>, last: usize| {
            let (mut at, mut bits) = (terms.start, 0);
            while at + chunk <= terms.end && wave + 2 * (at + chunk) < last {
                put(wave + 2 * (at + chunk), [kind, i, j, at, at + chunk], bits | 2);
                at += chunk;
                bits = 1
            }
            put(last, [kind, i, j, at, terms.end], bits)
        };
        for j in 0..k {
            for i in j..m {
                sum(usize::from(i > j), i, j, 0..j, wave + 2 * j + usize::from(i > j))
            }
            for i in j + 1..k {
                sum(3, i, j, j..i, wave + 2 * i + 1)
            }
            for i in k..m {
                sum(4, i, j, j..k, wave + 2 * k)
            }
        }
        for j in k..m {
            for i in j..m {
                sum(2, i, j, 0..k, wave + 2 * k)
            }
        }
    }

    fn ways(&self, chunk: usize, levels: usize, mut put: impl FnMut(usize, bool, usize, Range<usize>, usize, bool)) {
        for (up, level, tiles) in [(false, self.level, self.tiles), (true, levels + self.rank, self.pivots)] {
            for i in 0..tiles {
                let whole = if up { i..self.tiles } else { 0..(i + 1).min(self.pivots) };
                let many = whole.len().div_ceil(chunk);
                for q in 0..many {
                    let from = whole.start + q * chunk;
                    let last = q + 1 == many;
                    let wave = 2 * level + usize::from(last && many > 1);
                    put(wave, up, i, from..whole.end.min(from + chunk), if last { many - 1 } else { q }, last)
                }
            }
        }
    }
}

fn fronts<'a>(
    first: &[usize],
    reach: &[usize],
    bound: &'a [usize],
    children: &[usize],
    child: &[usize],
) -> (Vec<Front<'a>>, usize, usize) {
    let (mut out, mut tiles, mut vector): (Vec<Front>, usize, usize) = (Vec::new(), 0, 0);
    for f in 0..first.len() - 1 {
        let (own, beyond) = (first[f]..first[f + 1], &bound[reach[f]..reach[f + 1]]);
        let (k, l) = (own.len().div_ceil(SIDE), beyond.len().div_ceil(SIDE));
        let kids = children[f]..children[f + 1];
        let wave = child[kids.clone()].iter().map(|&c| out[c].wave + 2 * out[c].pivots + 1).max().unwrap_or(0);
        let level = child[kids.clone()].iter().map(|&c| out[c].level + 1).max().unwrap_or(0);
        let lower = tiles;
        let inverse = lower + (k + l) * (k + l + 1) / 2;
        let under = inverse + k * k.saturating_sub(1) / 2;
        out.push(Front {
            own,
            beyond,
            kids,
            pivots: k,
            tiles: k + l,
            lower,
            inverse,
            under,
            vector,
            wave,
            level,
            rank: 0,
        });
        tiles = under + l * k;
        vector += l
    }
    for f in (0..out.len()).rev() {
        for &c in &child[out[f].kids.clone()] {
            out[c].rank = out[f].rank + 1
        }
    }
    (out, tiles, vector)
}

struct Paper(Vec<i32>);

impl Paper {
    fn add(&mut self, numbers: impl IntoIterator<Item = usize>) -> usize {
        let at = self.0.len();
        self.0.extend(numbers.into_iter().map(|n| n as i32));
        at
    }

    fn sheets(&mut self, waves: usize, write: impl Fn(&mut dyn FnMut(usize, &[&[usize]]))) -> [usize; 3] {
        let mut next = vec![0; waves + 1];
        write(&mut |wave, _| next[wave + 1] += 1);
        for wave in 0..waves {
            next[wave + 1] += next[wave]
        }
        let (many, starts) = (next[waves], self.add(next.iter().copied()));
        let at = self.0.len().next_multiple_of(SHEET);
        self.0.resize(at + SHEET * many, 0);
        write(&mut |wave, parts| {
            let sheet = &mut self.0[at + SHEET * next[wave]..][..SHEET];
            next[wave] += 1;
            for (to, &from) in sheet.iter_mut().zip(parts.iter().copied().flatten()) {
                *to = from as i32
            }
        });
        [many, at, starts]
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn laid_out(
    first: Given<usize>,
    reach: Given<usize>,
    bound: Given<usize>,
    children: Given<usize>,
    child: Given<usize>,
    start: Given<usize>,
    rows: Given<usize>,
    chunks: &[usize; 3],
    mut counts: Filled<usize>,
    mut numbers: Filled<i32>,
    mut place: Filled<i32>,
) -> i64 {
    let (all, tiles, vector) = fronts(&first, &reach, &bound, &children, &child);
    let mut paper = Paper(Vec::with_capacity(numbers.len()));
    let mut map = vec![0; child.len()];
    let mut later = vec![0; all.len()];
    for (f, front) in all.iter().enumerate() {
        later[f] = paper.add(front.beyond.iter().copied());
        for c in front.kids.clone() {
            map[c] = paper.0.len();
            paper.0.resize(map[c] + front.tiles * SIDE, -1);
            let mut place = front.places();
            for (i, &node) in all[child[c]].beyond.iter().enumerate() {
                paper.0[map[c] + place(node)] = i as i32
            }
        }
    }
    let (mut mask, mut many) = (vec![[0_u32; 8]; tiles], vec![0_usize; tiles + 1]);
    let mut code = vec![(0, 0); rows.len()];
    for front in &all {
        for c in front.own.clone() {
            let (mut place, column) = (front.places(), c - front.own.start);
            for index in start[c]..start[c + 1] {
                let row = place(rows[index]);
                let (tile, bit) = (front.tile(row / SIDE, column / SIDE), row % SIDE * SIDE + column % SIDE);
                mask[tile][bit / 32] |= 1 << (bit % 32);
                many[tile + 1] += 1;
                code[index] = (tile, bit)
            }
        }
    }
    for t in 0..tiles {
        many[t + 1] += many[t]
    }
    let before = |tile: usize, bit: usize| {
        let whole: u32 = mask[tile][..bit / 32].iter().map(|word| word.count_ones()).sum();
        many[tile] + (whole + (mask[tile][bit / 32] & ((1 << (bit % 32)) - 1)).count_ones()) as usize
    };
    for (to, &(tile, bit)) in place.iter_mut().zip(&code) {
        *to = before(tile, bit) as i32
    }
    let mut entry = vec![NONE; tiles];
    for t in (0..tiles).filter(|&t| many[t + 1] > many[t]) {
        entry[t] = paper.add(mask[t].iter().map(|&word| word as usize));
        paper.add((0..8).map(|word| before(t, 32 * word)));
    }
    paper.0.resize(paper.0.len().next_multiple_of(4), 0);
    let mut gifts = vec![[0; 2]; tiles];
    for front in &all {
        let holds = |c: usize, i: usize| paper.0[map[c] + i * SIDE..][..SIDE].iter().any(|&v| v >= 0);
        let held: Vec<(usize, Vec<bool>)> =
            front.kids.clone().map(|c| (c, (0..front.tiles).map(|i| holds(c, i)).collect())).collect();
        for j in 0..front.tiles {
            for i in j..front.tiles {
                let from = paper.0.len() / 4;
                for &(c, _) in held.iter().filter(|(_, held)| held[i] && held[j]) {
                    let kid = &all[child[c]];
                    paper.add([map[c] + i * SIDE, map[c] + j * SIDE, kid.lower, kid.pivots | kid.tiles << 16]);
                }
                gifts[front.tile(i, j)] = [from, paper.0.len() / 4]
            }
        }
    }
    let kids = paper.add(child.iter().zip(&map).flat_map(|(&c, &at)| [at, all[c].vector]));
    let depth = all.iter().map(|front| front.wave + 2 * front.pivots + 1).max().unwrap_or(0);
    let levels = all.iter().map(|front| front.level + 1).max().unwrap_or(0);
    let mut out = paper
        .sheets(depth, |put| {
            for front in &all {
                let (k, m) = (front.pivots, front.tiles);
                let home = [k, m, 3 * front.own.len() - 48 * (k - 1), front.lower, front.inverse, front.under];
                front.sums(chunks[0], |wave, [kind, i, j, from, end], bits| {
                    let fresh = kind <= 2 && bits & 1 == 0;
                    let tile = if fresh { front.tile(i, j) } else { 0 };
                    let (own, gifts) = if fresh { (entry[tile], gifts[tile]) } else { (NONE, [0; 2]) };
                    put(wave, &[&[kind, i, j], &home, &[from, end, bits, own], &gifts])
                })
            }
        })
        .to_vec();
    let mut pieces = 0;
    for &chunk in &chunks[1..] {
        let mut starts = vec![vector];
        for (f, front) in all.iter().enumerate() {
            starts.push(starts[f]);
            front.ways(chunk, levels, |_, _, _, _, _, last| starts[f + 1] += usize::from(!last))
        }
        out.extend(paper.sheets(4 * levels, |put| {
            for (f, front) in all.iter().enumerate() {
                let mut piece = starts[f];
                let home = [front.pivots | front.tiles << 16, front.lower, front.inverse, front.under];
                let own = [front.own.start, front.own.len(), front.beyond.len(), front.vector, later[f]];
                let kids = [kids + 2 * front.kids.start, kids + 2 * front.kids.end];
                front.ways(chunk, levels, |wave, up, i, terms, before, last| {
                    let bits = usize::from(up) | if last { before << 8 } else { 2 };
                    let at = if last { piece - before } else { piece };
                    piece += usize::from(!last);
                    put(wave, &[&[bits, i, at], &home, &own, &kids, &[terms.start, terms.end]])
                })
            }
        }));
        pieces = pieces.max(starts[all.len()])
    }
    out.extend([tiles, pieces]);
    counts.copy_from_slice(&out);
    if paper.0.len() <= numbers.len() {
        numbers[..paper.0.len()].copy_from_slice(&paper.0)
    }
    paper.0.len() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn rowwise(
    start: Given<usize>,
    rows: Given<usize>,
    mut first: Filled<i32>,
    mut column: Filled<i32>,
    mut at: Filled<i32>,
) {
    let mut next = vec![0; start.len()];
    let below = |c: usize| (start[c]..start[c + 1]).filter(move |&e| rows[e] != c);
    for c in 0..start.len() - 1 {
        below(c).for_each(|e| next[rows[e] + 1] += 1)
    }
    for row in 1..next.len() {
        next[row] += next[row - 1]
    }
    for (to, &from) in first.iter_mut().zip(&next) {
        *to = from
    }
    for c in 0..start.len() - 1 {
        for e in below(c) {
            let to = &mut next[rows[e]];
            (column[*to as usize], at[*to as usize]) = (c as i32, e as i32);
            *to += 1
        }
    }
}
