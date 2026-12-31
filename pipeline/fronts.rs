mod handed;

use handed::{Filled, Given};

const NONE: usize = usize::MAX;

#[unsafe(no_mangle)]
pub extern "C" fn beside(
    first: Given<usize>,
    member: Given<i64>,
    low: bool,
    mut begin: Filled<usize>,
    mut out: Filled<usize>,
) -> i64 {
    let count = begin.len() - 1;
    let mut of = vec![0; count + 1];
    let mut own = vec![0; member.len()];
    let mut mark = vec![NONE; count];
    for &m in member.iter() {
        if m >= 0 {
            of[m as usize + 1] += 1
        }
    }
    for i in 0..count {
        of[i + 1] += of[i]
    }
    for (s, at) in first.windows(2).enumerate() {
        for &m in &member[at[0]..at[1]] {
            if m >= 0 {
                let pos = &mut of[m as usize];
                own[*pos] = s;
                *pos += 1;
            }
        }
    }
    of.copy_within(0..count, 1);
    of[0] = 0;
    begin.fill(0);
    for pass in 0..2 {
        mark.fill(NONE);
        for i in 0..count {
            let mut add = |j: usize| {
                if pass == 0 {
                    begin[j + 1] += 1
                } else {
                    out[begin[j]] = i;
                    begin[j] += 1;
                }
            };
            mark[i] = i;
            add(i);
            for &s in &own[of[i]..of[i + 1]] {
                for &m in &member[first[s]..first[s + 1]] {
                    if m < 0 {
                        continue;
                    }
                    let j = m as usize;
                    if mark[j] == i {
                        continue;
                    }
                    mark[j] = i;
                    if !low || i >= j {
                        add(j)
                    }
                }
            }
        }
        if pass == 0 {
            for i in 0..count {
                begin[i + 1] += begin[i]
            }
            if begin[count] > out.len() {
                return begin[count] as i64;
            }
        }
    }
    begin.copy_within(0..count, 1);
    begin[0] = 0;
    begin[count] as i64
}

fn work(pivots: usize, beyond: usize) -> f64 {
    let (a, b) = (pivots as f64, beyond as f64);
    27.0 * (a * a * a / 3.0 + a * a * b + a * b * b)
}

struct Degrees {
    head: Vec<usize>,
    last: Vec<usize>,
    next: Vec<usize>,
    least: usize,
}

impl Degrees {
    fn new(n: usize) -> Self {
        Self { head: vec![NONE; n + 1], last: vec![NONE; n], next: vec![NONE; n], least: 0 }
    }

    fn put(&mut self, i: usize, d: usize) {
        let next = self.head[d];
        self.next[i] = next;
        self.last[i] = NONE;
        if next != NONE {
            self.last[next] = i
        }
        self.head[d] = i;
        self.least = self.least.min(d);
    }

    fn take(&mut self, i: usize, d: usize) {
        let (last, next) = (self.last[i], self.next[i]);
        if last != NONE {
            self.next[last] = next
        } else {
            self.head[d] = next
        }
        if next != NONE {
            self.last[next] = last
        }
    }

    fn pop(&mut self) -> usize {
        while self.head[self.least] == NONE {
            self.least += 1
        }
        let p = self.head[self.least];
        self.take(p, self.least);
        p
    }
}

struct Groups {
    next: Vec<usize>,
    tail: Vec<usize>,
}

impl Groups {
    fn join(&mut self, i: usize, j: usize) {
        self.next[self.tail[i]] = j;
        self.tail[i] = self.tail[j];
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ordered(
    begin: Given<usize>,
    beside: Given<usize>,
    over: f64,
    mut order: Filled<usize>,
    mut first: Filled<usize>,
) -> i64 {
    let n = order.len();
    let mut degrees = Degrees::new(n);
    let mut groups = Groups { next: vec![NONE; n], tail: (0..n).collect() };
    let mut list = Vec::with_capacity(beside.len() + 1);
    let mut at = vec![0; n];
    let mut len = vec![0; n];
    let mut elements = vec![0; n];
    let mut degree = vec![0; n];
    let mut width = vec![1_i64; n];
    let mut weight = vec![0_i64; n];
    let mut size = vec![0; n];
    let mut from = vec![0; n];
    let mut count = vec![0; n];
    let mut into = vec![NONE; n];
    let mut hash = vec![0; n];
    let mut head = vec![NONE; n];
    let mut next = vec![NONE; n];
    let mut seen = vec![0; n];
    let mut sequence = Vec::with_capacity(n);
    let mut own = vec![0; n];
    let mut sets = Vec::with_capacity(4 * beside.len() + n + 64);
    let (mut done, mut mark, mut tag) = (0, 2_i64, 1);
    for i in 0..n {
        at[i] = list.len();
        for &j in &beside[begin[i]..begin[i + 1]] {
            if j != i {
                list.push(j)
            }
        }
        len[i] = list.len() - at[i];
        degree[i] = len[i];
        degrees.put(i, degree[i]);
    }
    list.push(0);
    while done < n {
        let p = degrees.pop();
        let start = sets.len();
        let (mut its, mut joined) = (width[p], 0);
        width[p] = -its;
        for k in at[p]..at[p] + len[p] {
            let element = k < at[p] + elements[p];
            let q = list[k];
            if element && weight[q] == 0 {
                continue;
            }
            for m in 0..if element { count[q] } else { 1 } {
                let i = if element { sets[from[q] + m] } else { q };
                if width[i] <= 0 {
                    continue;
                }
                joined += width[i];
                width[i] = -width[i];
                sets.push(i);
                degrees.take(i, degree[i]);
            }
            if element {
                weight[q] = 0;
                into[q] = p;
            }
        }
        for &i in &sets[start..] {
            for &e in &list[at[i]..at[i] + elements[i]] {
                if weight[e] != 0 {
                    if weight[e] < mark {
                        weight[e] = size[e] as i64 + mark
                    }
                    weight[e] += width[i];
                }
            }
        }
        for &i in &sets[start..] {
            let a = at[i];
            let (mut to, mut d, mut h) = (a, 0, p);
            for k in a..a + elements[i] {
                let e = list[k];
                if weight[e] == 0 {
                    continue;
                }
                if weight[e] > mark {
                    d += (weight[e] - mark) as usize;
                    h += e;
                    list[to] = e;
                    to += 1;
                } else {
                    weight[e] = 0;
                    into[e] = p;
                }
            }
            let middle = to;
            for k in a + elements[i]..a + len[i] {
                let j = list[k];
                if width[j] > 0 {
                    d += width[j] as usize;
                    h += j;
                    list[to] = j;
                    to += 1;
                }
            }
            if d == 0 {
                its -= width[i];
                joined += width[i];
                width[i] = 0;
                groups.join(p, i);
                continue;
            }
            list[to] = list[middle];
            list[middle] = list[a];
            list[a] = p;
            elements[i] = middle - a + 1;
            len[i] = to - a + 1;
            degree[i] = d.min(degree[i]);
            hash[i] = h % n;
            next[i] = head[hash[i]];
            head[hash[i]] = i;
        }
        mark += n as i64 + 1;
        for &i in &sets[start..] {
            if width[i] == 0 {
                continue;
            }
            let mut i = std::mem::replace(&mut head[hash[i]], NONE);
            while i != NONE && next[i] != NONE {
                for &j in &list[at[i] + 1..at[i] + len[i]] {
                    seen[j] = tag
                }
                let mut before = i;
                while next[before] != NONE {
                    let j = next[before];
                    if len[j] == len[i]
                        && elements[j] == elements[i]
                        && list[at[j] + 1..at[j] + len[j]].iter().all(|&k| seen[k] == tag)
                    {
                        width[i] += width[j];
                        width[j] = 0;
                        groups.join(i, j);
                        next[before] = next[j];
                    } else {
                        before = j
                    }
                }
                i = next[i];
                tag += 1;
            }
        }
        done += its as usize;
        let mut kept = start;
        for q in start..sets.len() {
            let i = sets[q];
            if width[i] == 0 {
                continue;
            }
            width[i] = -width[i];
            let d = (degree[i] + joined as usize).min(n - done) - width[i] as usize;
            degree[i] = d;
            degrees.put(i, d);
            sets[kept] = i;
            kept += 1;
        }
        from[p] = start;
        count[p] = kept - start;
        sets.truncate(kept);
        size[p] = joined as usize;
        weight[p] = i64::from(kept > start);
        width[p] = 0;
        own[p] = its as usize;
        sequence.push(p);
    }
    for &p in &sequence {
        hash[p] = p
    }
    for &p in &sequence {
        let q = into[p];
        if q != NONE && work(own[p] + own[q], size[q]) <= work(own[p], size[p]) + work(own[q], size[q]) + over {
            own[q] += own[p];
            hash[p] = q;
        }
    }
    for &p in sequence.iter().rev() {
        hash[p] = hash[hash[p]]
    }
    let (mut fronts, mut filled) = (0, 0);
    for &p in &sequence {
        if hash[p] == p {
            first[fronts] = filled;
            fronts += 1;
            at[p] = filled;
            filled += own[p];
        }
    }
    first[fronts] = filled;
    for &p in &sequence {
        let mut i = p;
        while i != NONE {
            let pos = &mut at[hash[p]];
            order[*pos] = i;
            *pos += 1;
            i = groups.next[i];
        }
    }
    fronts as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn reaches(
    first: Given<usize>,
    start: Given<usize>,
    rows: Given<usize>,
    mut parent: Filled<i64>,
    mut reach: Filled<usize>,
    mut bound: Filled<usize>,
) -> i64 {
    let count = parent.len();
    let nodes = first[count];
    let mut mark = vec![NONE; nodes];
    let mut front = vec![0; nodes];
    let mut kid = vec![NONE; count];
    let mut next = vec![NONE; count];
    for s in 0..count {
        front[first[s]..first[s + 1]].fill(s)
    }
    let mut total = 0;
    reach[0] = 0;
    for s in 0..count {
        let end = first[s + 1];
        let (taken, free) = bound.split_at_mut(total);
        let mut added = 0;
        let mut add = |at: &[usize]| {
            for &i in at {
                if i < end || mark[i] == s {
                    continue;
                }
                if added == free.len() {
                    return false;
                }
                mark[i] = s;
                free[added] = i;
                added += 1;
            }
            true
        };
        if !add(&rows[start[first[s]]..start[end]]) {
            return -1;
        }
        let mut k = kid[s];
        while k != NONE {
            if !add(&taken[reach[k]..reach[k + 1]]) {
                return -1;
            }
            k = next[k];
        }
        total += added;
        free[..added].sort_unstable();
        reach[s + 1] = total;
        parent[s] = -1;
        if added != 0 {
            let p = front[free[0]];
            parent[s] = p as i64;
            next[s] = kid[p];
            kid[p] = s;
        }
    }
    total as i64
}

type Block = [[f64; 3]; 3];

struct Columns<'a> {
    start: &'a [usize],
    rows: &'a [usize],
    values: &'a mut [Block],
}

impl Columns<'_> {
    #[inline(always)]
    fn slot(&self, row: usize, column: usize) -> Option<usize> {
        let start = self.start[column];
        let rows = &self.rows[start..self.start[column + 1]];
        let index = rows.partition_point(|&value| value < row);
        if index < rows.len() && rows[index] == row { Some(start + index) } else { None }
    }

    fn cell_slots(&self, places: &[i64], slots: &mut [u32]) -> i64 {
        let mut first = vec![NONE; self.start.len() - 1];
        let mut next = vec![NONE; places.len()];
        for (p, &j) in places.iter().enumerate().rev() {
            if j >= 0 {
                next[p] = std::mem::replace(&mut first[j as usize], p);
            }
        }
        let mut count = vec![0; places.len() / 8];
        let mut saved = vec![NONE; first.len()];
        let mut lost = 0;
        for (j, mut p) in first.into_iter().enumerate() {
            if p == NONE {
                continue;
            }
            let span = self.start[j]..self.start[j + 1];
            for at in span.clone() {
                saved[self.rows[at]] = at;
            }
            while p != NONE {
                let c = p / 8;
                for (a, &row) in places[8 * c..][..8].iter().enumerate() {
                    if row < j as i64 {
                        continue;
                    }
                    let at = saved[row as usize];
                    if !span.contains(&at) {
                        lost += 1;
                        continue;
                    }
                    slots[64 * c + count[c]] = ((at << 6) | (a << 3) | (p & 7)) as u32;
                    count[c] += 1;
                }
                p = next[p];
            }
        }
        for (c, n) in count.iter().enumerate() {
            if *n < 64 {
                slots[64 * c + n] = u32::MAX;
            }
        }
        lost
    }

    fn cells(&mut self, matrices: &Matrices, places: &[i64], slots: &mut [u32], reuse: bool) -> i64 {
        if self.values.len() <= (u32::MAX as usize >> 6) {
            if !reuse {
                let lost = self.cell_slots(places, slots);
                if lost != 0 {
                    return lost;
                }
            }
            for (c, kept) in slots.chunks_exact(64).enumerate() {
                let base = 576 * c;
                for &entry in kept {
                    if entry == u32::MAX {
                        break;
                    }
                    let at = (entry >> 6) as usize;
                    let a = ((entry >> 3) & 7) as usize;
                    let b = (entry & 7) as usize;
                    matrices.add::<24>(&mut self.values[at], base + 72 * a + 3 * b, 1.0);
                }
            }
            return 0;
        }
        let mut lost = 0;
        for (c, nodes) in places.chunks_exact(8).enumerate() {
            for (b, &column) in nodes.iter().enumerate() {
                if column < 0 {
                    continue;
                }
                for (a, &row) in nodes.iter().enumerate() {
                    if row < column {
                        continue;
                    }
                    if let Some(at) = self.slot(row as usize, column as usize) {
                        matrices.add::<24>(&mut self.values[at], 576 * c + 72 * a + 3 * b, 1.0);
                    } else {
                        lost += 1;
                    }
                }
            }
        }
        lost
    }

    fn pairs<const WIDTH: usize>(
        &mut self,
        matrices: &Matrices,
        pairs: &[[usize; 4]],
        shares: &[f64],
        at: &[i64],
    ) -> i64 {
        let mut by = vec![0; self.start.len()];
        for &pair in pairs {
            for &id in &pair[..WIDTH] {
                for j in 4 * id..4 * id + 4 {
                    if at[j] >= 0 && shares[j] != 0.0 {
                        by[at[j] as usize + 1] += 1;
                    }
                }
            }
        }
        let mut count = 0;
        for i in &mut by {
            let next = count + *i;
            *i = count;
            count = next;
        }
        let mut list = vec![0; count];
        for (p, &pair) in pairs.iter().enumerate() {
            for (n, &id) in pair[..WIDTH].iter().enumerate() {
                for i in 0..4 {
                    let j = 4 * id + i;
                    if at[j] >= 0 && shares[j] != 0.0 {
                        let pos = &mut by[at[j] as usize + 1];
                        list[*pos] = 16 * p + 4 * n + i;
                        *pos += 1;
                    }
                }
            }
        }
        let mut lost = 0;
        let copies = |i: usize| if i == WIDTH - 1 { 5 - WIDTH as i64 } else { 1 };
        let mut saved = vec![NONE; self.start.len()];
        for (column, range) in by.windows(2).enumerate() {
            if range[1] == range[0] {
                continue;
            }
            let (start, end) = (self.start[column], self.start[column + 1]);
            for i in start..end {
                saved[self.rows[i]] = i;
            }
            for &code in &list[range[0]..range[1]] {
                let p = code / 16;
                let n = (code % 16) / 4;
                let w = shares[4 * pairs[p][n] + code % 4];
                for (m, &id) in pairs[p][..WIDTH].iter().enumerate() {
                    let entry = 144 * p + 36 * m + 3 * n;
                    for k in 4 * id..4 * id + 4 {
                        let row = at[k];
                        let both = w * shares[k];
                        if row < column as i64 || both == 0.0 {
                            continue;
                        }
                        let slot = saved[row as usize];
                        if slot < start || slot >= end {
                            lost += copies(n) * copies(m);
                        } else {
                            matrices.add::<12>(&mut self.values[slot], entry, both);
                        }
                    }
                }
            }
        }
        lost
    }
}

struct Matrices<'a> {
    soft: &'a [f64],
    exact: &'a [f64],
    mix: f64,
}

impl Matrices<'_> {
    fn padded(&self, pairs: &[[usize; 4]], n: usize) -> bool {
        pairs.iter().all(|p| p[n..].iter().all(|&k| k == p[n - 1]))
            && [self.soft, self.exact].iter().all(|a| {
                a.chunks_exact(144).all(|p| {
                    p[36 * n..].iter().all(|&v| v == 0.0)
                        && p[..36 * n].chunks_exact(12).all(|r| r[3 * n..].iter().all(|&v| v == 0.0))
                })
            })
    }

    #[inline(always)]
    fn add<const N: usize>(&self, to: &mut Block, start: usize, both: f64) {
        let k = &self.soft[start..][..2 * N + 3];
        if self.exact.is_empty() {
            for i in 0..3 {
                for j in 0..3 {
                    to[i][j] += both * k[N * i + j]
                }
            }
        } else {
            let e = &self.exact[start..][..2 * N + 3];
            for i in 0..3 {
                for j in 0..3 {
                    let m = N * i + j;
                    to[i][j] += both * (e[m] + self.mix * (k[m] - e[m]));
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gather(
    soft: Given<f64>,
    exact: Given<f64>,
    mix: f64,
    pairs: Given<[usize; 4]>,
    share: Given<f64>,
    at: Given<i64>,
    start: Given<usize>,
    rows: Given<usize>,
    mut values: Filled<[[f64; 3]; 3]>,
    mut slots: Filled<u32>,
    reuse: bool,
) -> i64 {
    let mut columns = Columns { start: &start, rows: &rows, values: &mut values };
    let matrices = Matrices { soft: &soft, exact: &exact, mix };
    if pairs.is_empty() {
        columns.cells(&matrices, &at, &mut slots, reuse)
    } else if matrices.padded(&pairs, 2) {
        columns.pairs::<2>(&matrices, &pairs, &share, &at)
    } else if matrices.padded(&pairs, 3) {
        columns.pairs::<3>(&matrices, &pairs, &share, &at)
    } else {
        columns.pairs::<4>(&matrices, &pairs, &share, &at)
    }
}

use std::cell::RefCell;

type Letter = *const u8;
#[cfg(wide_blas)]
type Count = i64;
#[cfg(not(wide_blas))]
type Count = i32;
type Int = *const Count;
type Read = *const f64;
type Write = *mut f64;
type Potrf = unsafe extern "C" fn(Letter, Int, Write, Int, *mut Count);
type Trsm = unsafe extern "C" fn(Letter, Letter, Letter, Letter, Int, Int, Read, Read, Int, Write, Int);
type Syrk = unsafe extern "C" fn(Letter, Letter, Int, Int, Read, Read, Int, Read, Write, Int);
type Gemm = unsafe extern "C" fn(Letter, Letter, Int, Int, Int, Read, Read, Int, Read, Int, Read, Write, Int);
type Trsv = unsafe extern "C" fn(Letter, Letter, Letter, Int, Read, Int, Write, Int);
type Gemv = unsafe extern "C" fn(Letter, Int, Int, Read, Read, Int, Read, Int, Read, Write, Int);

fn dim(n: usize) -> Count {
    n.try_into().expect("too many rows for BLAS")
}

#[derive(Default)]
struct Reserve {
    free: Vec<(Vec<f64>, usize)>,
    lent: usize,
    run: usize,
}

impl Reserve {
    fn take(&mut self, n: usize) -> Result<Vec<f64>, i64> {
        let fit = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, (v, _))| v.capacity() >= n && v.capacity() <= 2 * n + 4096)
            .min_by_key(|(_, (v, _))| v.capacity())
            .map(|(i, _)| i);
        let mut v = if let Some(i) = fit {
            self.free.swap_remove(i).0
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(n).map_err(|_| -1_i64)?;
            v
        };
        v.resize(n, 0.0);
        self.lent += 1;
        Ok(v)
    }

    fn give(&mut self, v: Vec<f64>) {
        self.lent -= 1;
        if self.free.len() < 8192 {
            self.free.push((v, self.run))
        }
    }

    fn finish(&mut self) {
        self.run += 1;
        self.free.retain(|(_, since)| self.run - since <= 32);
    }
}

thread_local! {
    static ROOM:RefCell<Reserve>=RefCell::new(Reserve::default());
}

#[unsafe(no_mangle)]
pub extern "C" fn lent() -> i64 {
    ROOM.with_borrow(|r| r.lent as i64)
}

#[unsafe(no_mangle)]
pub extern "C" fn spared() -> i64 {
    ROOM.with_borrow(|r| r.free.iter().map(|(v, _)| (8 * v.capacity()) as i64).sum())
}

struct Plan<'a> {
    first: &'a [usize],
    reach: &'a [usize],
    bound: &'a [usize],
    panel: &'a [usize],
}

impl Plan<'_> {
    fn beyond(&self, s: usize) -> &[usize] {
        &self.bound[self.reach[s]..self.reach[s + 1]]
    }
    fn pivots(&self, s: usize) -> usize {
        self.first[s + 1] - self.first[s]
    }
    fn range(&self, s: usize) -> std::ops::Range<usize> {
        self.panel[s]..self.panel[s + 1]
    }

    fn place(&self, s: usize, row: usize, k: &mut usize) -> usize {
        if row < self.first[s + 1] {
            return row - self.first[s];
        }
        let later = self.beyond(s);
        while later[*k] < row {
            *k += 1
        }
        self.pivots(s) + *k
    }
}

struct Mapping {
    place: Vec<usize>,
    end: Vec<usize>,
    inner: usize,
}

impl Mapping {
    fn new(plan: &Plan, s: usize, child: usize) -> Self {
        let mut k = 0;
        let place: Vec<_> = plan.beyond(child).iter().map(|&row| 3 * plan.place(s, row, &mut k)).collect();
        let size = place.len();
        let inner = place.partition_point(|&p| p < 3 * plan.pivots(s));
        let mut end = vec![0; size];
        for i in (0..size).rev() {
            end[i] = if i + 1 < size && i + 1 != inner && place[i + 1] == place[i] + 3 { end[i + 1] } else { i + 1 };
        }
        Self { place, end, inner }
    }

    fn add(&self, v: &[f64], out: &mut [f64], step: usize, skip: usize, columns: std::ops::Range<usize>) {
        let size = self.place.len();
        let pitch = 3 * size;
        for j in columns {
            let column = self.place[j];
            let base = &mut out[(column - skip) * (step + 1)..];
            let src = &v[3 * j * (pitch + 1)..];
            for b in 0..3 {
                for a in b..3 {
                    base[b * step + a] += src[b * pitch + a]
                }
            }
            let mut i = j + 1;
            while i < size {
                let length = 3 * (self.end[i] - i);
                let at = self.place[i] - column;
                let from = 3 * (i - j);
                for k in 0..3 {
                    let a = &mut base[at + k * step..][..length];
                    let b = &src[from + k * pitch..][..length];
                    for j in 0..length {
                        a[j] += b[j]
                    }
                }
                i = self.end[i];
            }
        }
    }
}

struct Factor {
    potrf: Potrf,
    trsm: Trsm,
    syrk: Syrk,
    gemm: Gemm,
}

impl Factor {
    fn diagonal(&self, p: &mut [f64], n1: usize, n2: usize, trunk: bool) -> bool {
        let tall = n1 + n2;
        assert_eq!(p.len(), n1 * tall);
        let ld = dim(tall);
        let block = if trunk { 128 } else { n1.max(1) };
        let tile = if trunk { 192 } else { tall.max(1) };
        for k in (0..n1).step_by(block) {
            let wide = block.min(n1 - k);
            let below = tall - k - wide;
            let w = dim(wide);
            let d = p[k * (tall + 1)..].as_mut_ptr();
            let mut info = 0;
            unsafe { (self.potrf)(&b'L', &w, d, &ld, &mut info) }
            if info != 0 {
                return false;
            }
            for offset in (0..below).step_by(tile) {
                let rows = dim(tile.min(below - offset));
                unsafe { (self.trsm)(&b'R', &b'L', &b'T', &b'N', &rows, &w, &1.0, d, &ld, d.add(wide + offset), &ld) }
            }
            let left = n1 - k - wide;
            for j in (0..left).step_by(block) {
                let columns = dim(block.min(left - j));
                for i in (0..below).step_by(tile) {
                    let rows = tile.min(below - i);
                    if i + rows <= j {
                        continue;
                    }
                    unsafe {
                        (self.gemm)(
                            &b'N',
                            &b'T',
                            &dim(rows),
                            &columns,
                            &w,
                            &-1.0,
                            d.add(wide + i),
                            &ld,
                            d.add(wide + j),
                            &ld,
                            &1.0,
                            d.add((wide + j) * tall + wide + i),
                            &ld,
                        )
                    }
                }
            }
        }
        true
    }

    fn update(&self, p: &[f64], u: &mut [f64], n1: usize, n2: usize, trunk: bool) {
        assert_eq!(p.len(), n1 * (n1 + n2));
        assert_eq!(u.len(), n2 * n2);
        let ld = dim(n1 + n2);
        let stride = dim(n2);
        let tile = if trunk { 192 } else { n2 };
        for i in (0..n2).step_by(tile) {
            let rows = dim(tile.min(n2 - i));
            let a = p[n1 + i..].as_ptr();
            for j in (0..=i).step_by(tile) {
                let to = u[j * n2 + i..].as_mut_ptr();
                if i == j {
                    unsafe { (self.syrk)(&b'L', &b'N', &rows, &dim(n1), &-1.0, a, &ld, &0.0, to, &stride) }
                } else {
                    let cols = dim(tile.min(n2 - j));
                    let b = p[n1 + j..].as_ptr();
                    unsafe {
                        (self.gemm)(&b'N', &b'T', &rows, &cols, &dim(n1), &-1.0, a, &ld, b, &ld, &0.0, to, &stride)
                    }
                }
            }
        }
    }
}

struct Assembly<'a> {
    plan: Plan<'a>,
    children: &'a [usize],
    child: &'a [usize],
    start: &'a [usize],
    rows: &'a [usize],
    values: &'a [Block],
    factor: Factor,
}

impl Assembly<'_> {
    fn blocks(&self, s: usize, p: &mut [f64], tall: usize) {
        let first = self.plan.first[s];
        p.fill(0.0);
        for c in 0..self.plan.pivots(s) {
            let mut k = 0;
            for index in self.start[first + c]..self.start[first + c + 1] {
                let at = 3 * self.plan.place(s, self.rows[index], &mut k);
                let block = self.values[index];
                for j in 0..3 {
                    let column = &mut p[(3 * c + j) * tall + at..][..3];
                    for i in 0..3 {
                        column[i] = block[i][j]
                    }
                }
            }
        }
    }

    fn one(
        &self,
        s: usize,
        trunk: bool,
        p: &mut [f64],
        updates: &mut [Option<Vec<f64>>],
        room: &mut Reserve,
    ) -> Result<(), i64> {
        let n1 = 3 * self.plan.pivots(s);
        let n2 = 3 * self.plan.beyond(s).len();
        let tall = n1 + n2;
        self.blocks(s, p, tall);
        let kids = &self.child[self.children[s]..self.children[s + 1]];
        let mut mappings = Vec::with_capacity(kids.len());
        for &c in kids {
            if let Some(v) = &updates[c] {
                let m = Mapping::new(&self.plan, s, c);
                m.add(v, p, tall, 0, 0..m.inner);
                mappings.push((c, m));
            }
        }
        if !self.factor.diagonal(p, n1, n2, trunk) {
            return Err(s as i64 + 1);
        }
        if n2 != 0 {
            let mut u = room.take(n2 * n2)?;
            self.factor.update(p, &mut u, n1, n2, trunk);
            updates[s] = Some(u);
        }
        for (c, m) in mappings {
            let v = updates[c].take().unwrap();
            if m.inner < m.place.len() {
                m.add(&v, updates[s].as_mut().unwrap(), n2, n1, m.inner..m.place.len())
            }
            room.give(v);
        }
        Ok(())
    }

    fn run(&self, order: &[usize], split: usize, lower: &mut [f64], room: &mut Reserve) -> i64 {
        let mut updates = vec![None; order.len()];
        let mut failed = 0;
        for (i, &s) in order.iter().enumerate() {
            let p = &mut lower[self.plan.range(s)];
            if let Err(code) = self.one(s, i >= split, p, &mut updates, room) {
                failed = code;
                break;
            }
        }
        for v in updates.into_iter().flatten() {
            room.give(v)
        }
        room.finish();
        failed
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn factorize(
    first: Given<usize>,
    reach: Given<usize>,
    bound: Given<usize>,
    children: Given<usize>,
    child: Given<usize>,
    panel: Given<usize>,
    start: Given<usize>,
    rows: Given<usize>,
    values: Given<[[f64; 3]; 3]>,
    mut lower: Filled<f64>,
    order: Given<usize>,
    split: usize,
    potrf: Potrf,
    trsm: Trsm,
    syrk: Syrk,
    gemm: Gemm,
) -> i64 {
    let a = Assembly {
        plan: Plan { first: &first, reach: &reach, bound: &bound, panel: &panel },
        children: &children,
        child: &child,
        start: &start,
        rows: &rows,
        values: &values,
        factor: Factor { potrf, trsm, syrk, gemm },
    };
    ROOM.with_borrow_mut(|r| a.run(&order, split, &mut lower, r))
}

const GROUPS: usize = 6;

struct Solver<'a> {
    plan: Plan<'a>,
    order: &'a [usize],
    branches: &'a [usize],
    compact: &'a [i64],
    inside: usize,
    lower: &'a [f64],
    sides: usize,
    span: usize,
    trsm: Trsm,
    gemm: Gemm,
    trsv: Trsv,
    gemv: Gemv,
}

struct Workspace<'a> {
    x: &'a mut [f64],
    held: &'a mut [f64],
    near: &'a mut [f64],
    which: Vec<usize>,
}

struct Group<'a> {
    values: &'a mut [f64],
    told: &'a mut [bool],
}

impl Solver<'_> {
    fn down(&self, s: usize, w: &mut Workspace, mut group: Option<&mut Group>) {
        let start = 3 * self.plan.first[s];
        let later = self.plan.beyond(s);
        let n1 = 3 * self.plan.pivots(s);
        let n2 = 3 * later.len();
        let tall = n1 + n2;
        let p = &self.lower[self.plan.range(s)];
        assert_eq!(p.len(), n1 * tall);
        let large = group.is_none() && n1 * tall * self.sides >= 200000;
        w.which.clear();
        for k in 0..self.sides {
            let from = &w.x[k * self.span + start..][..n1];
            if from.iter().any(|&v| v != 0.0) {
                w.near[w.which.len() * n1..][..n1].copy_from_slice(from);
                w.which.push(k);
            }
        }
        let m = w.which.len();
        if m == 0 {
            return;
        }
        let near = &mut w.near[..m * n1];
        let (cols, count, ld) = (dim(n1), dim(m), dim(tall));
        let single = m == 1 && !large;
        unsafe {
            if single {
                (self.trsv)(&b'L', &b'N', &b'N', &cols, p.as_ptr(), &ld, near.as_mut_ptr(), &1)
            } else {
                (self.trsm)(&b'L', &b'L', &b'N', &b'N', &cols, &count, &1.0, p.as_ptr(), &ld, near.as_mut_ptr(), &cols)
            }
        }
        for (i, &k) in w.which.iter().enumerate() {
            w.x[k * self.span + start..][..n1].copy_from_slice(&near[i * n1..][..n1])
        }
        if n2 == 0 {
            return;
        }
        let held = &mut w.held[..n2 * m];
        if single {
            unsafe {
                (self.gemv)(
                    &b'N',
                    &dim(n2),
                    &cols,
                    &1.0,
                    p[n1..].as_ptr(),
                    &ld,
                    near.as_ptr(),
                    &1,
                    &0.0,
                    held.as_mut_ptr(),
                    &1,
                )
            }
        } else {
            let tile = if large { 256 } else { n2 };
            for a in (0..n2).step_by(tile) {
                let rows = dim(tile.min(n2 - a));
                unsafe {
                    (self.gemm)(
                        &b'N',
                        &b'N',
                        &rows,
                        &count,
                        &cols,
                        &1.0,
                        p[n1 + a..].as_ptr(),
                        &ld,
                        near.as_ptr(),
                        &cols,
                        &0.0,
                        held[a..].as_mut_ptr(),
                        &dim(n2),
                    )
                }
            }
        }
        for (k, &side) in w.which.iter().enumerate() {
            let mut own = group.as_mut().map(|g| {
                let values = &mut g.values[side * self.inside..][..self.inside];
                if !g.told[side] {
                    values.fill(0.0);
                    g.told[side] = true
                }
                values
            });
            for (i, &node) in later.iter().enumerate() {
                let dest = match &mut own {
                    Some(v) if self.compact[node] >= 0 => &mut v[3 * self.compact[node] as usize..],
                    _ => &mut w.x[side * self.span + 3 * node..],
                };
                for a in 0..3 {
                    dest[a] -= held[k * n2 + 3 * i + a]
                }
            }
        }
    }

    fn up(&self, s: usize, w: &mut Workspace, trunk: bool) {
        let start = 3 * self.plan.first[s];
        let later = self.plan.beyond(s);
        let n1 = 3 * self.plan.pivots(s);
        let n2 = 3 * later.len();
        let tall = n1 + n2;
        let p = &self.lower[self.plan.range(s)];
        assert_eq!(p.len(), n1 * tall);
        let m = self.sides;
        let large = trunk && n1 * tall * m >= 200000;
        let held = &mut w.held[..n2 * m];
        for k in 0..m {
            for (i, &node) in later.iter().enumerate() {
                held[k * n2 + 3 * i..][..3].copy_from_slice(&w.x[k * self.span + 3 * node..][..3])
            }
        }
        let (cols, count, ld, pitch) = (dim(n1), dim(m), dim(tall), dim(self.span));
        let y = &mut w.x[start..][..(m - 1) * self.span + n1];
        if m == 1 && !large {
            unsafe {
                if n2 > 0 {
                    (self.gemv)(
                        &b'T',
                        &dim(n2),
                        &cols,
                        &-1.0,
                        p[n1..].as_ptr(),
                        &ld,
                        held.as_ptr(),
                        &1,
                        &1.0,
                        y.as_mut_ptr(),
                        &1,
                    )
                }
                (self.trsv)(&b'L', &b'T', &b'N', &cols, p.as_ptr(), &ld, y.as_mut_ptr(), &1)
            }
            return;
        }
        if n2 > 0 {
            let tile = if large { 48 } else { n1 };
            for a in (0..n1).step_by(tile) {
                let rows = dim(tile.min(n1 - a));
                unsafe {
                    (self.gemm)(
                        &b'T',
                        &b'N',
                        &rows,
                        &count,
                        &dim(n2),
                        &-1.0,
                        p[n1 + a * tall..].as_ptr(),
                        &ld,
                        held.as_ptr(),
                        &dim(n2),
                        &1.0,
                        y[a..].as_mut_ptr(),
                        &pitch,
                    )
                }
            }
        }
        unsafe { (self.trsm)(&b'L', &b'L', &b'T', &b'N', &cols, &count, &1.0, p.as_ptr(), &ld, y.as_mut_ptr(), &pitch) }
    }

    fn solve(&self, w: &mut Workspace, half: i32, blocks: &mut [f64]) {
        let trunk = &self.order[*self.branches.last().unwrap()..];
        if half >= 0 {
            let m = self.sides;
            let mut told = vec![false; GROUPS * m];
            for g in 0..GROUPS {
                let mut group = Group {
                    values: &mut blocks[g * m * self.inside..][..m * self.inside],
                    told: &mut told[g * m..][..m],
                };
                for (n, range) in self.branches.windows(2).enumerate() {
                    let k = if n / GROUPS % 2 == 0 { n % GROUPS } else { GROUPS - 1 - n % GROUPS };
                    if k == g {
                        for &s in &self.order[range[0]..range[1]] {
                            self.down(s, w, Some(&mut group))
                        }
                    }
                }
            }
            let mut offset = 0;
            for &s in trunk {
                let start = 3 * self.plan.first[s];
                let size = 3 * self.plan.pivots(s);
                for (k, &used) in told.iter().enumerate() {
                    if !used {
                        continue;
                    }
                    let src = &blocks[k * self.inside + offset..][..size];
                    let dest = &mut w.x[(k % m) * self.span + start..][..size];
                    for i in 0..size {
                        dest[i] += src[i]
                    }
                }
                offset += size;
            }
            for &s in trunk {
                self.down(s, w, None)
            }
        }
        if half <= 0 {
            for &s in trunk.iter().rev() {
                self.up(s, w, true)
            }
            for pair in self.branches.windows(2) {
                for &s in self.order[pair[0]..pair[1]].iter().rev() {
                    self.up(s, w, false)
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn substitute(
    first: Given<usize>,
    reach: Given<usize>,
    bound: Given<usize>,
    panel: Given<usize>,
    order: Given<usize>,
    branches: Given<usize>,
    compact: Given<i64>,
    widest: usize,
    inside: usize,
    lower: Given<f64>,
    mut x: Filled<f64>,
    sides: usize,
    half: i32,
    trsm: Trsm,
    gemm: Gemm,
    trsv: Trsv,
    gemv: Gemv,
) -> i64 {
    let span = 3 * first[order.len()];
    if sides == 0 || span == 0 {
        return 0;
    }
    assert_eq!(x.len(), span * sides);
    let solver = Solver {
        plan: Plan { first: &first, reach: &reach, bound: &bound, panel: &panel },
        order: &order,
        branches: &branches,
        compact: &compact,
        inside,
        lower: &lower,
        sides,
        span,
        trsm,
        gemm,
        trsv,
        gemv,
    };
    ROOM.with_borrow_mut(|room| {
        let size = widest * sides;
        let blocks = if half < 0 { 0 } else { GROUPS * inside * sides };
        let Ok(mut temp) = room.take(2 * size + blocks) else { return -1 };
        let (held, rest) = temp.split_at_mut(size);
        let (near, groups) = rest.split_at_mut(size);
        let mut work = Workspace { x: &mut x, held, near, which: Vec::with_capacity(sides) };
        solver.solve(&mut work, half, groups);
        room.give(temp);
        0
    })
}
