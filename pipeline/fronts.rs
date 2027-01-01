mod handed;

use handed::{Filled, Given, Shared};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

const NONE: usize = usize::MAX;
const LEAST: f64 = 1e-12;

type Block = [[f64; 3]; 3];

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
    let (mut found, mut ends) = (Vec::with_capacity(out.len()), vec![0; count]);
    for i in 0..count {
        mark[i] = i;
        found.push(i);
        for &s in &own[of[i]..of[i + 1]] {
            for &m in member[first[s]..first[s + 1]].iter().filter(|&&m| m >= 0) {
                let j = m as usize;
                if mark[j] != i {
                    mark[j] = i;
                    if !low || i >= j {
                        found.push(j)
                    }
                }
            }
        }
        ends[i] = found.len()
    }
    if found.len() > out.len() {
        return found.len() as i64;
    }
    for &j in &found {
        begin[j + 1] += 1
    }
    for i in 0..count {
        begin[i + 1] += begin[i]
    }
    let mut from = 0;
    for (i, &end) in ends.iter().enumerate() {
        for &j in &found[from..end] {
            out[begin[j]] = i;
            begin[j] += 1
        }
        from = end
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

#[unsafe(no_mangle)]
pub extern "C" fn carried(
    nodes: Given<[i64; 4]>,
    share: Given<[f64; 4]>,
    start: Given<i64>,
    to: Given<i64>,
    much: Given<f64>,
    mut first: Filled<i64>,
    mut who: Filled<i64>,
    mut size: Filled<f64>,
) -> i64 {
    let mut at = 0;
    for (p, (nodes, share)) in nodes.iter().zip(share.iter()).enumerate() {
        let begin = at;
        first[p] = at as i64;
        for (&v, &s) in nodes.iter().zip(share).filter(|&(&v, &s)| v >= 0 && s != 0.0) {
            for e in start[v as usize] as usize..start[v as usize + 1] as usize {
                let own = (begin..at).find(|&q| who[q] == to[e]).unwrap_or_else(|| {
                    who[at] = to[e];
                    size[at] = 0.0;
                    at += 1;
                    at - 1
                });
                size[own] += s * much[e];
            }
        }
        let mut kept = begin;
        for q in begin..at {
            if size[q].abs() > LEAST {
                (who[kept], size[kept]) = (who[q], size[q]);
                kept += 1;
            }
        }
        at = kept;
    }
    first[nodes.len()] = at as i64;
    at as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn together(
    sets: Given<i64>,
    wide: usize,
    start: Given<i64>,
    to: Given<i64>,
    mut first: Filled<i64>,
    mut member: Filled<i64>,
    from: usize,
) -> i64 {
    let mut at = from;
    for (k, set) in sets.chunks_exact(wide).enumerate() {
        let begin = at;
        first[k] = at as i64;
        for &v in set.iter().filter(|&&v| v >= 0) {
            for &own in &to[start[v as usize] as usize..start[v as usize + 1] as usize] {
                if !member[begin..at].contains(&own) {
                    member[at] = own;
                    at += 1;
                }
            }
        }
    }
    at as i64
}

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

struct Reserve {
    free: BTreeMap<(usize, usize), (Vec<f64>, usize)>,
    left: BTreeMap<(usize, usize), Vec<f64>>,
    lent: usize,
    given: usize,
    run: usize,
}

static ROOM: Mutex<Reserve> =
    Mutex::new(Reserve { free: BTreeMap::new(), left: BTreeMap::new(), lent: 0, given: 0, run: 0 });

fn room() -> MutexGuard<'static, Reserve> {
    ROOM.lock().unwrap()
}

impl Reserve {
    fn fitting(&mut self, n: usize) -> Option<Vec<f64>> {
        let key = *self.free.range((n, 0)..=(2 * n + 4096, NONE)).next()?.0;
        self.free.remove(&key).map(|(v, _)| v)
    }

    fn give(&mut self, v: Vec<f64>) {
        self.lent -= 1;
        self.given += 1;
        if self.free.len() < 8192 {
            self.free.insert((v.capacity(), self.given), (v, self.run));
        }
    }

    fn finish(&mut self) {
        self.run += 1;
        let run = self.run;
        self.free.retain(|_, (_, since)| run - *since <= 32);
    }
}

fn take(n: usize) -> Result<Vec<f64>, i64> {
    let kept = room().fitting(n);
    let mut v = kept.unwrap_or_default();
    if v.capacity() < n {
        v.try_reserve_exact(n).map_err(|_| -1_i64)?
    }
    v.resize(n, 0.0);
    room().lent += 1;
    Ok(v)
}

#[unsafe(no_mangle)]
pub extern "C" fn lent() -> i64 {
    room().lent as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn spared() -> i64 {
    room().free.values().map(|(v, _)| (8 * v.capacity()) as i64).sum()
}

#[repr(C)]
pub struct Tree<'a> {
    pub first: Given<'a, usize>,
    pub reach: Given<'a, usize>,
    pub bound: Given<'a, usize>,
    pub panel: Given<'a, usize>,
    pub children: Given<'a, usize>,
    pub child: Given<'a, usize>,
    pub start: Given<'a, usize>,
    pub rows: Given<'a, usize>,
    pub order: Given<'a, usize>,
    pub branches: Given<'a, usize>,
    pub compact: Given<'a, i64>,
    pub widest: usize,
    pub inside: usize,
    pub dpotrf: Potrf,
    pub dtrsm: Trsm,
    pub dsyrk: Syrk,
    pub dgemm: Gemm,
    pub dtrsv: Trsv,
    pub dgemv: Gemv,
}

impl Tree<'_> {
    fn beyond(&self, s: usize) -> &[usize] {
        &self.bound[self.reach[s]..self.reach[s + 1]]
    }
    fn pivots(&self, s: usize) -> usize {
        self.first[s + 1] - self.first[s]
    }
    fn range(&self, s: usize) -> std::ops::Range<usize> {
        self.panel[s]..self.panel[s + 1]
    }
    fn trunk(&self) -> &[usize] {
        &self.order[*self.branches.last().unwrap()..]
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
            unsafe { (self.dpotrf)(&b'L', &w, d, &ld, &mut info) }
            if info != 0 {
                return false;
            }
            for offset in (0..below).step_by(tile) {
                let rows = dim(tile.min(below - offset));
                unsafe { (self.dtrsm)(&b'R', &b'L', &b'T', &b'N', &rows, &w, &1.0, d, &ld, d.add(wide + offset), &ld) }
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
                        (self.dgemm)(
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
                    unsafe { (self.dsyrk)(&b'L', &b'N', &rows, &dim(n1), &-1.0, a, &ld, &0.0, to, &stride) }
                } else {
                    let cols = dim(tile.min(n2 - j));
                    let b = p[n1 + j..].as_ptr();
                    unsafe {
                        (self.dgemm)(&b'N', &b'T', &rows, &cols, &dim(n1), &-1.0, a, &ld, b, &ld, &0.0, to, &stride)
                    }
                }
            }
        }
    }
}

struct Mapping {
    place: Vec<usize>,
    end: Vec<usize>,
    inner: usize,
}

impl Mapping {
    fn new(tree: &Tree, s: usize, child: usize) -> Self {
        let mut k = 0;
        let place: Vec<_> = tree.beyond(child).iter().map(|&row| 3 * tree.place(s, row, &mut k)).collect();
        let size = place.len();
        let inner = place.partition_point(|&p| p < 3 * tree.pivots(s));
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

struct Growth<'a> {
    tree: &'a Tree<'a>,
    values: &'a [Block],
    lower: Shared<'a, f64>,
    key: usize,
}

impl Growth<'_> {
    fn blocks(&self, s: usize, p: &mut [f64], tall: usize) {
        let first = self.tree.first[s];
        p.fill(0.0);
        for c in 0..self.tree.pivots(s) {
            let mut k = 0;
            for index in self.tree.start[first + c]..self.tree.start[first + c + 1] {
                let at = 3 * self.tree.place(s, self.tree.rows[index], &mut k);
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

    fn one(&self, s: usize, trunk: bool, updates: &mut [Option<Vec<f64>>]) -> Result<(), i64> {
        let (tree, own) = (self.tree, self.tree.range(s));
        let p = unsafe { self.lower.part_of_this_thread_alone(own.start, own.len()) };
        let n1 = 3 * tree.pivots(s);
        let n2 = 3 * tree.beyond(s).len();
        let tall = n1 + n2;
        self.blocks(s, p, tall);
        let kids = &tree.child[tree.children[s]..tree.children[s + 1]];
        let mut mappings = Vec::with_capacity(kids.len());
        for &c in kids {
            let Some(v) = updates[c].take().or_else(|| room().left.remove(&(self.key, c))) else { continue };
            let m = Mapping::new(tree, s, c);
            m.add(&v, p, tall, 0, 0..m.inner);
            mappings.push((v, m));
        }
        let mut end = if tree.diagonal(p, n1, n2, trunk) { Ok(()) } else { Err(s as i64 + 1) };
        if end.is_ok() && n2 != 0 {
            match take(n2 * n2) {
                Ok(mut u) => {
                    tree.update(p, &mut u, n1, n2, trunk);
                    updates[s] = Some(u)
                }
                Err(code) => end = Err(code),
            }
        }
        for (v, m) in mappings {
            if let Some(u) = &mut updates[s]
                && m.inner < m.place.len()
            {
                m.add(&v, u, n2, n1, m.inner..m.place.len())
            }
            room().give(v);
        }
        end
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn factorize(
    tree: &Tree,
    values: Given<[[f64; 3]; 3]>,
    lower: Shared<f64>,
    order: Given<usize>,
    split: usize,
    begin: usize,
    end: usize,
) -> i64 {
    let key = unsafe { lower.part_of_this_thread_alone(0, 0).as_ptr() as usize };
    let growth = Growth { tree, values: &values, lower, key };
    let mut updates = vec![None; order.len()];
    let failed = (begin..end).find_map(|i| growth.one(order[i], i >= split, &mut updates).err());
    let mut room = room();
    for (s, v) in updates.into_iter().enumerate() {
        match v {
            Some(v) if failed.is_none() => drop(room.left.insert((key, s), v)),
            Some(v) => room.give(v),
            None => (),
        }
    }
    failed.unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn finished(lower: Given<f64>) {
    let (key, mut room) = (lower.as_ptr() as usize, room());
    let left: Vec<_> = room.left.range((key, 0)..(key + 1, 0)).map(|(&of, _)| of).collect();
    for of in left {
        let v = room.left.remove(&of).unwrap();
        room.give(v)
    }
    room.finish()
}

struct Solver<'a> {
    tree: &'a Tree<'a>,
    lower: &'a [f64],
    x: Shared<'a, f64>,
    sides: usize,
    span: usize,
}

struct Workspace<'a> {
    held: &'a mut [f64],
    near: &'a mut [f64],
    which: Vec<usize>,
}

struct Group<'a> {
    values: &'a mut [f64],
    told: &'a mut [bool],
}

fn in_group(n: usize, groups: usize) -> usize {
    if (n / groups).is_multiple_of(2) { n % groups } else { groups - 1 - n % groups }
}

impl<'a> Solver<'a> {
    fn new(tree: &'a Tree<'a>, lower: &'a [f64], x: Shared<'a, f64>, sides: usize) -> Self {
        Self { tree, lower, x, sides, span: 3 * tree.first[tree.order.len()] }
    }

    fn own(&self, from: usize, many: usize) -> &'a mut [f64] {
        unsafe { self.x.part_of_this_thread_alone(from, many) }
    }

    fn branches(&self, group: usize, groups: usize) -> impl Iterator<Item = &[usize]> {
        let own = self.tree.branches.windows(2).enumerate().filter(move |&(n, _)| in_group(n, groups) == group);
        own.map(|(_, range)| &self.tree.order[range[0]..range[1]])
    }

    fn with_room(&self, work: impl FnOnce(&mut Workspace)) -> i64 {
        let size = self.tree.widest * self.sides;
        let Ok(mut temp) = take(2 * size) else { return -1 };
        let (held, near) = temp.split_at_mut(size);
        work(&mut Workspace { held, near, which: Vec::with_capacity(self.sides) });
        room().give(temp);
        0
    }

    fn down(&self, s: usize, w: &mut Workspace, mut group: Option<&mut Group>) {
        let tree = self.tree;
        let start = 3 * tree.first[s];
        let later = tree.beyond(s);
        let n1 = 3 * tree.pivots(s);
        let n2 = 3 * later.len();
        let tall = n1 + n2;
        let p = &self.lower[tree.range(s)];
        assert_eq!(p.len(), n1 * tall);
        let large = group.is_none() && n1 * tall * self.sides >= 200000;
        w.which.clear();
        for k in 0..self.sides {
            let from = self.own(k * self.span + start, n1);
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
                (tree.dtrsv)(&b'L', &b'N', &b'N', &cols, p.as_ptr(), &ld, near.as_mut_ptr(), &1)
            } else {
                (tree.dtrsm)(&b'L', &b'L', &b'N', &b'N', &cols, &count, &1.0, p.as_ptr(), &ld, near.as_mut_ptr(), &cols)
            }
        }
        for (i, &k) in w.which.iter().enumerate() {
            self.own(k * self.span + start, n1).copy_from_slice(&near[i * n1..][..n1])
        }
        if n2 == 0 {
            return;
        }
        let held = &mut w.held[..n2 * m];
        if single {
            unsafe {
                (tree.dgemv)(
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
                    (tree.dgemm)(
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
                let values = &mut g.values[side * tree.inside..][..tree.inside];
                if !g.told[side] {
                    values.fill(0.0);
                    g.told[side] = true
                }
                values
            });
            for (i, &node) in later.iter().enumerate() {
                let dest = match &mut own {
                    Some(v) if tree.compact[node] >= 0 => &mut v[3 * tree.compact[node] as usize..],
                    _ => self.own(side * self.span + 3 * node, 3),
                };
                for a in 0..3 {
                    dest[a] -= held[k * n2 + 3 * i + a]
                }
            }
        }
    }

    fn up(&self, s: usize, w: &mut Workspace, trunk: bool) {
        let tree = self.tree;
        let start = 3 * tree.first[s];
        let later = tree.beyond(s);
        let n1 = 3 * tree.pivots(s);
        let n2 = 3 * later.len();
        let tall = n1 + n2;
        let p = &self.lower[tree.range(s)];
        assert_eq!(p.len(), n1 * tall);
        let m = self.sides;
        let large = trunk && n1 * tall * m >= 200000;
        let held = &mut w.held[..n2 * m];
        for k in 0..m {
            for (i, &node) in later.iter().enumerate() {
                held[k * n2 + 3 * i..][..3].copy_from_slice(self.own(k * self.span + 3 * node, 3))
            }
        }
        let (cols, count, ld, pitch) = (dim(n1), dim(m), dim(tall), dim(self.span));
        let y = self.own(start, (m - 1) * self.span + n1);
        if m == 1 && !large {
            unsafe {
                if n2 > 0 {
                    (tree.dgemv)(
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
                (tree.dtrsv)(&b'L', &b'T', &b'N', &cols, p.as_ptr(), &ld, y.as_mut_ptr(), &1)
            }
            return;
        }
        if n2 > 0 {
            let tile = if large { 48 } else { n1 };
            for a in (0..n1).step_by(tile) {
                let rows = dim(tile.min(n1 - a));
                unsafe {
                    (tree.dgemm)(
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
        unsafe {
            (tree.dtrsm)(&b'L', &b'L', &b'T', &b'N', &cols, &count, &1.0, p.as_ptr(), &ld, y.as_mut_ptr(), &pitch)
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn down(
    tree: &Tree,
    lower: Given<f64>,
    x: Shared<f64>,
    sides: usize,
    group: usize,
    groups: usize,
    beside: Shared<f64>,
    told: Shared<bool>,
) -> i64 {
    let (solver, size) = (Solver::new(tree, &lower, x, sides), sides * tree.inside);
    let mut own = unsafe {
        Group {
            values: beside.part_of_this_thread_alone(group * size, size),
            told: told.part_of_this_thread_alone(group * sides, sides),
        }
    };
    solver.with_room(|w| solver.branches(group, groups).flatten().for_each(|&s| solver.down(s, w, Some(&mut own))))
}

#[unsafe(no_mangle)]
pub extern "C" fn across(
    tree: &Tree,
    lower: Given<f64>,
    x: Shared<f64>,
    sides: usize,
    way: i32,
    beside: Given<f64>,
    told: Given<bool>,
) -> i64 {
    let solver = Solver::new(tree, &lower, x, sides);
    solver.with_room(|w| {
        if way >= 0 {
            let mut offset = 0;
            for &s in tree.trunk() {
                let start = 3 * tree.first[s];
                let size = 3 * tree.pivots(s);
                for (k, _) in told.iter().enumerate().filter(|&(_, &used)| used) {
                    let src = &beside[k * tree.inside + offset..][..size];
                    let dest = solver.own((k % sides) * solver.span + start, size);
                    for i in 0..size {
                        dest[i] += src[i]
                    }
                }
                offset += size;
            }
            for &s in tree.trunk() {
                solver.down(s, w, None)
            }
        }
        if way <= 0 {
            for &s in tree.trunk().iter().rev() {
                solver.up(s, w, true)
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn up(tree: &Tree, lower: Given<f64>, x: Shared<f64>, sides: usize, group: usize, groups: usize) -> i64 {
    let solver = Solver::new(tree, &lower, x, sides);
    solver.with_room(|w| {
        solver.branches(group, groups).flat_map(|own| own.iter().rev()).for_each(|&s| solver.up(s, w, false))
    })
}
