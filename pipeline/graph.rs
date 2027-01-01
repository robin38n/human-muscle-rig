mod handed;

use handed::{Filled, Given, added_as_scipy_rounds};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

struct Graph<'a> {
    first: &'a [usize],
    to: &'a [usize],
}

impl Graph<'_> {
    fn beside(&self, node: usize) -> &[usize] {
        &self.to[self.first[node]..self.first[node + 1]]
    }

    fn settle(
        &self,
        length: &[f64],
        limit: f64,
        open: &mut BinaryHeap<Reverse<(u64, usize)>>,
        far: &mut [f64],
        mut met: impl FnMut(usize),
    ) {
        while let Some(Reverse((way, node))) = open.pop() {
            let way = f64::from_bits(way);
            if way > far[node] {
                continue;
            }
            let from = self.first[node];
            for (next, length) in self.beside(node).iter().zip(&length[from..]) {
                let over = way + length;
                if over <= limit && over < far[*next] {
                    if far[*next] == f64::INFINITY {
                        met(*next);
                    }
                    far[*next] = over;
                    open.push(Reverse((over.to_bits(), *next)));
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn balls(
    first: Given<usize>,
    to: Given<usize>,
    length: Given<f64>,
    limit: f64,
    from: usize,
    mut counts: Filled<usize>,
    mut nodes: Filled<usize>,
    mut distances: Filled<f64>,
) -> usize {
    let graph = Graph { first: &first, to: &to };
    let (mut far, mut open) = (vec![f64::INFINITY; first.len() - 1], BinaryHeap::new());
    let (mut many, mut met) = (0, Vec::new());
    for source in from..counts.len() {
        met.clear();
        met.push(source);
        far[source] = 0.0;
        open.push(Reverse((0, source)));
        graph.settle(&length, limit, &mut open, &mut far, |node| met.push(node));
        if many + met.len() > nodes.len() {
            return source;
        }
        met.sort_unstable();
        for (n, node) in met.iter().enumerate() {
            (nodes[many + n], distances[many + n]) = (*node, far[*node]);
            far[*node] = f64::INFINITY;
        }
        counts[source] = met.len();
        many += met.len();
    }
    counts.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn spread(
    first: Given<usize>,
    to: Given<usize>,
    length: Given<f64>,
    sources: Given<usize>,
    mut far: Filled<f64>,
) {
    far.fill(f64::INFINITY);
    let mut open = BinaryHeap::new();
    for source in sources.iter() {
        far[*source] = 0.0;
        open.push(Reverse((0, *source)));
    }
    Graph { first: &first, to: &to }.settle(&length, f64::INFINITY, &mut open, &mut far, |_| ());
}

fn root(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

fn join(parent: &mut [usize], a: usize, b: usize) {
    let (a, b) = (root(parent, a), root(parent, b));
    parent[a.max(b)] = a.min(b);
}

#[unsafe(no_mangle)]
pub extern "C" fn parts(a: Given<usize>, b: Given<usize>, mut part: Filled<usize>) -> usize {
    let mut parent: Vec<usize> = (0..part.len()).collect();
    for (a, b) in a.iter().zip(b.iter()) {
        join(&mut parent, *a, *b);
    }
    let mut many = 0;
    for node in 0..part.len() {
        let first = root(&mut parent, node);
        if first == node {
            (part[node], many) = (many, many + 1);
        } else {
            part[node] = part[first];
        }
    }
    many
}

#[unsafe(no_mangle)]
pub extern "C" fn merged(first: Given<usize>, to: Given<usize>, area: Given<f64>, least: f64, mut label: Filled<i64>) {
    let graph = Graph { first: &first, to: &to };
    let mut parent: Vec<usize> = (0..label.len()).collect();
    for face in 0..label.len() {
        for beside in graph.beside(face) {
            if label[*beside] == label[face] {
                join(&mut parent, face, *beside);
            }
        }
    }
    let (mut size, mut faces) = (vec![0.0; label.len()], vec![Vec::new(); label.len()]);
    for face in 0..label.len() {
        let own = root(&mut parent, face);
        size[own] += area[face];
        faces[own].push(face);
    }
    let mut small: BTreeSet<(u64, usize)> = (0..label.len())
        .filter(|face| !faces[*face].is_empty() && size[*face] < least)
        .map(|face| (f64::to_bits(size[face]), face))
        .collect();
    let (mut around, mut joined) = (Vec::new(), Vec::new());
    while let Some((_, piece)) = small.pop_first() {
        around.clear();
        for face in &faces[piece] {
            for beside in graph.beside(*face) {
                if root(&mut parent, *beside) != piece {
                    around.push(label[*beside]);
                }
            }
        }
        around.sort_unstable();
        let runs = around.chunk_by(|a, b| a == b);
        let Some(most) = runs.min_by_key(|run| Reverse(run.len())).map(|run| run[0]) else { continue };
        for face in &faces[piece] {
            label[*face] = most;
        }
        joined.clear();
        joined.push(piece);
        for face in &faces[piece] {
            for beside in graph.beside(*face) {
                let other = root(&mut parent, *beside);
                if label[*beside] == most && !joined.contains(&other) {
                    joined.push(other);
                }
            }
        }
        let own = joined.iter().copied().fold(piece, usize::min);
        let large = joined[1..].iter().any(|other| size[*other] >= least);
        let mut all = Vec::new();
        for other in &joined {
            small.remove(&(f64::to_bits(size[*other]), *other));
            parent[*other] = own;
            let held = std::mem::take(&mut faces[*other]);
            if !large {
                all.extend(held);
            }
        }
        if large {
            size[own] = least;
            continue;
        }
        all.sort_unstable();
        size[own] = all.iter().fold(0.0, |sum, face| sum + area[*face]);
        faces[own] = all;
        if size[own] < least {
            small.insert((f64::to_bits(size[own]), own));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rows(
    first: Given<usize>,
    to: Given<usize>,
    value: Given<f64>,
    x: Given<f64>,
    wide: usize,
    mut y: Filled<f64>,
) {
    if wide == 3 {
        let x = x.as_chunks::<3>().0;
        for (out, own) in y.chunks_exact_mut(3).zip(first.array_windows::<2>()) {
            let mut sum = [0.; 3];
            for (&at, &part) in to[own[0]..own[1]].iter().zip(&value[own[0]..own[1]]) {
                let v = &x[at];
                for j in 0..3 {
                    sum[j] = added_as_scipy_rounds(sum[j], part, v[j]);
                }
            }
            out.copy_from_slice(&sum);
        }
        return;
    }
    y.fill(0.0);
    for (y, own) in y.chunks_exact_mut(wide).zip(first.array_windows::<2>()) {
        for (to, value) in to[own[0]..own[1]].iter().zip(&value[own[0]..own[1]]) {
            for (y, x) in y.iter_mut().zip(&x[to * wide..][..wide]) {
                *y = added_as_scipy_rounds(*y, *value, *x);
            }
        }
    }
}
