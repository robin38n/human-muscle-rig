use crate::handed::{higher, lower};
use crate::lanes::Doubles;
use crate::surface::{Matrix, Place, Posed, Rest, Surface, apart, crossed, dot};
use std::array::from_fn;
use std::ops::Range;

const TWO: usize = 2;
const ALIKE: f64 = 1e-9;

#[derive(Clone, Copy, Default)]
struct Enclosed {
    faces: f64,
    along: f64,
    normal: Place,
    corners: Place,
}

fn sum(a: &Place, b: &Place) -> Place {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

impl Enclosed {
    fn of([a, b, c]: [&Place; 3], normal: &Place) -> Self {
        Self { faces: 1.0, along: dot(a, normal), normal: *normal, corners: sum(&sum(a, b), c) }
    }

    fn add(&mut self, other: &Self) {
        self.faces += other.faces;
        self.along += other.along;
        (self.normal, self.corners) = (sum(&self.normal, &other.normal), sum(&self.corners, &other.corners));
    }

    fn turned(&self, [x, y, z, _]: &Matrix) -> Self {
        let turn = |way: &Place| [x, y, z].map(|row| row[0] * way[0] + row[1] * way[1] + row[2] * way[2]);
        let (at, normal, corners) = ([x[3], y[3], z[3]], turn(&self.normal), turn(&self.corners));
        Self {
            faces: self.faces,
            along: self.along + dot(&at, &normal),
            normal,
            corners: from_fn(|k| corners[k] + 3.0 * self.faces * at[k]),
        }
    }

    fn volume(&self) -> f64 {
        self.along - dot(&self.corners, &self.normal) / (3.0 * self.faces.max(1.0))
    }
}

struct Bent {
    corners: [[u32; TWO]; 3],
    held: [f64; TWO],
    normal: [[f64; TWO]; 3],
    least: [f64; TWO],
    most: [f64; TWO],
}

struct Stiff {
    cell: usize,
    joint: usize,
    enclosed: Enclosed,
}

struct Run {
    cell: usize,
    joint: usize,
    bent: Range<usize>,
}

pub struct Folds {
    bent: Vec<Bent>,
    faces: Vec<[usize; TWO]>,
    runs: Vec<Run>,
    stiff: Vec<Stiff>,
    volume: Vec<f64>,
    needed: Vec<u32>,
    counted: f64,
}

pub struct Folded {
    pub distorted: f64,
    pub flipped: f64,
    pub volume: [(usize, f64); 2],
}

impl Folds {
    pub fn new(rest: &Rest, surface: &Surface, faces: &[[usize; 3]], counted: &[bool], stretch: &[f64; 2]) -> Self {
        let stiff = |face: usize| {
            let of = faces[face].map(|corner| surface.alone(rest, corner));
            of[0].filter(|_| of[0] == of[1] && of[0] == of[2])
        };
        let normal = |face: usize| {
            let [a, b, c] = faces[face].map(|corner| rest.points[corner]);
            crossed(&apart(&b, &a), &apart(&c, &a))
        };
        let key = |face: usize| (rest.cell[faces[face][0]], stiff(face), rest.joints[faces[face][0]][0]);
        let mut order: Vec<usize> = (0..faces.len()).collect();
        order.sort_by_cached_key(|face| (key(*face), surface.slot[faces[*face][0]]));
        let cells = rest.cell.iter().max().map_or(0, |cell| cell + 1);
        let mut at_rest = vec![Enclosed::default(); cells];
        let mut own = Self {
            bent: Vec::new(),
            faces: Vec::new(),
            runs: Vec::new(),
            stiff: Vec::new(),
            volume: Vec::new(),
            needed: Vec::new(),
            counted: counted.iter().filter(|counted| **counted).count().max(1) as f64,
        };
        for same in order.chunk_by(|a, b| key(*a) == key(*b)) {
            let (cell, stiff, joint) = key(same[0]);
            let mut enclosed = Enclosed::default();
            for face in same {
                let corners = faces[*face].map(|corner| &rest.points[corner]);
                enclosed.add(&Enclosed::of(corners, &normal(*face)));
            }
            at_rest[cell].add(&enclosed);
            if let Some(joint) = stiff {
                own.stiff.push(Stiff { cell, joint, enclosed });
                continue;
            }
            let from = own.bent.len();
            for two in same.chunks(TWO) {
                let faces_of: [usize; TWO] = from_fn(|n| two[n.min(two.len() - 1)]);
                let judged: [bool; TWO] = from_fn(|n| n < two.len() && counted[faces_of[n]]);
                let normals = faces_of.map(normal);
                let limit = |n: usize, by: f64, never: f64| {
                    if judged[n] { dot(&normals[n], &normals[n]) * by * by } else { never }
                };
                own.bent.push(Bent {
                    corners: from_fn(|k| faces_of.map(|face| surface.slot[faces[face][k]])),
                    held: from_fn(|n| f64::from(u8::from(n < two.len()))),
                    normal: from_fn(|k| from_fn(|n| if judged[n] { normals[n][k] } else { 0.0 })),
                    least: from_fn(|n| limit(n, stretch[0], -1.0)),
                    most: from_fn(|n| limit(n, stretch[1], f64::INFINITY)),
                });
                own.faces.push(faces_of);
            }
            own.runs.push(Run { cell, joint, bent: from..own.bent.len() });
        }
        own.volume = at_rest.iter().map(Enclosed::volume).collect();
        own.needed = surface.clusters_of(own.bent.iter().flat_map(|bent| bent.corners.as_flattened()).copied());
        own
    }

    pub fn cells(&self) -> usize {
        self.volume.len()
    }

    pub fn judge(&self, posed: &mut Posed, mut flags: Option<[&mut [bool]; 2]>, volumes: &mut [f64]) -> Folded {
        posed.pose_all(&self.needed);
        let (posed, mut enclosed) = (&*posed, vec![Enclosed::default(); self.volume.len()]);
        for Stiff { cell, joint, enclosed: held } in &self.stiff {
            enclosed[*cell].add(&held.turned(&posed.matrices[*joint]));
        }
        let mut counts = [0; 2];
        for Run { cell, joint, bent: run } in &self.runs {
            let turn: [[f64; 3]; 3] = from_fn(|r| from_fn(|c| posed.matrices[*joint][r][c]));
            let none = Doubles::all(0.0);
            let (mut faces, mut along, mut normals, mut corners) = (none, none, [none; 3], [none; 3]);
            for (bent, of) in self.bent[run.clone()].iter().zip(&self.faces[run.clone()]) {
                let [a, b, c] = bent
                    .corners
                    .map(|[one, other]| Doubles::zipped(&posed.at[one as usize], &posed.at[other as usize]));
                let (p, q) = (minus(b, a), minus(c, a));
                let normal = [
                    p[1].times_all(q[2]).less_times(p[2], q[1]),
                    p[2].times_all(q[0]).less_times(p[0], q[2]),
                    p[0].times_all(q[1]).less_times(p[1], q[0]),
                ];
                let size = product(normal, normal);
                let own = [0, 1, 2].map(|k| Doubles::of(&bent.normal[k]));
                let turned = turn.map(|[x, y, z]| own[0].times(x).plus_times(own[1], y).plus_times(own[2], z));
                let folded = [
                    size.under(Doubles::of(&bent.least)) | Doubles::of(&bent.most).under(size),
                    product(turned, normal).under(none),
                ];
                for (k, folded) in folded.into_iter().enumerate().filter(|(_, folded)| *folded != 0) {
                    counts[k] += folded.count_ones();
                    if let Some(flags) = &mut flags {
                        (0..TWO).filter(|n| folded >> n & 1 == 1).for_each(|n| flags[k][of[n]] = true);
                    }
                }
                let held = Doubles::of(&bent.held);
                faces = faces.plus(held);
                along = along.plus_product(product(a, normal), held);
                normals = [0, 1, 2].map(|k| normals[k].plus_product(normal[k], held));
                corners = [0, 1, 2].map(|k| corners[k].plus_product(a[k].plus(b[k]).plus(c[k]), held));
            }
            enclosed[*cell].add(&Enclosed {
                faces: faces.sum(),
                along: along.sum(),
                normal: normals.map(Doubles::sum),
                corners: corners.map(Doubles::sum),
            });
        }
        for ((volume, enclosed), at_rest) in volumes.iter_mut().zip(&enclosed).zip(&self.volume) {
            *volume = if *at_rest == 0.0 { f64::NAN } else { enclosed.volume() / at_rest };
        }
        let known = || volumes.iter().copied().enumerate().filter(|(_, volume)| !volume.is_nan());
        let [least, most] = [lower, higher].map(|worse| known().map(|(_, volume)| volume).reduce(worse).unwrap_or(1.0));
        let first = |limit: f64| known().find(|(_, volume)| (volume - limit).abs() <= ALIKE).unwrap_or((0, 1.0)).0;
        Folded {
            distorted: f64::from(counts[0]) / self.counted,
            flipped: f64::from(counts[1]) / self.counted,
            volume: [(first(least), least), (first(most), most)],
        }
    }
}

type Three = [Doubles; 3];

#[inline(always)]
fn minus(a: Three, b: Three) -> Three {
    [a[0].less(b[0]), a[1].less(b[1]), a[2].less(b[2])]
}

#[inline(always)]
fn product(a: Three, b: Three) -> Doubles {
    a[0].times_all(b[0]).plus_product(a[1], b[1]).plus_product(a[2], b[2])
}
