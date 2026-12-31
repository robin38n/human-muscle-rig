mod handed;
mod lanes;

use handed::{Filled, Given, Shared};
use lanes::Doubles;
use std::array::from_fn;

const GOES_ON: f64 = 0.7;

type Place = [f64; 3];
type Two = [Doubles; 3];

struct Share {
    first: Doubles,
    of: [Doubles; 2],
}

struct Field<'a> {
    values: &'a [f32],
    last: Place,
    steps: Place,
    lines: [usize; 4],
}

impl<'a> Field<'a> {
    fn of(values: &'a [f32], shape: &[usize; 3]) -> Self {
        assert!(values.len() == shape.iter().product() && shape.iter().all(|count| *count > 1));
        let (plane, line) = (shape[1] * shape[2], shape[2]);
        Self {
            values,
            last: shape.map(|count| (count - 1) as f64),
            steps: [plane as f64, line as f64, 1.0],
            lines: [0, line, plane, plane + line],
        }
    }

    #[inline(always)]
    fn held(&self, k: usize, at: Doubles) -> Doubles {
        at.within(Doubles::all(0.0), Doubles::all(self.last[k]))
    }

    #[inline(always)]
    fn share(&self, k: usize, at: Doubles) -> Share {
        let (one, held) = (Doubles::all(1.0), self.held(k, at));
        let low = held.floor().within(Doubles::all(0.0), Doubles::all(self.last[k] - 1.0));
        let less = one.less(held.less(low));
        Share { first: low.times(self.steps[k]), of: [less, one.less(less)] }
    }

    #[inline(always)]
    fn read(&self, [x, y, z]: [&Share; 3]) -> Doubles {
        let first = x.first.plus(y.first).plus(z.first).put().map(|first| first as usize);
        let mut sum = Doubles::all(0.0);
        for (n, line) in self.lines.iter().enumerate() {
            let pairs = first.map(|first| unsafe { &*self.values.as_ptr().add(first + line).cast::<[f32; 2]>() });
            for (corners, share) in Doubles::widened(pairs).into_iter().zip(z.of) {
                sum = sum.plus(corners.times_all(x.of[n >> 1]).times_all(y.of[n & 1]).times_all(share));
            }
        }
        sum.as_singles()
    }

    #[inline(always)]
    fn at(&self, place: Two) -> Doubles {
        let shares: [Share; 3] = from_fn(|k| self.share(k, place[k]));
        self.read(shares.each_ref())
    }

    #[inline(always)]
    fn slope(&self, place: Two) -> Two {
        let own: [Share; 3] = from_fn(|k| self.share(k, place[k]));
        from_fn(|axis| {
            let [ahead, behind] = [1.0, -1.0].map(|way| {
                let beside = self.share(axis, place[axis].plus(Doubles::all(way)));
                self.read(from_fn(|k| if k == axis { &beside } else { &own[k] }))
            });
            ahead.less(behind).as_singles().times(0.5)
        })
    }
}

fn cell_of(cells: &[usize; 3], wide: usize, at: [usize; 3]) -> usize {
    (at[0] / wide * cells[1] + at[1] / wide) * cells[2] + at[2] / wide
}

fn across(a: Place, b: Place) -> Place {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn length(of: Place) -> f64 {
    (of[0] * of[0] + of[1] * of[1] + of[2] * of[2]).sqrt()
}

#[unsafe(no_mangle)]
pub extern "C" fn facing(
    points: Given<[f64; 3]>,
    faces: Given<[usize; 3]>,
    origin: &[f64; 3],
    h: f64,
    cells: &[usize; 3],
    mut held: Filled<bool>,
    mut turns: Filled<[f64; 6]>,
) {
    for face in faces.iter() {
        let [a, b, c] = face.map(|at| points[at]);
        let normal = across(from_fn(|k| b[k] - a[k]), from_fn(|k| c[k] - a[k]));
        let area = length(normal);
        let n = normal.map(|x| x / area.max(1e-15));
        let at = from_fn(|k| {
            let middle = (a[k] + b[k] + c[k]) / 3.0;
            (((middle - origin[k]) / h) as i64).clamp(0, cells[k] as i64 - 1) as usize
        });
        let cell = cell_of(cells, 1, at);
        held[cell] = true;
        let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
        for (sum, (i, j)) in turns[cell].iter_mut().zip(pairs) {
            *sum += area * n[i] * n[j];
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn beside_rims(
    field: Given<f32>,
    shape: &[usize; 3],
    level: f32,
    band: f32,
    index: Given<i64>,
    cells: &[usize; 3],
    wide: usize,
    rim: Given<f64>,
    least: f64,
    mut out: Filled<[i64; 3]>,
) -> usize {
    let mut many = 0;
    for (n, line) in field.chunks_exact(shape[2].max(1)).enumerate() {
        let (x, y) = (n / shape[1], n % shape[1]);
        for (z, value) in line.iter().enumerate() {
            if (value - level).abs() >= band {
                continue;
            }
            let cell = index[cell_of(cells, wide, [x, y, z])];
            if cell < 0 || rim[cell as usize] <= least {
                continue;
            }
            if let Some(out) = out.get_mut(many) {
                *out = [x, y, z].map(|k| k as i64);
            }
            many += 1;
        }
    }
    many
}

#[unsafe(no_mangle)]
pub extern "C" fn along(
    field: Given<f32>,
    shape: &[usize; 3],
    index: Given<i64>,
    cells: &[usize; 3],
    wide: usize,
    ways: Given<[f64; 3]>,
    at: Given<[i64; 3]>,
    weight: Given<f64>,
    total: Shared<f64>,
    from: usize,
    to: usize,
) {
    let total = unsafe { total.part_of_this_thread_alone(from, to - from) };
    let (field, across) = (Field::of(&field, shape), Doubles::all(wide as f64));
    let steps = [cells[1] * cells[2], cells[2], 1].map(|step| step as f64);
    let way_at = |[x, y, z]: Two| {
        let cell = x.times(steps[0]).plus(y.times(steps[1])).plus(z).put();
        cell.map(|cell| usize::try_from(index[cell as usize]).ok().map(|there| &ways[there]))
    };
    let coarse = |place: Two| from_fn(|k| field.held(k, place[k].round()).over(across).floor());
    for (at, total) in at[from..to].chunks(2).zip(total.chunks_mut(2)) {
        let begin = [at[0], at[at.len() - 1]].map(|at| at.map(|k| k as f64));
        let begin = Doubles::zipped(&begin[0], &begin[1]);
        let first = way_at(coarse(begin)).map(|way| way.expect("a way at every place"));
        let mut sum = Doubles::of(&[total[0], total[total.len() - 1]]);
        for sign in [1.0, -1.0] {
            let (mut place, mut two) = (begin, first.map(|way| way.map(|w| sign * w)));
            for weight in &weight[1..] {
                let way = Doubles::zipped(&two[0], &two[1]);
                place = from_fn(|k| place[k].plus(way[k]));
                sum = sum.plus(field.at(place).times(*weight));
                for (way, on) in two.iter_mut().zip(way_at(coarse(place))) {
                    let Some(on) = on else { continue };
                    let turn = on[0] * way[0] + on[1] * way[1] + on[2] * way[2];
                    if turn.abs() > GOES_ON {
                        *way = on.map(|w| w * turn.signum());
                    }
                }
            }
        }
        total.copy_from_slice(&sum.put()[..total.len()]);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rippled(field: Given<f32>, level: f32, lines: Given<f64>, along: Given<f64>, mut out: Filled<f32>) {
    let rows = field.chunks_exact(along.len()).zip(out.chunks_exact_mut(along.len()));
    for ((field, out), height) in rows.zip(lines.iter()) {
        for ((own, out), along) in field.iter().zip(out).zip(along.iter()) {
            let more = own + (height * along) as f32;
            *out = if (more < level) == (*own < level) { more } else { *own };
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn slopes(field: Given<f32>, shape: &[usize; 3], at: Given<[f64; 3]>, mut out: Filled<[f32; 3]>) {
    let field = Field::of(&field, shape);
    for (at, out) in at.chunks(2).zip(out.chunks_mut(2)) {
        let [x, y, z] = field.slope(Doubles::zipped(&at[0], &at[at.len() - 1])).map(Doubles::put);
        out.iter_mut().enumerate().for_each(|(n, out)| *out = [x[n], y[n], z[n]].map(|along| along as f32));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn misfit(
    field: Given<f32>,
    shape: &[usize; 3],
    h: f64,
    lo: &[f64; 3],
    corners: Given<[[f64; 3]; 3]>,
    samples: Given<[[f64; 2]; 3]>,
    thin_below: f64,
    sliver: f64,
    over: f64,
    mut out: Filled<f64>,
) {
    let field = Field::of(&field, shape);
    for ([a, b, c], out) in corners.iter().zip(out.iter_mut()) {
        let (u, v): (Place, Place) = (from_fn(|k| b[k] - a[k]), from_fn(|k| c[k] - a[k]));
        let normal = across(u, v);
        let twice = length(normal);
        let unit = normal.map(|x| x / twice.max(1e-15));
        let mut agreed = 0.0;
        for shares in samples.iter() {
            let [s, t, r] = shares.each_ref().map(Doubles::of);
            let found = field.slope(from_fn(|k| {
                let sum = s.times(a[k]).plus(t.times(b[k])).plus(r.times(c[k]));
                sum.over(Doubles::all(h)).less(Doubles::all(lo[k])).less(Doubles::all(0.5))
            }));
            let [x, y, z] = found.map(Doubles::put);
            for n in 0..2 {
                let found = [x[n], y[n], z[n]].map(|along| along as f32);
                let steep = (found[0] * found[0] + found[1] * found[1] + found[2] * found[2]).sqrt().max(1e-12);
                for k in 0..3 {
                    agreed += unit[k] * f64::from(found[k] / steep);
                }
            }
        }
        let off = 2.0 - 2.0 * agreed / (2 * samples.len()) as f64;
        let sides = [(a, c), (b, a), (c, b)].map(|(to, from)| length(from_fn(|k| to[k] - from[k])));
        let longest = sides[0].max(sides[1]).max(sides[2]);
        let thin = (1.0 - twice / longest.max(1e-12) / thin_below).max(0.0);
        *out = twice / 2.0 * off + sliver * (thin * thin) + over * f64::from(u8::from(off > 2.0));
    }
}
