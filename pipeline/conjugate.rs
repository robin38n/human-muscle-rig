mod handed;

use handed::{Filled, Given, added_as_scipy_rounds};
use std::array::from_fn;
use std::ops::Range;

const WIDEST: usize = 7;

#[derive(Default)]
struct Runs {
    rows: Vec<Range<usize>>,
    off: Vec<isize>,
    value: Vec<f64>,
}

pub struct Matrix {
    by_width: [Runs; WIDEST + 1],
    size: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn matrix(first: Given<i32>, column: Given<i32>, value: Given<f64>) -> Option<Box<Matrix>> {
    let (mut by_width, size): ([Runs; WIDEST + 1], usize) = (from_fn(|_| Runs::default()), first.len() - 1);
    if first.windows(2).any(|span| (span[1] - span[0]) as usize > WIDEST) {
        return None;
    }
    for (row, span) in first.windows(2).enumerate() {
        let span = span[0] as usize..span[1] as usize;
        let (column, value, wide) = (&column[span.clone()], &value[span.clone()], span.len());
        assert!(column.iter().all(|column| (*column as usize) < size));
        let runs = &mut by_width[wide];
        let from = runs.off.len();
        runs.off.extend(column.iter().map(|column| *column as isize - row as isize));
        runs.value.extend(value);
        match runs.rows.last_mut() {
            Some(rows)
                if rows.end == row
                    && runs.off[from - wide..from] == runs.off[from..]
                    && runs.value[from - wide..from] == runs.value[from..] =>
            {
                rows.end = row + 1;
                runs.off.truncate(from);
                runs.value.truncate(from);
            }
            _ => runs.rows.push(row..row + 1),
        }
    }
    Some(Box::new(Matrix { by_width, size }))
}

#[unsafe(no_mangle)]
pub extern "C" fn dismissed(matrix: Box<Matrix>) {
    drop(matrix);
}

impl Runs {
    fn times<const WIDE: usize>(&self, x: &[f64], out: &mut [f64]) {
        let held = self.off.as_chunks::<WIDE>().0.iter().zip(self.value.as_chunks::<WIDE>().0);
        for (rows, (off, value)) in self.rows.iter().zip(held) {
            for (row, out) in rows.clone().zip(&mut out[rows.clone()]) {
                *out = off.iter().zip(value).fold(0.0, |sum, (off, value)| {
                    added_as_scipy_rounds(sum, *value, unsafe { *x.get_unchecked(row.wrapping_add_signed(*off)) })
                });
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn product(matrix: &Matrix, x: Given<f64>, mut out: Filled<f64>) {
    assert!(x.len() == matrix.size);
    let [none, one, two, three, four, five, six, seven] = &matrix.by_width;
    none.rows.iter().for_each(|rows| out[rows.clone()].fill(0.0));
    one.times::<1>(&x, &mut out);
    two.times::<2>(&x, &mut out);
    three.times::<3>(&x, &mut out);
    four.times::<4>(&x, &mut out);
    five.times::<5>(&x, &mut out);
    six.times::<6>(&x, &mut out);
    seven.times::<7>(&x, &mut out);
}

#[unsafe(no_mangle)]
pub extern "C" fn stepped(
    by: f64,
    way: Given<f64>,
    pushed: Given<f64>,
    scale: Given<f64>,
    mut x: Filled<f64>,
    mut left: Filled<f64>,
    mut scaled: Filled<f64>,
) {
    let given = way.iter().zip(pushed.iter()).zip(scale.iter());
    let filled = x.iter_mut().zip(left.iter_mut()).zip(scaled.iter_mut());
    for (((way, pushed), scale), ((x, left), scaled)) in given.zip(filled) {
        *x += by * way;
        *left -= by * pushed;
        *scaled = scale * *left;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn turned(keep: f64, scaled: Given<f64>, mut way: Filled<f64>) {
    for (way, scaled) in way.iter_mut().zip(scaled.iter()) {
        *way = *way * keep + scaled;
    }
}
