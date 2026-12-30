mod between;
mod crossings;
mod folds;
mod handed;
mod lain;
mod lanes;
mod limbed;
mod seen;
mod surface;
mod view;

use folds::Folds;
use handed::{Filled, Given};
use lain::{Laid, Sheets};
use limbed::{Field, Limbs};
use seen::Eye;
use surface::{Posed, Rest, Surface};

pub struct Figure {
    surface: Surface,
}

#[unsafe(no_mangle)]
pub extern "C" fn figure(
    points: Given<[f64; 3]>,
    joints: Given<[usize; 4]>,
    weights: Given<[f64; 4]>,
    cell: Given<usize>,
    faces: Given<[usize; 3]>,
) -> Box<Figure> {
    let rest = Rest { points: &points, joints: &joints, weights: &weights, cell: &cell };
    Box::new(Figure { surface: Surface::new(&rest, &faces) })
}

#[unsafe(no_mangle)]
pub extern "C" fn dismissed(figure: Box<Figure>) {
    drop(figure);
}

fn each<T>(figure: &Figure, matrices: &[[[f64; 4]; 4]], out: &mut [T], mut judge: impl FnMut(&mut Posed, &mut T)) {
    let mut posed = Posed::new(&figure.surface);
    let joints = matrices.len() / out.len().max(1);
    for (matrices, out) in matrices.chunks_exact(joints.max(1)).zip(out) {
        posed.turn(matrices);
        judge(&mut posed, out);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn seen(
    figure: &Figure,
    looks: Given<[[f64; 3]; 3]>,
    fine: Given<[[f64; 3]; 3]>,
    ways: Given<[f64; 2]>,
    doubt: f64,
    matrices: Given<[[f64; 4]; 4]>,
    mut out: Filled<[i64; 2]>,
) {
    let mut eye = Eye::new();
    each(figure, &matrices, &mut out, |posed, out| {
        posed.whole();
        let [back, hit] = eye.see(posed, &figure.surface.shell, &looks, &ways);
        *out = [back, hit];
        if back as f64 > doubt * hit as f64 {
            let [back, all] = eye.see(posed, &figure.surface.shell, &fine, &ways);
            out[0] = (hit as f64 * (back as f64 / all as f64)).round_ties_even() as i64;
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn folds(
    figure: &Figure,
    points: Given<[f64; 3]>,
    joints: Given<[usize; 4]>,
    weights: Given<[f64; 4]>,
    cell: Given<usize>,
    faces: Given<[usize; 3]>,
    counted: Given<bool>,
    stretch: &[f64; 2],
) -> Box<Folds> {
    let rest = Rest { points: &points, joints: &joints, weights: &weights, cell: &cell };
    Box::new(Folds::new(&rest, &figure.surface, &faces, &counted, stretch))
}

#[unsafe(no_mangle)]
pub extern "C" fn unfolded(folds: Box<Folds>) {
    drop(folds);
}

#[unsafe(no_mangle)]
pub extern "C" fn folded(figure: &Figure, folds: &Folds, matrices: Given<[[f64; 4]; 4]>, mut out: Filled<[f64; 6]>) {
    each(figure, &matrices, &mut out, |posed, out| {
        let found = folds.judge(posed, None, &mut vec![0.0; folds.cells()]);
        let [(thin, least), (thick, most)] = found.volume;
        *out = [found.distorted, found.flipped, thin as f64, least, thick as f64, most];
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn flagged(
    figure: &Figure,
    folds: &Folds,
    matrices: Given<[[f64; 4]; 4]>,
    mut distorted: Filled<bool>,
    mut flipped: Filled<bool>,
    mut volumes: Filled<f64>,
) {
    let mut posed = Posed::new(&figure.surface);
    posed.turn(&matrices);
    folds.judge(&mut posed, Some([&mut distorted, &mut flipped]), &mut volumes);
}

#[unsafe(no_mangle)]
pub extern "C" fn limbs(
    figure: &Figure,
    points: Given<[f64; 3]>,
    joints: Given<[usize; 4]>,
    weights: Given<[f64; 4]>,
    trunk: Given<usize>,
    own: Given<usize>,
    part: Given<u8>,
    depth: Given<f64>,
    shape: &[usize; 3],
    low: &[f64; 3],
    corner: &[f64; 3],
    spacing: f64,
    reach: f64,
    turned: f64,
) -> Box<Limbs> {
    let rest = Rest { points: &points, joints: &joints, weights: &weights, cell: &[] };
    let field = Field { depth: &depth, shape, low, corner, spacing, reach, turned };
    Box::new(Limbs::new(&rest, &figure.surface, &trunk, &own, &part, &field))
}

#[unsafe(no_mangle)]
pub extern "C" fn unlimbed(limbs: Box<Limbs>) {
    drop(limbs);
}

#[unsafe(no_mangle)]
pub extern "C" fn deepest(figure: &Figure, limbs: &Limbs, matrices: Given<[[f64; 4]; 4]>, mut out: Filled<[f64; 6]>) {
    let mut space = limbs.space();
    each(figure, &matrices, &mut out, |posed, out| {
        let [upper, thigh, lower] = limbs.judge(posed, &mut space, None);
        *out = [f64::from(upper.0), upper.1, f64::from(thigh.0), thigh.1, f64::from(lower.0), lower.1];
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn sunk(figure: &Figure, limbs: &Limbs, matrices: Given<[[f64; 4]; 4]>, mut depths: Filled<f64>) {
    let (mut space, mut rows) = (limbs.space(), depths.chunks_exact_mut(limbs.points().max(1)).collect::<Vec<_>>());
    each(figure, &matrices, &mut rows, |posed, depths| {
        limbs.judge(posed, &mut space, Some(depths));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn sheets(
    trunk: usize,
    position: &[f64; 3],
    looks: Given<[[f64; 3]; 3]>,
    ways: Given<[f64; 2]>,
    through: f64,
) -> Box<Sheets> {
    Box::new(Sheets::new(trunk, *position, &looks, &ways, through))
}

#[unsafe(no_mangle)]
pub extern "C" fn unlaid(sheets: Box<Sheets>) {
    drop(sheets);
}

#[unsafe(no_mangle)]
pub extern "C" fn sheet(
    figure: &Figure,
    sheets: &mut Sheets,
    points: Given<[f64; 3]>,
    joints: Given<[usize; 4]>,
    weights: Given<[f64; 4]>,
    cell: Given<usize>,
    own: Given<usize>,
    inner: Given<usize>,
    home: Given<usize>,
    away: Given<f64>,
    under: Given<usize>,
    faces: Given<[usize; 3]>,
    below: Given<[usize; 3]>,
) {
    let rest = Rest { points: &points, joints: &joints, weights: &weights, cell: &cell };
    let (own, inner, home, away, under) = (&*own, &*inner, &*home, &*away, &*under);
    sheets.add(&rest, &figure.surface, &Laid { own, inner, home, away, under, faces: &faces, below: &below });
}

#[unsafe(no_mangle)]
pub extern "C" fn lying(
    figure: &Figure,
    sheets: &Sheets,
    off: Given<f64>,
    matrices: Given<[[f64; 4]; 4]>,
    mut out: Filled<f64>,
) {
    let many = sheets.count();
    let (mut space, rows) = (sheets.space(&figure.surface), out.chunks_exact_mut(2 * many.max(1)));
    let mut rows: Vec<(&mut [f64], &[f64])> = rows.zip(off.chunks_exact(many.max(1))).collect();
    each(figure, &matrices, &mut rows, |posed, (out, off)| sheets.judge(posed, &mut space, off, out));
}
