mod between;
mod borne;
mod closer;
mod cored;
mod crossing;
mod crossings;
mod figure;
mod folds;
mod handed;
mod lain;
mod lanes;
mod limbed;
mod morphs;
mod pressed;
mod seen;
mod shapes;
mod surface;
mod view;

use borne::{Bar, Face, Frame, Limits, Moving, Places, Run, Weighed};
use closer::Closer;
use cored::{Core, Deep, Solid};
use crossing::Touching;
use figure::{Masses, cross, dot, minus, put, rotated, span, unit};
use folds::Folds;
use handed::{Filled, Given, lower};
use lain::{Laid, Sheets};
use limbed::{Field, Limbs};
use pressed::{Asked, Found, Near, Region, of};
use seen::Eye;
use shapes::{hull, within};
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
    forms: &morphs::Forms,
) -> Box<Figure> {
    let rest = Rest { points: &points, joints: &joints, weights: &weights, cell: &cell };
    Box::new(Figure { surface: Surface::new(&rest, &faces, forms) })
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
pub extern "C" fn positions(figure: &Figure, matrices: Given<[[f64; 4]; 4]>, mut points: Filled<[f64; 3]>) {
    let surface = &figure.surface;
    let mut posed = Posed::new(surface);
    for (matrices, points) in matrices
        .chunks_exact(matrices.len() / (points.len() / surface.slot.len()))
        .zip(points.chunks_exact_mut(surface.slot.len()))
    {
        posed.turn(matrices);
        posed.whole();
        for (&slot, point) in surface.slot.iter().zip(points) {
            *point = posed.at[slot as usize];
        }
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
    let (mut eye, mut closer) = (Eye::new(), Closer::new(&figure.surface.shell));
    each(figure, &matrices, &mut out, |posed, out| {
        posed.whole();
        let [back, hit] = eye.see(posed, &figure.surface.shell, &looks, &ways);
        *out = [back, hit];
        if back as f64 > doubt * hit as f64 {
            closer.take(posed, &figure.surface.shell);
            let [back, all] =
                closer.see(posed, &figure.surface.shell, &fine, &ways, &eye.blocks(&figure.surface.shell));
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
    hides: Given<[usize; 3]>,
) {
    let rest = Rest { points: &points, joints: &joints, weights: &weights, cell: &cell };
    let (own, inner, home, away, under) = (&*own, &*inner, &*home, &*away, &*under);
    let (faces, below, hides) = (&*faces, &*below, &*hides);
    sheets.add(&rest, &figure.surface, &Laid { own, inner, home, away, under, faces, below, hides });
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
    let (mut space, rows) = (sheets.space(&figure.surface), out.chunks_exact_mut(3 * many.max(1)));
    let mut rows: Vec<(&mut [f64], &[f64])> = rows.zip(off.chunks_exact(many.max(1))).collect();
    each(figure, &matrices, &mut rows, |posed, (out, off)| sheets.judge(posed, &mut space, off, out));
}

#[unsafe(no_mangle)]
pub extern "C" fn region(figure: &Figure, own: Given<bool>) -> Box<Region> {
    Box::new(Region::new(&figure.surface, &own))
}

#[unsafe(no_mangle)]
pub extern "C" fn unheld(region: Box<Region>) {
    drop(region);
}

fn held<'a>(regions: &'a Given<usize>) -> Vec<&'a Region> {
    regions.iter().map(|at| unsafe { &*(*at as *const Region) }).collect()
}

#[unsafe(no_mangle)]
pub extern "C" fn pressed(
    figure: &Figure,
    regions: Given<usize>,
    table: Given<[f64; 30]>,
    shapes: Given<[usize; 2]>,
    soft: Given<[usize; 2]>,
    gaps: Given<[usize; 2]>,
    rests: Given<[usize; 2]>,
    ways: Given<[f64; 3]>,
    matrices: Given<[[f64; 4]; 4]>,
    joints: usize,
    mut deep: Filled<[f64; 2]>,
    mut away: Filled<f64>,
    mut low: Filled<[f64; 3]>,
) {
    let (mut posed, mut near) = (Posed::new(&figure.surface), Near::new(&figure.surface));
    let asked = Asked { table: &table, shapes: &shapes, soft: &soft, gaps: &gaps, rests: &rests, ways: &ways };
    let mut found = Found { deep: &mut deep, away: &mut away, low: &mut low };
    let (mut at, regions) = ([0; 4], held(&regions));
    for (frame, matrices) in matrices.chunks_exact(joints).enumerate() {
        posed.turn(matrices);
        asked.frame(frame, &mut at, &mut posed, &mut near, &regions, &mut found);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cored(
    closed: &Figure,
    regions: Given<usize>,
    points: Given<[f64; 3]>,
    lines: Given<[usize; 3]>,
    radius: Given<f64>,
    cores: Given<[usize; 2]>,
    soft: Given<[usize; 2]>,
    matrices: Given<[[f64; 4]; 4]>,
    joints: usize,
    mut deep: Filled<[f64; 4]>,
) {
    let (mut posed, mut solid) = (Posed::new(&closed.surface), Solid::new(&closed.surface));
    let ([mut from, mut at], regions) = ([0; 2], held(&regions));
    for (frame, matrices) in matrices.chunks_exact(joints).enumerate() {
        posed.turn(matrices);
        solid.turn(&posed);
        for (n, set) in of(&cores, &mut from, frame) {
            let own = lines.iter().zip(radius.iter()).filter(|(line, _)| line[0] == set);
            let own = own.map(|([_, first, end], radius)| Core { points: &points[*first..*end], radius: *radius });
            let soft: Vec<&Region> = of(&soft, &mut at, n).map(|(_, region)| regions[region]).collect();
            let [sunk, pressed]: [Deep; 2] = solid.deepest(&mut posed, &own.collect::<Vec<_>>(), &soft);
            deep[n] = [sunk.metres, f64::from(sunk.point), pressed.metres, f64::from(pressed.point)];
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn threaded(
    closed: &Figure,
    matrices: Given<[[f64; 4]; 4]>,
    joints: usize,
    frames: Given<usize>,
    lines: Given<[[f64; 3]; 2]>,
    end: f64,
    mut deep: Filled<f64>,
) {
    let (mut posed, mut solid) = (Posed::new(&closed.surface), Solid::new(&closed.surface));
    let mut last = usize::MAX;
    for ((frame, line), deep) in frames.iter().zip(lines.iter()).zip(deep.iter_mut()) {
        if std::mem::replace(&mut last, *frame) != *frame {
            posed.turn(&matrices[frame * joints..][..joints]);
            solid.turn(&posed);
        }
        *deep = solid.threaded(&mut posed, line, end);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn alike(
    poses: Given<[f64; 4]>,
    frames: Given<[f64; 4]>,
    joints: usize,
    least: f64,
    mut out: Filled<usize>,
) {
    let mut kept: Vec<(usize, &[[f64; 4]])> = poses.chunks_exact(joints).enumerate().collect();
    let first = kept.len();
    for (n, (frame, out)) in frames.chunks_exact(joints).zip(out.iter_mut()).enumerate() {
        let mut best = (0.0, usize::MAX);
        for (own, held) in &kept {
            let turns =
                held.iter().zip(frame).map(|(a, b)| (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).abs());
            let mut alike = f64::INFINITY;
            for turn in turns {
                alike = lower(alike, turn);
                if alike <= best.0 {
                    break;
                }
            }
            if alike > best.0 {
                best = (alike, *own);
            }
        }
        if best.0 < least {
            best.1 = first + n;
            kept.push((first + n, frame));
        }
        *out = best.1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn touching(
    figure: &Figure,
    points: Given<[f64; 3]>,
    joints: Given<[usize; 4]>,
    weights: Given<[f64; 4]>,
    faces: Given<[usize; 3]>,
    pairs: Given<[usize; 2]>,
    limits: &[f64; 2],
) -> Box<Touching> {
    let rest = Rest { points: &points, joints: &joints, weights: &weights, cell: &[] };
    Box::new(Touching::new(&rest, &figure.surface, &faces, &pairs, *limits))
}

#[unsafe(no_mangle)]
pub extern "C" fn untouched(touching: Box<Touching>) {
    drop(touching);
}

#[unsafe(no_mangle)]
pub extern "C" fn crossed(figure: &Figure, touching: &Touching, matrices: Given<[[f64; 4]; 4]>, mut out: Filled<f64>) {
    each(figure, &matrices, &mut out, |posed, out| *out = touching.judge(posed, |_| {}));
}

#[unsafe(no_mangle)]
pub extern "C" fn crossing(
    figure: &Figure,
    touching: &Touching,
    matrices: Given<[[f64; 4]; 4]>,
    mut out: Filled<bool>,
) {
    let mut posed = Posed::new(&figure.surface);
    posed.turn(&matrices);
    touching.judge(&mut posed, |pair| out[pair] = true);
}

#[unsafe(no_mangle)]
pub extern "C" fn borne(
    figure: &Figure,
    regions: Given<usize>,
    masses: &Masses,
    rods: Given<[f64; 3]>,
    first: Given<usize>,
    asked: Given<[f64; 19]>,
    of: Given<i64>,
    runs: Given<[usize; 4]>,
    worlds: Given<[[f64; 4]; 4]>,
    matrices: Given<[[f64; 4]; 4]>,
    limits: &[f64; 4],
    mut out: Filled<[f64; 4]>,
) {
    let (mut posed, mut near) = (Posed::new(&figure.surface), Near::new(&figure.surface));
    let (joints, regions, mut speeds) = (worlds.len() / out.len().max(1), held(&regions), Vec::new());
    let [touch, stand, gravity, frames] = *limits;
    let limits = Limits { touch, stand, gravity, frames };
    let weighed = Weighed::of(masses, &rods, &worlds, joints);
    for [from, to, loops, still] in runs.iter() {
        let run = Run { from: *from, to: *to, loops: *loops != 0 };
        for frame in (*from..*to).filter(|frame| of[*frame] >= 0) {
            let own = frame * joints..(frame + 1) * joints;
            posed.turn(&matrices[own.clone()]);
            near.turn(&posed);
            let asked = &asked[span(&first, of[frame] as usize)];
            let mut own = Frame { posed: &mut posed, near: &mut near, regions: &regions, world: &worlds[own] };
            let places = own.places(asked, &limits);
            if places.points.is_empty() {
                continue;
            }
            let moved = (*still == 0).then(|| run.moving(&weighed, frame, limits.frames, &mut speeds));
            let ends = &weighed.ends[frame * weighed.many()..][..weighed.many()];
            let moving = moved.map(|[accel, turning]| Moving {
                accel,
                turning,
                points: ends,
                speeds: &speeds,
                shares: &weighed.shares,
            });
            let (off, way) = borne::borne(&places, &weighed.centres[frame], moving.as_ref(), &limits);
            let [x, z] = way.unwrap_or([0.0; 2]);
            out[frame] = [off, x, z, 1.0 + f64::from(u8::from(places.hung))];
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn borne_by(
    places: Given<[f64; 3]>,
    bars: Given<[f64; 4]>,
    faces: Given<[f64; 5]>,
    centre: &[f64; 3],
    moved: Given<[f64; 3]>,
    speeds: Given<[f64; 3]>,
    shares: Given<f64>,
    limits: &[f64; 4],
    mut out: Filled<f64>,
) -> f64 {
    let [touch, stand, gravity, frames] = *limits;
    let places = Places {
        points: places.to_vec(),
        bars: bars.iter().map(|[x, y, z, height]| Bar { at: [*x, *y, *z], height: *height }).collect(),
        faces: faces.iter().map(|[x, y, z, u, w]| Face { at: [*x, *y, *z], way: [*u, *w] }).collect(),
        hung: false,
    };
    let moving = moved.split_first_chunk().map(|([accel, turning], points)| Moving {
        accel: *accel,
        turning: *turning,
        points,
        speeds: &speeds,
        shares: &shares,
    });
    let limits = Limits { touch, stand, gravity, frames };
    let (off, way) = borne::borne(&places, centre, moving.as_ref(), &limits);
    out.copy_from_slice(&way.unwrap_or([0.0; 2]));
    off
}

#[unsafe(no_mangle)]
pub extern "C" fn feet(
    figure: &Figure,
    regions: Given<usize>,
    joints_of: Given<[usize; 4]>,
    offsets: Given<[[f64; 3]; 3]>,
    pelvis: usize,
    worlds: Given<[[f64; 4]; 4]>,
    matrices: Given<[[f64; 4]; 4]>,
    joints: usize,
    mut out: Filled<[f64; 10]>,
) {
    let (mut posed, mut near) = (Posed::new(&figure.surface), Near::new(&figure.surface));
    let (up, regions) = ([0.0, 1.0, 0.0], held(&regions));
    let feet = out.chunks_exact_mut(joints_of.len());
    for ((world, matrices), feet) in worlds.chunks_exact(joints).zip(matrices.chunks_exact(joints)).zip(feet) {
        posed.turn(matrices);
        near.turn(&posed);
        for (side, foot) in feet.iter_mut().enumerate() {
            let ([heel, ball, ankle, shin], [to_heel, to_ball, across]) = (joints_of[side], offsets[side]);
            let (heel, ball) = (put(&world[heel], &to_heel), put(&world[ball], &to_ball));
            let along = unit(&[ball[0] - heel[0], 0.0, ball[2] - heel[2]]);
            let (normal, way) = (cross(&up, &along), if side == 0 { 1.0 } else { -1.0 });
            let inward = [0, 1, 2].map(|k| world[pelvis][k][0] * way);
            let normal = if dot(&normal, &inward) >= 0.0 { normal } else { normal.map(|k| -k) };
            let turn = [0, 1, 2].map(|r| [0, 1, 2].map(|c| world[ankle][r][c]));
            let roll = lower(rotated(&turn, &across)[1].abs(), 1.0).asin().to_degrees();
            let knee = dot(&minus(&[0, 1, 2].map(|k| world[shin][k][3]), &heel), &normal);
            let [under, sole] = [0, 1].map(|k| near.lowest(&mut posed, regions[2 * side + k], &up)[1]);
            *foot = [heel[0], heel[1], heel[2], ball[0], ball[1], ball[2], under, roll, knee, sole];
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rested(
    figure: &Figure,
    region: &Region,
    matrices: Given<[[f64; 4]; 4]>,
    centre: &[f64; 3],
    touch: f64,
) -> f64 {
    let (mut posed, mut near) = (Posed::new(&figure.surface), Near::new(&figure.surface));
    let (mut touching, mut corners) = (Vec::new(), Vec::new());
    posed.turn(&matrices);
    near.turn(&posed);
    near.under(&mut posed, Some(region), &[0.0, 1.0, 0.0], touch, |[x, _, z]| touching.push([*x, *z]));
    hull(&mut touching, &mut corners);
    within(&corners, &[centre[0], centre[2]]).0
}
