mod handed;

use handed::{Filled, Given, Shared, added_as_scipy_rounds};
use std::array::from_fn;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

const POSES: usize = 8;
const STEEPEST: f64 = 1.7320508075688772;
const ROUNDED: f64 = 1e-6;
const FEW: usize = 32;
const MANY: usize = 128;
const SOON: usize = 20_000;
const STILL: Way = [[0.0; POSES]; 3];

type Beam = [f64; POSES];
type Way = [Beam; 3];
type Posed = [f64; 3 * POSES];

#[derive(Clone, Copy)]
#[repr(C)]
struct Spring {
    a: usize,
    b: usize,
    length: f64,
    longer: f64,
    shorter: f64,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Wall {
    a: usize,
    b: usize,
    first: usize,
    last: usize,
    thick: f64,
    thinner: f64,
    thicker: f64,
}

#[repr(C)]
struct Part {
    of: usize,
    much: f64,
}

#[repr(C)]
struct Tie {
    own: usize,
    length: f64,
    rate: f64,
}

#[repr(C)]
struct Rise {
    own: usize,
    axis: usize,
    rate: f64,
}

#[repr(C)]
struct Spot {
    least: f64,
    most: f64,
    much: f64,
    lift: f64,
    trunk: f64,
}

#[repr(C)]
struct Cell {
    at: Beam,
    corner: [[f32; POSES]; 8],
}

#[repr(C)]
struct Press<'a> {
    point: Given<'a, usize>,
    face: Given<'a, [usize; 3]>,
    share: Given<'a, [f64; 3]>,
    fields: Given<'a, f32>,
    spots: Given<'a, Spot>,
    cells: Shared<'a, Cell>,
    until: Shared<'a, f64>,
    h: f64,
    spacing: f64,
    sink: f64,
    settled: f64,
    shape: [f64; 3],
    lo: [f64; 3],
}

#[repr(C)]
pub struct Sheet<'a> {
    points: usize,
    joints: usize,
    poses: usize,
    blocks: usize,
    stays: bool,
    moves: Given<'a, usize>,
    places: Given<'a, Posed>,
    springs: Given<'a, Spring>,
    cross: Given<'a, [usize; 3]>,
    walls: Given<'a, Wall>,
    fan: Given<'a, Part>,
    presses: Given<'a, Press<'a>>,
    ties: Given<'a, Tie>,
    theirs: Given<'a, Way>,
    rises: Given<'a, Rise>,
    least: Given<'a, Beam>,
    beside_first: Given<'a, usize>,
    beside: Given<'a, Part>,
    back_first: Given<'a, usize>,
    back: Given<'a, Part>,
    alike: Given<'a, f64>,
    given: Given<'a, f64>,
    fair: Given<'a, f64>,
    stay: Given<'a, f64>,
}

#[repr(C)]
pub struct State<'a> {
    pace: Given<'a, [f64; 2]>,
    may: Given<'a, bool>,
    w: Shared<'a, f64>,
    first: Shared<'a, f64>,
    second: Shared<'a, f64>,
    pulled: Shared<'a, f64>,
    x: Shared<'a, Way>,
    slope: Shared<'a, Way>,
    gone: Shared<'a, f64>,
}

struct Room {
    sum: Vec<Way>,
    settled: Vec<Way>,
    crossing: Vec<Way>,
    lined: Vec<[[f64; 3]; POSES]>,
    slope: Vec<f64>,
    back: Vec<f64>,
    way: Vec<f64>,
    odd: Vec<f64>,
    ordered: Vec<f64>,
}

impl Room {
    fn of(s: &Sheet) -> Self {
        let joints = || vec![0.0; s.joints];
        Self {
            sum: vec![STILL; s.points],
            settled: vec![STILL; s.points],
            crossing: vec![STILL; s.cross.len()],
            lined: vec![[[0.0; 3]; POSES]; s.blocks],
            slope: joints(),
            back: joints(),
            way: joints(),
            odd: joints(),
            ordered: joints(),
        }
    }
}

fn add(to: &mut Way, way: &Way) {
    for (to, way) in to.as_flattened_mut().iter_mut().zip(way.as_flattened()) {
        *to += way;
    }
}

fn take(to: &mut Way, way: &Way) {
    for (to, way) in to.as_flattened_mut().iter_mut().zip(way.as_flattened()) {
        *to -= way;
    }
}

fn weighed(sum: &mut [f64], way: &[f64], much: f64) {
    for (sum, way) in sum.iter_mut().zip(way) {
        *sum = added_as_scipy_rounds(*sum, *way, much);
    }
}

fn reached(s: &Sheet, i: usize, w: &[f64], b: usize, out: &mut Way) -> f64 {
    let places = &s.places[s.blocks * s.joints * i..][..s.blocks * s.joints];
    let mut at = [0.0; 3 * POSES];
    for (share, rows) in w.iter().zip(places.chunks_exact(s.blocks)) {
        if *share != 0.0 {
            at = from_fn(|k| added_as_scipy_rounds(at[k], rows[b][k], *share));
        }
    }
    let mut off = [0.0; POSES];
    for p in 0..POSES {
        let (u, v, z) = (at[3 * p] - out[0][p], at[3 * p + 1] - out[1][p], at[3 * p + 2] - out[2][p]);
        off[p] = u * u + v * v + z * z;
        for c in 0..3 {
            out[c][p] = at[3 * p + c];
        }
    }
    off.iter().fold(0.0, |far: f64, off| if *off > far { *off } else { far }).sqrt()
}

fn apart(a: &Way, b: &Way) -> Way {
    from_fn(|c| from_fn(|p| a[c][p] - b[c][p]))
}

fn sprung(springs: &[Spring], x: &[Way], slope: &mut [Way]) {
    for spring in springs {
        let (a, b, Spring { length, longer, shorter, .. }) = (&x[spring.a], &x[spring.b], *spring);
        let off = apart(a, b);
        let much: Beam = from_fn(|p| {
            let now = (off[0][p] * off[0][p] + off[1][p] * off[1][p] + off[2][p] * off[2][p] + 1e-12).sqrt();
            let change = now - length;
            (if change > 0.0 { longer } else { shorter }) * change / now
        });
        let way = off.map(|off| from_fn(|p| off[p] * much[p]));
        add(&mut slope[spring.a], &way);
        take(&mut slope[spring.b], &way);
    }
}

fn free_way(room: f64) -> f64 {
    (room - ROUNDED) / STEEPEST
}

fn looked_up(press: &Press, cell: &mut Cell, first: usize, last: usize, at: &Beam) {
    let (tall, wide) = (press.shape[2] as usize, press.shape[1] as usize * press.shape[2] as usize);
    let size = press.shape[0] as usize * wide;
    for p in 0..POSES {
        if at[p] != cell.at[p] {
            let begin = (first + p.min(last)) * size + at[p] as usize;
            let field = &press.fields[begin..begin + wide + tall + 2];
            for k in 0..4 {
                let near = (k & 1) * tall + (k >> 1);
                cell.corner[k][p] = field[near];
                cell.corner[4 + k][p] = field[wide + near] - field[near];
            }
            cell.at[p] = at[p];
        }
    }
}

fn pressed(
    press: &Press,
    spot: &Spot,
    cell: &mut Cell,
    (first, last): (usize, usize),
    x: &Way,
    out: &mut Way,
    settled: &mut Way,
) -> f64 {
    let step = [press.shape[1] * press.shape[2], press.shape[2], 1.0];
    let (mut within, mut at) = (STILL, [0.0; POSES]);
    for k in 0..3 {
        let (top, lo, by) = (press.shape[k] - 1.001, press.lo[k], step[k]);
        for p in 0..POSES {
            let u = (x[k][p] / press.h - lo - 0.5).max(0.0).min(top);
            let whole = u.trunc();
            within[k][p] = u - whole;
            at[p] += whole * by;
        }
    }
    if at != cell.at {
        looked_up(press, cell, first, last, &at);
    }
    let (mut much, mut more, mut room) = ([0.0; POSES], [0.0; POSES], [0.0; POSES]);
    let (mut rise, mut ab, mut cd) = ([0.0; POSES], [0.0; POSES], [0.0; POSES]);
    let Spot { least, most, much: share, lift, trunk } = *spot;
    let sinks = if share * press.sink != 0.0 { 0.0 } else { f64::INFINITY };
    let stands = if share * lift + trunk * press.settled != 0.0 { 0.0 } else { f64::INFINITY };
    let [a0, b0, c0, d0, ax, bx, cx, dx] = &cell.corner;
    let mut any = false;
    for p in 0..POSES {
        let [u, v, w] = [within[0][p], within[1][p], within[2][p]];
        let a = f64::from(a0[p]) + u * f64::from(ax[p]);
        let b = f64::from(b0[p]) + u * f64::from(bx[p]);
        let c = f64::from(c0[p]) + u * f64::from(cx[p]);
        let d = f64::from(d0[p]) + u * f64::from(dx[p]);
        ab[p] = b - a;
        cd[p] = d - c;
        let near = a + v * ab[p];
        rise[p] = c + v * cd[p] - near;
        let off = near + w * rise[p];
        let (under, over) = (least - off, off - most);
        much[p] = share * (lift * over.max(0.0) - press.sink * under.max(0.0));
        more[p] = trunk * (press.settled * over.max(0.0));
        any |= (much[p] != 0.0) | (more[p] != 0.0);
        room[p] = (sinks - under).min(stands - over);
    }
    if !any {
        return free_way(room[1..].iter().fold(room[0], |least, room| least.min(*room)));
    }
    for p in 0..POSES {
        let (v, w) = (within[1][p], within[2][p]);
        let (bax, dcx) = (f64::from(bx[p] - ax[p]), f64::from(dx[p] - cx[p]));
        ab[p] = ((1.0 - w) * ab[p] + w * cd[p]) / press.spacing;
        rise[p] /= press.spacing;
        cd[p] = ((1.0 - w) * (f64::from(ax[p]) + v * bax) + w * (f64::from(cx[p]) + v * dcx)) / press.spacing;
        out[0][p] = cd[p] * much[p];
        out[1][p] = ab[p] * much[p];
        out[2][p] = rise[p] * much[p];
    }
    if press.settled > 0.0 {
        for p in 0..POSES {
            settled[0][p] = cd[p] * more[p];
            settled[1][p] = ab[p] * more[p];
            settled[2][p] = rise[p] * more[p];
        }
    }
    f64::NEG_INFINITY
}

fn spread(face: [usize; 3], share: &[f64; 3], way: &Way, sum: &mut [Way]) {
    for (point, much) in face.into_iter().zip(share) {
        weighed(sum[point].as_flattened_mut(), way.as_flattened(), *much);
    }
}

fn gather(moves: &[usize], sum: &[Way], slope: &mut [Way]) {
    for i in moves {
        add(&mut slope[*i], &sum[*i]);
    }
}

fn carried(
    s: &Sheet,
    press: &Press,
    block: usize,
    (cells, until): (&mut [Cell], &mut [f64]),
    (x, gone): (&[Way], &[f64]),
    slope: &mut [Way],
    (sum, settled): (&mut [Way], &mut [Way]),
) {
    let poses = (block * POSES, (s.poses - 1 - block * POSES).min(POSES - 1));
    sum.fill(STILL);
    if press.settled > 0.0 {
        settled.fill(STILL);
    }
    let (of_points, of_faces) = cells.split_at_mut(press.point.len());
    let (until_points, until_faces) = until.split_at_mut(press.point.len());
    let (spot_points, spot_faces) = press.spots.split_at(press.point.len());
    for (((i, spot), cell), until) in press.point.iter().zip(spot_points).zip(of_points).zip(until_points) {
        if gone[*i] > *until {
            *until = gone[*i] + pressed(press, spot, cell, poses, &x[*i], &mut sum[*i], &mut settled[*i]);
        }
    }
    let faces = press.face.iter().zip(press.share.iter());
    for ((((face, much), spot), cell), until) in faces.zip(spot_faces).zip(of_faces).zip(until_faces) {
        let went = much[0] * gone[face[0]] + much[1] * gone[face[1]] + much[2] * gone[face[2]];
        if went <= *until {
            continue;
        }
        let [a, b, c] = face.map(|i| &x[i]);
        let (mut at, mut way, mut more) = (STILL, STILL, STILL);
        for k in 0..3 {
            for p in 0..POSES {
                let two = added_as_scipy_rounds(much[0] * a[k][p], b[k][p], much[1]);
                at[k][p] = added_as_scipy_rounds(two, c[k][p], much[2]);
            }
        }
        *until = went + pressed(press, spot, cell, poses, &at, &mut way, &mut more);
        if *until > f64::NEG_INFINITY {
            continue;
        }
        spread(*face, much, &way, sum);
        if press.settled > 0.0 {
            spread(*face, much, &more, settled);
        }
    }
    gather(&s.moves, sum, slope);
    if press.settled > 0.0 {
        gather(&s.moves, settled, slope);
    }
}

fn thickened(s: &Sheet, x: &[Way], crossing: &mut [Way], sum: &mut [Way]) {
    for (corners, out) in s.cross.iter().zip(crossing.iter_mut()) {
        let [a, b, c] = corners.map(|i| &x[i]);
        let (u, v) = (apart(b, a), apart(c, a));
        *out = [(1, 2), (2, 0), (0, 1)].map(|(i, j)| from_fn(|p| u[i][p] * v[j][p] - u[j][p] * v[i][p]));
    }
    sum.fill(STILL);
    for wall in s.walls.iter() {
        let (a, b, Wall { thick, thinner, thicker, .. }) = (&x[wall.a], &x[wall.b], *wall);
        let mut out = STILL;
        for part in &s.fan[wall.first..wall.last] {
            let way = &crossing[part.of];
            out = from_fn(|c| from_fn(|p| added_as_scipy_rounds(out[c][p], way[c][p], part.much)));
        }
        let [u, v, w] = apart(a, b);
        let much: Beam = from_fn(|p| {
            let change = added_as_scipy_rounds(u[p] * out[0][p], w[p], out[2][p]) + v[p] * out[1][p] - thick;
            (if change < 0.0 { thinner } else { thicker }) * change
        });
        out = out.map(|out| from_fn(|p| out[p] * much[p]));
        add(&mut sum[wall.a], &out);
        take(&mut sum[wall.b], &out);
    }
}

fn tied(ties: &[Tie], theirs: &[Way], x: &[Way], slope: &mut [Way]) {
    for (tie, to) in ties.iter().zip(theirs) {
        let (a, out) = (&x[tie.own], &mut slope[tie.own]);
        for p in 0..POSES {
            let (u, v, w) = (a[0][p] - to[0][p], a[1][p] - to[1][p], a[2][p] - to[2][p]);
            let now = (u * u + v * v + w * w + 1e-12).sqrt();
            let much = tie.rate * (now - tie.length) / now;
            out[0][p] += much * u;
            out[1][p] += much * v;
            out[2][p] += much * w;
        }
    }
}

fn risen(rises: &[Rise], least: &[Beam], x: &[Way], slope: &mut [Way]) {
    for (rise, least) in rises.iter().zip(least) {
        let (at, out) = (&x[rise.own][rise.axis], &mut slope[rise.own][rise.axis]);
        for p in 0..POSES {
            out[p] -= rise.rate * (least[p] - at[p]).max(0.0);
        }
    }
}

fn across(alike: &[f64], way: &[f64], out: &mut [f64], odd: &mut [f64]) {
    let joints = way.len();
    let row = |k: usize| &alike[k * joints..][..joints];
    out.fill(0.0);
    odd.fill(0.0);
    for begin in (0..joints).step_by(8) {
        for n in [6, 4, 2, 0] {
            let k = begin + if joints - begin >= 8 { n } else { 6 - n };
            if k < joints {
                weighed(out, row(k), way[k]);
            }
            if k + 1 < joints {
                weighed(odd, row(k + 1), way[k + 1]);
            }
        }
    }
    for (out, odd) in out.iter_mut().zip(odd) {
        *out += *odd;
    }
}

fn swept<const JOINTS: usize, const WIDE: usize>(to: [&[f64]; JOINTS], slope: &[f64], lane: &mut [[f64; 2]; JOINTS]) {
    let slope = slope.as_chunks::<WIDE>().0;
    let to = to.map(|to| &to.as_chunks::<WIDE>().0[..slope.len()]);
    for (r, slope) in slope.iter().enumerate() {
        for (lane, to) in lane.iter_mut().zip(&to) {
            for (e, slope) in slope.iter().enumerate() {
                lane[e % 2] = added_as_scipy_rounds(lane[e % 2], to[r][e], *slope);
            }
        }
    }
}

fn turned<const JOINTS: usize>(places: &[f64], wide: usize, slope: &[f64], out: &mut [f64]) -> usize {
    let (rows, mut lane) = (slope.len(), [[0.0; 2]; JOINTS]);
    let (last, fours) = (rows - 2 + rows % 2, (rows - 1) / 4 * 4);
    let to: [&[f64]; JOINTS] = from_fn(|j| &places[j * wide..][..rows]);
    swept::<JOINTS, 4>(to.map(|to| &to[..fours]), &slope[..fours], &mut lane);
    swept::<JOINTS, 2>(to.map(|to| &to[fours..last]), &slope[fours..last], &mut lane);
    for ((lane, to), out) in lane.iter_mut().zip(&to).zip(&mut out[..JOINTS]) {
        for r in last..rows {
            lane[(r + rows) % 2] += to[r] * slope[r];
        }
        *out = lane[0] + lane[1];
    }
    JOINTS
}

fn gathered(s: &Sheet, i: usize, slope: &[Way], lined: &mut [[[f64; 3]; POSES]], out: &mut [f64]) {
    for (b, lined) in lined.iter_mut().enumerate() {
        let way = &slope[b * s.points + i];
        *lined = from_fn(|p| from_fn(|c| way[c][p]));
    }
    let (wide, slope) = (3 * POSES * s.blocks, &lined.as_flattened().as_flattened()[..3 * s.poses]);
    let places = s.places[s.blocks * s.joints * i..][..s.blocks * s.joints].as_flattened();
    let mut j = 0;
    while j < s.joints {
        let turned = match s.joints - j {
            8.. => turned::<8>,
            4.. => turned::<4>,
            _ => turned::<1>,
        };
        j += turned(&places[j * wide..], wide, slope, &mut out[j..]);
    }
}

fn mean_square(slope: &[f64]) -> f64 {
    let (eights, rest) = slope.as_chunks::<8>();
    let mut sum = 0.0;
    if !eights.is_empty() {
        let mut r = [0.0; 8];
        for eight in eights {
            for (r, slope) in r.iter_mut().zip(eight) {
                *r += slope * slope;
            }
        }
        sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    }
    rest.iter().fold(sum, |sum, slope| sum + slope * slope) / slope.len() as f64
}

fn onto_simplex(may: &[bool], w: &mut [f64], ordered: &mut [f64]) {
    for (j, (may, w)) in may.iter().zip(w.iter_mut()).enumerate() {
        if !*may {
            *w = -1e3;
        }
        let mut k = j;
        while k > 0 && ordered[k - 1] < *w {
            ordered[k] = ordered[k - 1];
            k -= 1;
        }
        ordered[k] = *w;
    }
    let (mut sum, mut count) = (0.0, 0);
    for (j, ordered) in ordered.iter_mut().enumerate() {
        sum += *ordered;
        count += usize::from(*ordered * (j + 1) as f64 > sum - 1.0);
        *ordered = sum - 1.0;
    }
    let over = ordered[count - 1] / count as f64;
    for w in w {
        *w = if *w - over > 0.0 { *w - over } else { 0.0 };
    }
}

fn stepped(
    s: &Sheet,
    i: usize,
    (slopes, pulled, may): (&[Way], &[f64], &[bool]),
    (w, first, second): (&mut [f64], &mut [f64], &mut f64),
    pace: &[f64; 2],
    room: &mut Room,
) {
    let (joints, own) = (s.joints, s.joints * i);
    let Room { lined, slope, back, way, odd, ordered, .. } = room;
    gathered(s, i, slopes, lined, slope);
    back.fill(0.0);
    for part in &s.back[s.back_first[i]..s.back_first[i + 1]] {
        weighed(back, &pulled[joints * part.of..][..joints], part.much);
    }
    for ((slope, pulled), back) in slope.iter_mut().zip(&pulled[own..]).zip(back.iter()) {
        *slope = *slope / s.poses as f64 + 2.0 * (pulled - back);
    }
    if s.stays {
        for ((way, w), given) in way.iter_mut().zip(w.iter()).zip(&s.given[own..]) {
            *way = w - given;
        }
        across(&s.alike[joints * own..][..joints * joints], way, back, odd);
        for (slope, back) in slope.iter_mut().zip(back.iter()) {
            *slope += s.stay[i] * back;
        }
    }
    *second = 0.99 * *second + 0.01 * mean_square(slope);
    let by = (*second / pace[1]).sqrt() + 1e-10;
    for ((w, first), slope) in w.iter_mut().zip(first).zip(slope.iter()) {
        *first = 0.9 * *first + 0.1 * slope;
        *w -= pace[0] * *first / by;
    }
    onto_simplex(&may[own..], w, ordered);
}

fn evened(s: &Sheet, i: usize, w: &[f64], out: &mut [f64], way: &mut [f64], odd: &mut [f64]) {
    let (joints, own) = (s.joints, s.joints * i);
    way.fill(0.0);
    for part in &s.beside[s.beside_first[i]..s.beside_first[i + 1]] {
        weighed(way, &w[joints * part.of..][..joints], part.much);
    }
    for (way, w) in way.iter_mut().zip(&w[own..]) {
        *way = w - *way;
    }
    across(&s.alike[joints * own..][..joints * joints], way, out, odd);
    for out in out {
        *out *= s.fair[i];
    }
}

fn pieces(s: &Sheet, phase: usize) -> usize {
    let shared = |many: usize, each: usize| many.div_ceil(each).max(1);
    match phase {
        0 => shared(s.points, FEW),
        odd if odd % 2 == 1 => s.blocks + shared(s.points, MANY),
        _ => shared(s.moves.len(), FEW),
    }
}

fn pull_a_block(s: &Sheet, now: &State, b: usize, room: &mut Room) {
    let from = b * s.points;
    let (x, gone, slope) = unsafe {
        (
            &now.x.while_nobody_writes()[from..][..s.points],
            &now.gone.while_nobody_writes()[from..][..s.points],
            now.slope.part_of_this_thread_alone(from, s.points),
        )
    };
    slope.fill(STILL);
    sprung(&s.springs, x, slope);
    for press in s.presses.iter() {
        let each = press.spots.len();
        let kept = unsafe {
            (
                press.cells.part_of_this_thread_alone(b * each, each),
                press.until.part_of_this_thread_alone(b * each, each),
            )
        };
        carried(s, press, b, kept, (x, gone), slope, (&mut room.sum, &mut room.settled));
    }
    if !s.ties.is_empty() {
        tied(&s.ties, &s.theirs[b * s.ties.len()..], x, slope);
    }
    if !s.rises.is_empty() {
        risen(&s.rises, &s.least[b * s.rises.len()..], x, slope);
    }
    thickened(s, x, &mut room.crossing, &mut room.sum);
    gather(&s.moves, &room.sum, slope);
}

fn even_out(s: &Sheet, now: &State, i: usize, room: &mut Room) {
    let (w, out) =
        unsafe { (now.w.while_nobody_writes(), now.pulled.part_of_this_thread_alone(s.joints * i, s.joints)) };
    evened(s, i, w, out, &mut room.way, &mut room.odd);
}

fn step(s: &Sheet, now: &State, i: usize, pace: Option<&[f64; 2]>, room: &mut Room) {
    let (joints, own) = (s.joints, s.joints * i);
    let w = unsafe { now.w.part_of_this_thread_alone(own, joints) };
    if let Some(pace) = pace {
        let (held, first, second) = unsafe {
            (
                (now.slope.while_nobody_writes(), now.pulled.while_nobody_writes(), &*now.may),
                now.first.part_of_this_thread_alone(own, joints),
                &mut now.second.part_of_this_thread_alone(i, 1)[0],
            )
        };
        stepped(s, i, held, (w, first, second), pace, room);
    }
    for b in 0..s.blocks {
        let at = b * s.points + i;
        let (x, gone) = unsafe {
            (&mut now.x.part_of_this_thread_alone(at, 1)[0], &mut now.gone.part_of_this_thread_alone(at, 1)[0])
        };
        *gone += reached(s, i, w, b, x);
    }
}

fn piece(s: &Sheet, now: &State, phase: usize, k: usize, room: &mut Room) {
    if phase == 0 {
        (k * FEW..s.points.min((k + 1) * FEW)).for_each(|i| step(s, now, i, None, room));
    } else if phase.is_multiple_of(2) {
        let pace = Some(&now.pace[phase / 2 - 1]);
        s.moves.iter().skip(k * FEW).take(FEW).for_each(|i| step(s, now, *i, pace, room));
    } else if k < s.blocks {
        pull_a_block(s, now, k, room);
    } else {
        let from = (k - s.blocks) * MANY;
        (from..s.points.min(from + MANY)).for_each(|i| even_out(s, now, i, room));
    }
}

#[derive(Default)]
struct Turns {
    begun: usize,
    done: usize,
}

pub struct Crew<'a> {
    sheet: &'a Sheet<'a>,
    now: &'a State<'a>,
    turns: Mutex<Turns>,
    next: Condvar,
    phase: AtomicUsize,
}

impl Crew<'_> {
    fn work(&self) {
        let (s, now, mut room) = (self.sheet, self.now, Room::of(self.sheet));
        let mut turns = self.turns.lock().unwrap();
        loop {
            let phase = self.phase.load(Ordering::Acquire);
            if phase > 2 * now.pace.len() {
                return;
            }
            let all = pieces(s, phase);
            if turns.begun == all {
                drop(turns);
                (0..SOON).take_while(|_| self.phase.load(Ordering::Acquire) == phase).for_each(drop);
                turns = self.turns.lock().unwrap();
                turns = self.next.wait_while(turns, |_| self.phase.load(Ordering::Acquire) == phase).unwrap();
                continue;
            }
            let k = turns.begun;
            turns.begun += 1;
            drop(turns);
            piece(s, now, phase, k, &mut room);
            turns = self.turns.lock().unwrap();
            turns.done += 1;
            if turns.done == all {
                *turns = Turns::default();
                self.phase.store(phase + 1, Ordering::Release);
                self.next.notify_all();
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn crewed<'a>(sheet: &'a Sheet<'a>, now: &'a State<'a>) -> Box<Crew<'a>> {
    Box::new(Crew { sheet, now, turns: Mutex::default(), next: Condvar::new(), phase: AtomicUsize::new(0) })
}

#[unsafe(no_mangle)]
pub extern "C" fn work(crew: &Crew) {
    crew.work();
}

#[unsafe(no_mangle)]
pub extern "C" fn dismissed(crew: Box<Crew>) {
    drop(crew);
}

#[unsafe(no_mangle)]
pub extern "C" fn posed(
    first: Given<i32>,
    column: Given<i32>,
    value: Given<f64>,
    at: Given<[f64; 3]>,
    matrices: Given<[[f64; 4]; 4]>,
    mut out: Filled<[f64; 3]>,
) {
    for ((span, at), out) in first.windows(2).zip(at.iter()).zip(out.iter_mut()) {
        let span = span[0] as usize..span[1] as usize;
        *out = [0.0; 3];
        for (column, value) in column[span.clone()].iter().zip(&value[span]) {
            for (out, row) in out.iter_mut().zip(&matrices[*column as usize]) {
                *out += value * (added_as_scipy_rounds(row[0] * at[0], row[2], at[2]) + row[1] * at[1] + row[3]);
            }
        }
    }
}
