mod handed;

use handed::{Filled, Given, higher};
use std::array::from_fn;
use std::f64::consts::PI;

const SHORTEST: f64 = 1e-9;
const UNTURNED: f64 = 1e-12;
const HALF_A_TURN: f64 = 1e-6;
const NEAR: i32 = 6;

type Way = [f64; 3];
type Turn = [Way; 3];

#[repr(C)]
pub struct Lines<'a> {
    pub point_joint: Given<'a, i64>,
    pub point_offset: Given<'a, [f64; 3]>,
    pub segments: Given<'a, [i64; 3]>,
    pub wind_segment: Given<'a, i64>,
    pub wind_joint: Given<'a, i64>,
    pub parents: Given<'a, i64>,
    pub radius: Given<'a, f64>,
    pub drum: Given<'a, bool>,
    pub wind_way: Given<'a, [f64; 3]>,
    pub wind_rest: Given<'a, f64>,
    pub wind_sense: Given<'a, f64>,
    pub share_of: Given<'a, f64>,
    pub shared: Given<'a, i64>,
    pub acts_on: Given<'a, i64>,
    pub acts_for: Given<'a, i64>,
}

#[repr(C)]
pub struct Turns<'a> {
    pub taken: Given<'a, bool>,
    pub slides: Given<'a, bool>,
    pub joint: Given<'a, i64>,
    pub collarbone: Given<'a, i64>,
    pub reaches: Given<'a, [f64; 3]>,
    pub below: Given<'a, bool>,
}

fn add(a: Way, b: Way) -> Way {
    from_fn(|k| a[k] + b[k])
}

fn apart(a: Way, b: Way) -> Way {
    from_fn(|k| a[k] - b[k])
}

fn times(much: f64, a: Way) -> Way {
    from_fn(|k| much * a[k])
}

fn back(a: Way) -> Way {
    from_fn(|k| -a[k])
}

fn dot(a: Way, b: Way) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: Way) -> f64 {
    dot(a, a).sqrt()
}

fn cross(a: Way, b: Way) -> Way {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

struct Place {
    turn: Turn,
    at: Way,
}

fn placed(world: &[f64], joint: i64) -> Place {
    let own = &world[joint as usize * 16..][..16];
    Place { turn: from_fn(|r| from_fn(|c| own[r * 4 + c])), at: from_fn(|r| own[r * 4 + 3]) }
}

fn turned(turn: &Turn, way: Way) -> Way {
    from_fn(|r| dot(turn[r], way))
}

fn moved(world: &[f64], joint: i64, offset: Way) -> Way {
    let own = placed(world, joint);
    add(turned(&own.turn, offset), own.at)
}

fn turn_from(above: &Turn, own: &Turn) -> (Way, f64) {
    let r: Turn = from_fn(|i| from_fn(|j| above[0][i] * own[0][j] + above[1][i] * own[1][j] + above[2][i] * own[2][j]));
    let twice = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let (size, along) = (norm(twice), r[0][0] + r[1][1] + r[2][2] - 1.0);
    let angle = size.atan2(along);
    if size < HALF_A_TURN && along < 0.0 {
        return (axis_of_half_a_turn(&r, along / 2.0, twice), angle);
    }
    let least = higher(size, UNTURNED);
    (from_fn(|k| twice[k] / least), angle)
}

fn axis_of_half_a_turn(r: &Turn, cosine: f64, twice: Way) -> Way {
    let along = |i: usize| -> Way { from_fn(|j| (r[i][j] + r[j][i]) / 2.0 - if i == j { cosine } else { 0.0 }) };
    let most = (0..3).fold(0, |most, k| if r[k][k] > r[most][most] { k } else { most });
    let way = along(most);
    let size = norm(way).copysign(dot(way, twice));
    from_fn(|k| way[k] / size)
}

fn about(axis: Way, angle: f64, v: Way) -> Way {
    let (sine, cosine) = angle.sin_cos();
    let (round, along) = (cross(axis, v), (1.0 - cosine) * dot(axis, v));
    from_fn(|k| cosine * v[k] + sine * round[k] + along * axis[k])
}

fn of_share(axis: Way, angle: f64, share: f64, moment: Way) -> Way {
    let along = times(dot(axis, moment), axis);
    let half = higher(angle / 2.0, SHORTEST);
    let size = (share * half).sin() / half.sin();
    add(times(share, along), times(size, about(axis, (1.0 - share) * half, apart(moment, along))))
}

fn between(x: Way, y: Way) -> (f64, Way, Way) {
    let cosine = dot(x, y);
    let sine = norm(cross(x, y));
    let over = higher(sine, SHORTEST);
    let toward = |x: Way, y: Way| from_fn(|k| (cosine * x[k] - y[k]) / over);
    (sine.atan2(cosine), toward(x, y), toward(y, x))
}

struct Segment {
    a: Way,
    b: Way,
}

struct Wind {
    way: Way,
    near: f64,
}

impl Lines<'_> {
    fn ends(&self, world: &[f64]) -> Vec<Segment> {
        let at = |point: i64| {
            let point = point as usize;
            moved(world, self.point_joint[point], self.point_offset[point])
        };
        self.segments.iter().map(|[_, a, b]| Segment { a: at(*a), b: at(*b) }).collect()
    }

    fn way(&self, world: &[f64], w: usize) -> Wind {
        let joint = self.wind_joint[w];
        let above = placed(world, self.parents[joint as usize]).turn;
        let (axis, angle) = turn_from(&above, &placed(world, joint).turn);
        let way = self.wind_way[w];
        let (sine, cosine) = (angle / 2.0).sin_cos();
        let turn = 2.0 * (sine * dot(axis, way)).atan2(cosine);
        let side = if self.drum[w] { way } else { about(axis, angle / 2.0, way) };
        Wind { way: turned(&above, side), near: self.wind_rest[w] + self.wind_sense[w] * turn }
    }

    fn spokes(&self, world: &[f64], segments: &[Segment], w: usize) -> (Way, Way) {
        let own = &segments[self.wind_segment[w] as usize];
        let middle = placed(world, self.wind_joint[w]).at;
        (apart(own.a, middle), apart(own.b, middle))
    }
}

struct Wound {
    length: f64,
    grows_u: Way,
    grows_v: Way,
    by_side: Way,
}

#[inline(always)]
fn wound<const GROWS: bool>(u: Way, v: Way, wind: &Wind, radius: f64, drum: bool) -> Wound {
    let Wind { way, near } = *wind;
    let axis = if drum { way } else { [0.0; 3] };
    let (along_u, along_v) = (dot(u, axis), dot(v, axis));
    let (fu, fv) = (apart(u, times(along_u, axis)), apart(v, times(along_v, axis)));
    let (a, b) = (higher(norm(fu), SHORTEST), higher(norm(fv), SHORTEST));
    let (eu, ev): (Way, Way) = (from_fn(|k| fu[k] / a), from_fn(|k| fv[k] / b));
    let (short, mut turn_u, mut turn_v) = between(eu, ev);
    let (mut angle, mut behind, mut side) = (short, 0.0, [0.0; 3]);
    if drum {
        let turned = dot(cross(eu, ev), axis).atan2(dot(eu, ev));
        let off = (turned - near + PI).rem_euclid(2.0 * PI) - PI;
        let other = off.abs() > PI / 2.0;
        angle = near + if other { PI.copysign(off) - off } else { off };
        let sign = if other { -1.0 } else { 1.0 };
        (turn_u, turn_v) = (times(sign, cross(eu, axis)), times(sign, cross(axis, ev)));
    } else {
        let ((first, over_u, side_u), (second, over_v, side_v)) = (between(eu, way), between(ev, way));
        behind = if first + second > PI { 2.0 } else { 0.0 };
        angle += behind * (first + second - PI);
        (turn_u, turn_v) = (add(turn_u, times(behind, over_u)), add(turn_v, times(behind, over_v)));
        side = add(side_u, side_v);
    }
    let radius = radius * ((radius / a).powi(NEAR) + (radius / b).powi(NEAR) + 1.0).powf(-1.0 / f64::from(NEAR));
    let (by_u, by_v) = (radius / a, radius / b);
    let round = angle - by_u.acos() - by_v.acos();
    let touches = round > 0.0;
    let cosine = angle.cos();
    let chord = higher(higher(a * a + b * b - 2.0 * a * b * cosine, 0.0).sqrt(), SHORTEST);
    let (up, down) = ((1.0 - by_u * by_u).sqrt(), (1.0 - by_v * by_v).sqrt());
    let flat = if touches { a * up + b * down + radius * round } else { chord };
    let length = higher(flat.hypot(along_v - along_u), SHORTEST);
    let mut out = Wound { length, grows_u: [0.0; 3], grows_v: [0.0; 3], by_side: [0.0; 3] };
    if GROWS {
        let out_u = if touches { up + round * by_u.powi(NEAR + 1) } else { (a - b * cosine) / chord };
        let out_v = if touches { down + round * by_v.powi(NEAR + 1) } else { (b - a * cosine) / chord };
        let lever = if touches { radius } else { a * b * angle.sin() / chord };
        let (flat_share, along_share) = (flat / length, (along_v - along_u) / length);
        let lengthwise = times(along_share, axis);
        out.grows_u = apart(times(flat_share, add(times(out_u, eu), times(lever / a, turn_u))), lengthwise);
        out.grows_v = add(times(flat_share, add(times(out_v, ev), times(lever / b, turn_v))), lengthwise);
        out.by_side = times(lever * behind, side);
    }
    out
}

#[unsafe(no_mangle)]
pub extern "C" fn lengths(lines: &Lines, worlds: Given<f64>, joints: usize, strands: usize, mut out: Filled<f64>) {
    for (world, out) in worlds.chunks_exact(joints * 16).zip(out.chunks_exact_mut(strands)) {
        let segments = lines.ends(world);
        out.fill(0.0);
        for (segment, [strand, _, _]) in segments.iter().zip(lines.segments.iter()) {
            out[*strand as usize] += norm(apart(segment.b, segment.a));
        }
        for (w, &segment) in lines.wind_segment.iter().enumerate() {
            let segment = segment as usize;
            let (u, v) = lines.spokes(world, &segments, w);
            let past = wound::<false>(u, v, &lines.way(world, w), lines.radius[w], lines.drum[w]).length;
            out[lines.segments[segment][0] as usize] += past - norm(apart(segments[segment].b, segments[segment].a));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn wound_once(
    u: &[f64; 3],
    v: &[f64; 3],
    way: &[f64; 3],
    near: f64,
    radius: f64,
    drum: bool,
    mut out: Filled<f64>,
) {
    let found = wound::<true>(*u, *v, &Wind { way: *way, near }, radius, drum);
    let grown = [found.grows_u, found.grows_v, found.by_side];
    out[0] = found.length;
    out[1..].copy_from_slice(grown.as_flattened());
}

fn acting(lines: &Lines, world: &[f64]) -> (Vec<Way>, Vec<Way>) {
    let segments = lines.ends(world);
    let (many, winds) = (segments.len(), lines.wind_segment.len());
    let along: Vec<Way> = segments
        .iter()
        .map(|own| {
            let way = apart(own.b, own.a);
            let length = higher(norm(way), SHORTEST);
            from_fn(|k| way[k] / length)
        })
        .collect();
    let entries = 2 * many + 4 * winds + lines.shared.len();
    let (mut force, mut moment) = (vec![[0.0; 3]; entries], vec![[0.0; 3]; entries]);
    let mut pulls = |i: usize, at: Way, by: Way| (force[i], moment[i]) = (by, cross(at, by));
    for (i, (segment, way)) in segments.iter().zip(&along).enumerate() {
        pulls(i, segment.a, *way);
        pulls(many + i, segment.b, back(*way));
    }
    let mut pressed = Vec::with_capacity(winds);
    for (w, &segment) in lines.wind_segment.iter().enumerate() {
        let segment = segment as usize;
        let (u, v) = lines.spokes(world, &segments, w);
        let wind = lines.way(world, w);
        let found = wound::<true>(u, v, &wind, lines.radius[w], lines.drum[w]);
        let (at_a, at_b, by_side) = (back(found.grows_u), back(found.grows_v), back(found.by_side));
        let (own, straight) = (&segments[segment], along[segment]);
        pulls(2 * many + w, own.a, apart(at_a, straight));
        pulls(2 * many + winds + w, own.b, add(at_b, straight));
        let press = back(add(cross(own.a, at_a), cross(own.b, at_b)));
        pressed.push((back(add(at_a, at_b)), press, cross(wind.way, by_side)));
    }
    let from = 2 * many + 2 * winds;
    for (w, (push, press, held)) in pressed.into_iter().enumerate() {
        (force[from + w], moment[from + w]) = (push, apart(press, held));
        moment[from + winds + w] = held;
    }
    let from = from + 2 * winds;
    for (k, &some) in lines.shared.iter().enumerate() {
        let some = some as usize;
        let joint = lines.acts_on[some];
        let above = placed(world, lines.parents[joint as usize]).turn;
        let own = placed(world, joint);
        let (axis, angle) = turn_from(&above, &own.turn);
        let about = apart(moment[some], cross(own.at, force[some]));
        let kept = of_share(turned(&above, axis), angle, lines.share_of[some], about);
        (force[from + k], moment[from + k]) = (force[some], apart(moment[some], kept));
        (force[some], moment[some]) = ([0.0; 3], kept);
    }
    (force, moment)
}

#[unsafe(no_mangle)]
pub extern "C" fn pulls(lines: &Lines, world: Given<f64>, mut force: Filled<[f64; 3]>, mut moment: Filled<[f64; 3]>) {
    let found = acting(lines, &world);
    force.copy_from_slice(&found.0);
    moment.copy_from_slice(&found.1);
}

#[unsafe(no_mangle)]
pub extern "C" fn arms(
    lines: &Lines,
    turns: &Turns,
    world: Given<f64>,
    axes: Given<[f64; 3]>,
    centres: Given<[f64; 3]>,
    strands: usize,
    mut out: Filled<f64>,
) {
    let (force, moment) = acting(lines, &world);
    let joints = lines.parents.len();
    for (i, out) in out.chunks_exact_mut(strands).enumerate().filter(|(i, _)| turns.taken[*i]) {
        let (u, joint) = (axes[i], turns.joint[i] as usize);
        let (slides, arm) = (turns.slides[i], cross(u, centres[i]));
        let below = &turns.below[joint * joints..][..joints];
        let blade = (turns.collarbone[i] >= 0).then(|| {
            let root = placed(&world, turns.collarbone[i]).at;
            let tip = moved(&world, turns.joint[i], turns.reaches[i]);
            let goes = if slides { u } else { cross(u, apart(tip, centres[i])) };
            let span = apart(tip, root);
            let square = dot(span, span);
            let turn: Way = cross(span, goes).map(|x| x / square);
            (turns.collarbone[i], turn, cross(turn, root))
        });
        out.fill(0.0);
        let acting = force.iter().zip(&moment).zip(lines.acts_on.iter().zip(lines.acts_for.iter()));
        for ((force, moment), (&on, &strand)) in acting {
            out[strand as usize] += match blade {
                Some((collarbone, turn, past)) if on == collarbone => dot(*moment, turn) - dot(*force, past),
                _ if !below[on as usize] => 0.0,
                _ if slides => dot(*force, u),
                _ => dot(*moment, u) - dot(*force, arm),
            };
        }
    }
}
