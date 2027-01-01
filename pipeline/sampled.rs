mod figure;
mod handed;

use figure::{Turn, Vector, between, by, dot};
use handed::{Filled, Given};

fn eased(share: f64) -> f64 {
    share * share * (3.0 - 2.0 * share)
}

fn mixed(from: f64, to: f64, share: f64) -> f64 {
    from + share * (to - from)
}

fn passed(times: &[f64], at: f64) -> usize {
    times.partition_point(|time| *time <= at).clamp(1, times.len() - 1) - 1
}

#[derive(Clone, Copy)]
struct Moment {
    first: usize,
    last: usize,
    key: usize,
    gone: f64,
    clock: f64,
}

struct Keys<'a> {
    times: &'a [f64],
    turns: &'a [Turn],
    hinges: &'a [Vector],
}

impl Keys<'_> {
    fn turn(&self, key: usize, joint: usize) -> Turn {
        self.turns[key * self.hinges.len() + joint]
    }

    fn bent(&self, key: usize, joint: usize) -> f64 {
        let [x, y, z, w] = self.turn(key, joint);
        2.0 * (dot(&[x, y, z], &self.hinges[joint]) * w.signum()).atan2(w.abs())
    }

    fn blended<T: Copy>(&self, now: Moment, key: impl Fn(usize) -> T, between: fn(T, T, f64) -> T) -> T {
        let Moment { first, last, key: k, gone, clock } = now;
        if last == first + 1 {
            return between(key(first), key(last), gone);
        }
        let [from, to] = [self.times[k], self.times[k + 1]];
        let before = if k > first { self.times[k - 1] } else { 2.0 * from - to };
        let after = if k + 1 < last { self.times[k + 2] } else { 2.0 * to - from };
        let share = |a: f64, b: f64| (clock - a) / (b - a);
        let [here, next] = [key(k), key(k + 1)];
        let came = if k > first { key(k - 1) } else { here };
        let goes = if k + 1 < last { key(k + 2) } else { next };
        let middle = between(here, next, share(from, to));
        let first = between(between(came, here, share(before, from)), middle, share(before, to));
        let second = between(middle, between(next, goes, share(to, after)), share(from, after));
        between(first, second, share(from, to))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sampled(
    rate: f64,
    times: Given<f64>,
    stops: Given<usize>,
    turns: Given<[f64; 4]>,
    hinges: Given<[f64; 3]>,
    lifts: Given<f64>,
    hops: Given<f64>,
    mut out: Filled<[f64; 4]>,
    mut lift: Filled<f64>,
) {
    let keys = Keys { times: &times, turns: &turns, hinges: &hinges };
    let at_stops: Vec<f64> = stops.iter().map(|stop| times[*stop]).collect();
    for ((frame, out), lift) in out.chunks_exact_mut(hinges.len()).enumerate().zip(lift.iter_mut()) {
        let at = frame as f64 / rate;
        let run = passed(&at_stops, at);
        let (first, last) = (stops[run], stops[run + 1]);
        let share = |at: f64, from: usize, to: usize| ((at - times[from]) / (times[to] - times[from])).clamp(0.0, 1.0);
        let gone = eased(share(at, first, last));
        let clock = times[first] + gone * (times[last] - times[first]);
        let k = first + passed(&times[first..=last], clock);
        let now = Moment { first, last, key: k, gone, clock };
        for (joint, out) in out.iter_mut().enumerate() {
            *out = if hinges[joint] == [0.0; 3] {
                keys.blended(now, |key| keys.turn(key, joint), between)
            } else {
                by(&hinges[joint], keys.blended(now, |key| keys.bent(key, joint), mixed))
            };
        }
        let gone = if last == first + 1 { gone } else { (clock - times[k]) / (times[k + 1] - times[k]) };
        let up = share(at, k, k + 1);
        *lift = (1.0 - gone) * lifts[k] + gone * lifts[k + 1] + hops[k + 1] * 4.0 * up * (1.0 - up);
    }
}
