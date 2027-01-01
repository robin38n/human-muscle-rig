mod figure;
mod handed;

use figure::{Turn, between, on_the_way};
use handed::{Filled, Given};

fn eased(share: f64) -> f64 {
    share * share * (3.0 - 2.0 * share)
}

fn passed(times: &[f64], at: f64) -> usize {
    times.partition_point(|time| *time <= at).clamp(1, times.len() - 1) - 1
}

struct Keys<'a> {
    times: &'a [f64],
    turns: &'a [Turn],
    hinges: &'a [bool],
}

impl Keys<'_> {
    fn turn(&self, key: usize, joint: usize) -> Turn {
        let turn = self.turns[key * self.hinges.len() + joint];
        if self.hinges[joint] && turn[3] < 0.0 { turn.map(|x| -x) } else { turn }
    }

    fn way(&self, joint: usize) -> fn(Turn, Turn, f64) -> Turn {
        if self.hinges[joint] { on_the_way } else { between }
    }

    fn through(&self, k: usize, first: usize, last: usize, clock: f64, out: &mut [Turn]) {
        let [from, to] = [self.times[k], self.times[k + 1]];
        let before = if k > first { self.times[k - 1] } else { 2.0 * from - to };
        let after = if k + 1 < last { self.times[k + 2] } else { 2.0 * to - from };
        let share = |a: f64, b: f64| (clock - a) / (b - a);
        for (joint, out) in out.iter_mut().enumerate() {
            let between = self.way(joint);
            let [here, next] = [k, k + 1].map(|key| self.turn(key, joint));
            let came = if k > first { self.turn(k - 1, joint) } else { here };
            let goes = if k + 1 < last { self.turn(k + 2, joint) } else { next };
            let middle = between(here, next, share(from, to));
            let first = between(between(came, here, share(before, from)), middle, share(before, to));
            let second = between(middle, between(next, goes, share(to, after)), share(from, after));
            *out = between(first, second, share(from, to));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn sampled(
    rate: f64,
    times: Given<f64>,
    stops: Given<usize>,
    turns: Given<[f64; 4]>,
    hinges: Given<bool>,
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
        let (k, gone) = if last == first + 1 {
            for (joint, out) in out.iter_mut().enumerate() {
                *out = keys.way(joint)(keys.turn(first, joint), keys.turn(last, joint), gone);
            }
            (first, gone)
        } else {
            let clock = times[first] + gone * (times[last] - times[first]);
            let k = first + passed(&times[first..=last], clock);
            keys.through(k, first, last, clock, out);
            (k, (clock - times[k]) / (times[k + 1] - times[k]))
        };
        let up = share(at, k, k + 1);
        *lift = (1.0 - gone) * lifts[k] + gone * lifts[k + 1] + hops[k + 1] * 4.0 * up * (1.0 - up);
    }
}
