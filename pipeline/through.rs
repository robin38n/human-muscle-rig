mod crossings;
mod handed;

use crossings::Points;
use handed::{Filled, Given};

const NONE: usize = usize::MAX;

struct Look {
    face: usize,
    next: usize,
    depth: i64,
    late: bool,
}

#[unsafe(no_mangle)]
pub extern "C" fn through(
    frames: usize,
    own: Given<f64>,
    faces: Given<[usize; 3]>,
    under: Given<f64>,
    below: Given<[usize; 3]>,
    reach: f64,
    mut looks: Filled<i64>,
    mut late: Filled<i64>,
) {
    if faces.is_empty() {
        return;
    }
    let (mut met, mut last) = (Vec::<Look>::new(), Vec::new());
    let counts = looks.chunks_exact_mut(faces.len()).zip(late.chunks_exact_mut(faces.len()));
    for (frame, (looks, late)) in counts.enumerate().take(frames) {
        let [own, under] =
            [&own, &under].map(|points| &points[points.len() / frames * frame..][..points.len() / frames]);
        let own = Points::of(own);
        let window = own.reach_of_fronts(&faces);
        let [tall, wide] = [0, 1].map(|axis| (window[axis] + window[axis + 2]).max(0) as usize + 1);
        let line = |i: i32, j: i32| (i + window[2]) as usize * wide + (j + window[3]) as usize;
        met.clear();
        last.clear();
        last.resize(tall * wide, NONE);
        let every = |_, _| true;
        own.each(&faces, window, false, every, |crossing| {
            let next = std::mem::replace(&mut last[line(crossing.i, crossing.j)], met.len());
            met.push(Look { face: crossing.face, next, depth: crossing.depth, late: false });
        });
        if met.is_empty() {
            continue;
        }
        let looked = |i: i32, j: i32| last[line(i, j)] != NONE;
        Points::of(under).each(&below, window, false, looked, |crossing| {
            let mut at = last[line(crossing.i, crossing.j)];
            while let Some(look) = met.get_mut(at) {
                look.late |= crossing.depth < look.depth && ((look.depth - crossing.depth) as f64) < reach;
                at = look.next;
            }
        });
        for look in &met {
            looks[look.face] += 1;
            late[look.face] += i64::from(look.late);
        }
    }
}
