mod handed;

use handed::{Filled, Given};

const NONE: usize = usize::MAX;

struct Edge {
    low: usize,
    high: usize,
    older: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn edges(
    faces: Given<[usize; 3]>,
    shares: usize,
    mut ends: Filled<[usize; 2]>,
    mut begins: Filled<[usize; 3]>,
) -> usize {
    let points = faces.as_flattened().iter().max().map_or(0, |last| last + 1);
    let (mut newest, mut met, mut many) = (vec![NONE; points], Vec::<Edge>::new(), vec![0; shares]);
    for (face, begins) in faces.iter().zip(begins.iter_mut()) {
        for k in [2, 0, 1] {
            let (a, b) = (face[k], face[(k + 1) % 3]);
            let (low, high) = (a.min(b), a.max(b));
            let mut at = newest[low];
            while at != NONE && met[at].high != high {
                at = met[at].older;
            }
            if at == NONE {
                at = met.len();
                met.push(Edge { low, high, older: newest[low] });
                newest[low] = at;
                many[low % shares] += 1;
            }
            begins[k] = at;
        }
    }
    let mut next = 0;
    for many in &mut many {
        (*many, next) = (next, next + *many);
    }
    let place = |edge: &Edge| {
        let place = many[edge.low % shares];
        many[edge.low % shares] += 1;
        ends[place] = [edge.low, edge.high];
        place
    };
    let place: Vec<usize> = met.iter().map(place).collect();
    begins.as_flattened_mut().iter_mut().for_each(|begin| *begin = place[*begin]);
    met.len()
}
