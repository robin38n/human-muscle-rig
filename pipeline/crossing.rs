use crate::surface::{Place, Posed, Rest, Surface, apart, crossed, dot};
use std::ops::Range;

const LOST: f64 = 1e-12;
const UPRIGHT: Place = [0.0, 1.0, 0.0];

struct Pair {
    own: u32,
    other: u32,
    of: u32,
    around: Range<u32>,
}

pub struct Touching {
    pairs: Vec<Pair>,
    around: Vec<[u32; 3]>,
    needed: Vec<u32>,
    many: usize,
    least: f64,
    most: f64,
}

impl Touching {
    pub fn new(
        rest: &Rest,
        surface: &Surface,
        faces: &[[usize; 3]],
        pairs: &[[usize; 2]],
        [least, most]: [f64; 2],
    ) -> Self {
        let mut faces_of: Vec<Vec<u32>> = vec![Vec::new(); rest.points.len()];
        let mut asked = vec![false; rest.points.len()];
        pairs.iter().for_each(|[own, _]| asked[*own] = true);
        for (face, corners) in faces.iter().enumerate() {
            corners.iter().filter(|corner| asked[**corner]).for_each(|corner| faces_of[*corner].push(face as u32));
        }
        let slots = |points: [usize; 3]| points.map(|point| surface.slot[point]);
        let mut own =
            Self { pairs: Vec::new(), around: Vec::new(), needed: Vec::new(), many: pairs.len(), least, most };
        for (of, [one, other]) in pairs.iter().enumerate() {
            let around = || faces_of[*one].iter().map(|face| faces[*face as usize]);
            let joint = surface.alone(rest, *one);
            if joint.is_some() && around().flatten().chain([*other]).all(|point| surface.alone(rest, point) == joint) {
                continue;
            }
            let from = own.around.len() as u32;
            own.around.extend(around().map(slots));
            let around = from..own.around.len() as u32;
            own.pairs.push(Pair { own: surface.slot[*one], other: surface.slot[*other], of: of as u32, around });
        }
        let ends = own.pairs.iter().flat_map(|pair| [pair.own, pair.other]);
        own.needed = surface.clusters_of(ends.chain(own.around.iter().flatten().copied()));
        own
    }

    pub fn judge(&self, posed: &mut Posed, mut crossing: impl FnMut(usize)) -> f64 {
        posed.pose_all(&self.needed);
        let at = |slot: u32| &posed.at[slot as usize];
        let (least, most, mut count) = (self.least * self.least, self.most * self.most, 0);
        for Pair { own, other, of, around } in &self.pairs {
            let between = apart(at(*other), at(*own));
            let square = dot(&between, &between);
            if square <= least || square >= most {
                continue;
            }
            let across = |[a, b, c]: &[u32; 3]| crossed(&apart(at(*b), at(*a)), &apart(at(*c), at(*a)));
            let around = &self.around[around.start as usize..around.end as usize];
            let whole = around
                .iter()
                .map(across)
                .fold([0.0; 3], |sum: Place, way| [sum[0] + way[0], sum[1] + way[1], sum[2] + way[2]]);
            let long = |way: &Place| dot(way, way).sqrt();
            let ways = [Some(whole), around.last().map(across), Some(UPRIGHT)];
            let normal = ways.into_iter().flatten().find(|way| long(way) >= LOST).unwrap_or(UPRIGHT);
            if -dot(&between, &normal) > self.least * long(&normal) {
                count += 1;
                crossing(*of as usize);
            }
        }
        f64::from(count) / self.many.max(1) as f64
    }
}
