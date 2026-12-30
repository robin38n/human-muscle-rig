use crate::figure::{Place, Vector, dot, plus, span};
use crate::handed::Given;
use crate::tiles::{Skin, ways_along};
use std::array::from_fn;

const TOGETHER: f64 = 1e-6;
const NONE: usize = usize::MAX;

#[repr(C)]
pub struct Regions<'a> {
    pub first_block: Given<'a, usize>,
    pub blocks: Given<'a, usize>,
    pub first_tile: Given<'a, usize>,
    pub tiles: Given<'a, usize>,
    pub first_point: Given<'a, usize>,
    pub points: Given<'a, usize>,
}

#[derive(Default)]
pub struct Lowest {
    ways: Vec<[f64; 4]>,
    last: Vec<usize>,
    found: Vec<(usize, f64)>,
}

impl Lowest {
    pub fn points(&self) -> impl Iterator<Item = usize> {
        self.found.iter().map(|(point, _)| *point)
    }
}

pub struct Low {
    pub high: f64,
    pub point: usize,
}

impl Regions<'_> {
    pub fn points_of(&self, region: usize) -> impl Iterator<Item = usize> {
        let tiles = span(&self.first_block, region).flat_map(|block| span(&self.first_tile, block));
        tiles.flat_map(|tile| self.points[span(&self.first_point, tile)].iter().copied())
    }

    pub fn lowest(
        &self,
        skin: &Skin,
        region: usize,
        (way, bones): (&Vector, &[Place<3>]),
        margin: f64,
        among: impl Fn(usize) -> bool,
        lowest: &mut Lowest,
    ) -> Low {
        let Lowest { ways, last, found } = lowest;
        ways_along(way, bones, ways);
        last.resize(self.first_block.len() - 1, NONE);
        let blocks = span(&self.first_block, region);
        let of_block = |block: &usize| skin.lowest_of(skin.tiles() + self.blocks[*block], ways);
        let of_tile = |tile: &usize| skin.lowest_of(self.tiles[*tile], ways);
        if last[region] == NONE {
            let block = blocks.clone().min_by(|a, b| of_block(a).total_cmp(&of_block(b)));
            let tile =
                block.and_then(|block| span(&self.first_tile, block).min_by(|a, b| of_tile(a).total_cmp(&of_tile(b))));
            let own = tile.map_or(0..0, |tile| span(&self.first_point, tile));
            last[region] = self.points[own].iter().copied().find(|point| among(*point)).unwrap_or(NONE);
        }
        let mut low = Low { high: f64::INFINITY, point: last[region] };
        if low.point != NONE && among(low.point) {
            low.high = skin.high(low.point, ways);
        }
        found.clear();
        for block in blocks.filter(|block| self.first_tile[*block] < self.first_tile[*block + 1]) {
            if of_block(&block) >= low.high + margin {
                continue;
            }
            for tile in span(&self.first_tile, block) {
                if of_tile(&tile) >= low.high + margin {
                    continue;
                }
                for point in &self.points[span(&self.first_point, tile)] {
                    let high = skin.high(*point, ways);
                    if high < low.high + margin && among(*point) {
                        found.push((*point, high));
                        if high < low.high {
                            low = Low { high, point: *point };
                        }
                    }
                }
            }
        }
        found.retain(|(_, high)| *high < low.high + margin);
        last[region] = low.point;
        low
    }

    pub fn touching(
        &self,
        skin: &Skin,
        region: usize,
        (way, bones): (&Vector, &[Place<3>]),
        lowest: &mut Lowest,
    ) -> Vector {
        let low = self.lowest(skin, region, (way, bones), TOGETHER, |_| true, lowest).high;
        let (mut whole, mut at) = (0.0, [0.0; 3]);
        for (point, high) in &lowest.found {
            let (share, p) = ((1.0 - (high - low) / TOGETHER).powi(2), skin.posed(*point, bones));
            whole += share;
            at = from_fn(|k| p[k].mul_add(share, at[k]));
        }
        let at = at.map(|x| x / whole);
        let down = low - dot(&at, way);
        plus(&at, &way.map(|x| x * down))
    }
}
