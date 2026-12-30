#![allow(dead_code)]

use crate::algebra::add;
use std::array::from_fn;

const ROWS: usize = 8;
const COLUMNS: usize = 4;
const PANEL: usize = 96;

type Strip = [f64; ROWS];

fn panel_factored(columns: &mut [f64], many: usize, first: usize) -> bool {
    for (j, top) in (0..columns.len() / many).zip(first..) {
        let (done, rest) = columns.split_at_mut(j * many);
        let own = &mut rest[top..many];
        for column in done.chunks_exact(many) {
            add(own, -column[top], &column[top..]);
        }
        let root = own[0].sqrt();
        if root.is_nan() || root <= 0.0 {
            return false;
        }
        own.iter_mut().for_each(|own| *own /= root);
    }
    true
}

#[inline(never)]
fn tile(tall: &[Strip], wide: &[Strip], lane: usize) -> [Strip; COLUMNS] {
    let mut sum = [[0.0; ROWS]; COLUMNS];
    for (a, b) in tall.iter().zip(wide) {
        let b: &[f64; COLUMNS] = b[lane..].first_chunk().unwrap();
        sum = from_fn(|c| from_fn(|r| a[r].mul_add(b[c], sum[c][r])));
    }
    sum
}

pub fn cholesky(a: &mut [f64], many: usize) -> bool {
    let mut packed: Vec<Strip> = Vec::new();
    for first in (0..many).step_by(PANEL) {
        let broad = PANEL.min(many - first);
        let start = first + broad;
        let (done, rest) = a.split_at_mut(start * many);
        let panel = &mut done[first * many..];
        if !panel_factored(panel, many, first) {
            return false;
        }
        let left = many - start;
        let strips = left.div_ceil(ROWS);
        packed.clear();
        packed.resize(strips * broad, [0.0; ROWS]);
        for (l, column) in panel.chunks_exact(many).enumerate() {
            for (strip, part) in column[start..].chunks(ROWS).enumerate() {
                packed[strip * broad + l][..part.len()].copy_from_slice(part);
            }
        }
        for j in (0..left).step_by(COLUMNS) {
            let (beside, lane) = (j / ROWS, j % ROWS);
            let wide = &packed[beside * broad..][..broad];
            for strip in beside..strips {
                let sums = tile(&packed[strip * broad..][..broad], wide, lane);
                for (column, sum) in rest.chunks_exact_mut(many).skip(j).zip(sums) {
                    for (out, sum) in column[start + strip * ROWS..].iter_mut().zip(sum) {
                        *out -= sum;
                    }
                }
            }
        }
    }
    true
}
