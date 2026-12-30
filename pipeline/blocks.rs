mod handed;

use handed::{Filled, Given};
use std::ops::Range;

struct Blocks<'a> {
    fine: &'a [usize; 3],
    by: usize,
    ahead: usize,
    tall: usize,
    deep: usize,
}

impl<'a> Blocks<'a> {
    fn of(fine: &'a [usize; 3], by: usize) -> Self {
        let [across, up, along] = *fine;
        let ahead = across.next_multiple_of(by) - across;
        Self { fine, by, ahead, tall: up.div_ceil(by), deep: along.div_ceil(by) }
    }

    fn rows(&self, block: usize) -> impl Iterator<Item = Range<usize>> {
        let ([_, up, along], by, ahead) = (*self.fine, self.by, self.ahead);
        let (x, y) = (block / self.tall * by, block % self.tall * by);
        (x.max(ahead)..x + by).flat_map(move |x| {
            (y..up.min(y + by)).map(move |y| {
                let from = ((x - ahead) * up + y) * along;
                from..from + along
            })
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn filled(given: Given<bool>, shape: &[usize; 3], by: usize, mut out: Filled<u8>) {
    let blocks = Blocks::of(shape, by);
    let mut sum = vec![0u8; blocks.deep * by];
    for (block, out) in out.chunks_exact_mut(blocks.deep).enumerate() {
        sum.fill(0);
        for row in blocks.rows(block) {
            for (sum, cell) in sum.iter_mut().zip(&given[row]) {
                *sum += u8::from(*cell);
            }
        }
        for (out, cells) in out.iter_mut().zip(sum.chunks_exact(by)) {
            *out = cells.iter().sum();
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn whole(given: Given<bool>, shape: &[usize; 3], by: usize, mut out: Filled<bool>) {
    let blocks = Blocks::of(shape, by);
    let mut fine = vec![false; blocks.deep * by];
    for (block, given) in given.chunks_exact(blocks.deep).enumerate() {
        for (fine, cell) in fine.chunks_exact_mut(by).zip(given) {
            fine.fill(*cell);
        }
        for row in blocks.rows(block) {
            let along = row.len();
            out[row].copy_from_slice(&fine[..along]);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn mean_of_bones(
    part: Given<u16>,
    shape: &[usize; 3],
    by: usize,
    table: Given<f32>,
    many: Given<u8>,
    mut out: Filled<f32>,
) {
    let (blocks, wide) = (Blocks::of(shape, by), out.len() / many.len());
    let rows = many.chunks_exact(blocks.deep).zip(out.chunks_exact_mut(blocks.deep * wide));
    for (block, (many, out)) in rows.enumerate().filter(|(_, (many, _))| many.iter().any(|many| *many > 0)) {
        for row in blocks.rows(block) {
            for (cell, part) in part[row].iter().enumerate().filter(|(_, part)| **part > 0) {
                let given = &table[*part as usize * wide..][..wide];
                for (out, given) in out[cell / by * wide..][..wide].iter_mut().zip(given) {
                    *out += given;
                }
            }
        }
        for (out, many) in out.chunks_exact_mut(wide).zip(many).filter(|(_, many)| **many > 0) {
            out.iter_mut().for_each(|out| *out /= f32::from(*many));
        }
    }
}
