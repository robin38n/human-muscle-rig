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

fn repeated<const BY: usize>(fine: &mut [bool], given: &[bool]) {
    fine.as_chunks_mut::<BY>().0.iter_mut().zip(given).for_each(|(fine, cell)| *fine = [*cell; BY]);
}

#[unsafe(no_mangle)]
pub extern "C" fn whole(given: Given<bool>, shape: &[usize; 3], by: usize, mut out: Filled<bool>) {
    let blocks = Blocks::of(shape, by);
    let mut fine = vec![false; blocks.deep * by];
    for (block, given) in given.chunks_exact(blocks.deep).enumerate() {
        match by {
            2 => repeated::<2>(&mut fine, given),
            _ => fine.chunks_exact_mut(by).zip(given).for_each(|(fine, cell)| fine.fill(*cell)),
        }
        for row in blocks.rows(block) {
            let along = row.len();
            out[row].copy_from_slice(&fine[..along]);
        }
    }
}

const AGAIN_AFTER: usize = 2;
const SHORTEST: usize = 3;
const LONGEST: usize = 258;
const FIXED_HUFFMAN: u64 = 0b010;
const BASES: [usize; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];

struct Stream<'a> {
    out: &'a mut [u8],
    written: usize,
    held: u64,
    many: u32,
}

impl Stream<'_> {
    fn put(&mut self, bits: u64, count: u32) {
        self.held |= bits << self.many;
        self.many += count;
        while self.many >= 8 {
            self.out[self.written] = self.held as u8;
            self.written += 1;
            self.held >>= 8;
            self.many -= 8;
        }
    }

    fn code(&mut self, code: u16, count: u32) {
        self.put(u64::from(code.reverse_bits() >> (16 - count)), count);
    }

    fn symbol(&mut self, symbol: u16) {
        match symbol {
            0..144 => self.code(0x30 + symbol, 8),
            144..256 => self.code(0x190 + symbol - 144, 9),
            256..280 => self.code(symbol - 256, 7),
            _ => self.code(0xC0 + symbol - 280, 8),
        }
    }

    fn repeated(&mut self, length: usize) {
        let k = BASES.iter().rposition(|base| *base <= length).expect("a repeat is three bytes or more");
        self.symbol(257 + k as u16);
        let extra = if (8..28).contains(&k) { (k as u32 - 4) / 4 } else { 0 };
        self.put((length - BASES[k]) as u64, extra);
        self.code((AGAIN_AFTER - 1) as u16, 5);
    }
}

fn alike(data: &[u8], from: usize) -> usize {
    let (here, before) = (&data[from..], &data[from - AGAIN_AFTER..]);
    let (words, _) = here.as_chunks::<8>();
    let (earlier, _) = before.as_chunks::<8>();
    let whole = words.iter().zip(earlier).take_while(|(a, b)| a == b).count() * 8;
    whole + here[whole..].iter().zip(&before[whole..]).take_while(|(a, b)| a == b).count()
}

#[unsafe(no_mangle)]
pub extern "C" fn deflated(data: Given<u8>, mut out: Filled<u8>) -> usize {
    let mut stream = Stream { out: &mut out, written: 0, held: 0, many: 0 };
    stream.put(FIXED_HUFFMAN, 3);
    let mut at = 0;
    while at < data.len() {
        let same = if at < AGAIN_AFTER { 0 } else { alike(&data, at) };
        if same < SHORTEST {
            stream.symbol(u16::from(data[at]));
            at += 1;
            continue;
        }
        let mut left = same;
        while left >= SHORTEST {
            let length = if left > LONGEST && left < LONGEST + SHORTEST { left - SHORTEST } else { left.min(LONGEST) };
            stream.repeated(length);
            left -= length;
        }
        at += same - left;
    }
    stream.symbol(256);
    stream.put(0, 3);
    stream.put(0, (8 - stream.many) % 8);
    stream.put(0xFFFF_0000, 32);
    stream.written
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
