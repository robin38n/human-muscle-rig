mod handed;

use handed::{Filled, Given};
use std::fmt::Write;

const PLACES: usize = 7;
const PER_ONE: u64 = 10u64.pow(PLACES as u32);
const SHORT_FROM: f64 = 1e-4;
const SHORT_BELOW: f64 = 1e8;

struct Text<'a> {
    out: &'a mut [u8],
    at: usize,
}

impl Text<'_> {
    #[inline(always)]
    fn put(&mut self, bytes: &[u8]) {
        self.out[self.at..self.at + bytes.len()].copy_from_slice(bytes);
        self.at += bytes.len();
    }

    fn whole(&mut self, mut value: u64) {
        let mut digits = [0; 20];
        let mut from = digits.len();
        loop {
            from -= 1;
            digits[from] = b'0' + (value % 10) as u8;
            value /= 10;
            if value == 0 {
                break;
            }
        }
        self.put(&digits[from..]);
    }

    fn integer(&mut self, value: i64) {
        if value < 0 {
            self.put(b"-");
        }
        self.whole(value.unsigned_abs());
    }

    fn few_places(&mut self, value: f64) -> bool {
        let size = value.abs();
        if size == 0.0 {
            self.put(if value.is_sign_negative() { b"-0.0" } else { b"0.0" });
            return true;
        }
        if !(SHORT_FROM..SHORT_BELOW).contains(&size) {
            return false;
        }
        let scaled = (size * PER_ONE as f64).round_ties_even();
        if scaled / PER_ONE as f64 != size {
            return false;
        }
        if value < 0.0 {
            self.put(b"-");
        }
        let scaled = scaled as u64;
        self.whole(scaled / PER_ONE);
        let (mut rest, mut places) = ([b'.'; PLACES + 1], scaled % PER_ONE);
        for digit in rest[1..].iter_mut().rev() {
            *digit = b'0' + (places % 10) as u8;
            places /= 10;
        }
        let last = rest.iter().rposition(|digit| *digit != b'0').unwrap_or(0);
        self.put(&rest[..last.max(1) + 1]);
        true
    }

    fn fraction(&mut self, value: f64) {
        if self.few_places(value) {
            return;
        }
        if !value.is_finite() {
            let named: &[u8] = if value.is_nan() {
                b"NaN"
            } else if value > 0.0 {
                b"Infinity"
            } else {
                b"-Infinity"
            };
            return self.put(named);
        }
        let (mut room, mut other) = ([0; 32], [0; 32]);
        let mut written = shortest(&mut room, format_args!("{value:e}"));
        let digits = written.iter().take_while(|sign| **sign != b'e').filter(|sign| sign.is_ascii_digit()).count();
        if may_tie(value, digits) {
            let even = shortest(&mut other, format_args!("{value:.*e}", digits - 1));
            if std::str::from_utf8(even).is_ok_and(|even| even.parse() == Ok(value)) {
                written = even;
            }
        }
        let split = written.iter().position(|sign| *sign == b'e').unwrap_or(written.len());
        let (before, after) = (&written[..split], &written[split + 1..]);
        let power =
            after.iter().filter(|sign| sign.is_ascii_digit()).fold(0, |all, digit| all * 10 + i32::from(digit - b'0'));
        let power = if after[0] == b'-' { -power } else { power };
        if !(-4..16).contains(&power) {
            self.put(before);
            self.put(if power < 0 { b"e-" } else { b"e+" });
            if power.unsigned_abs() < 10 {
                self.put(b"0");
            }
            return self.whole(u64::from(power.unsigned_abs()));
        }
        if value.is_sign_negative() {
            self.put(b"-");
        }
        let unsigned = before.strip_prefix(b"-").unwrap_or(before);
        let (first, rest) = (&unsigned[..1], unsigned.get(2..).unwrap_or_default());
        if power < 0 {
            self.put(b"0.");
            (1..-power).for_each(|_| self.put(b"0"));
            self.put(first);
            return self.put(rest);
        }
        let held = rest.len().min(power as usize);
        self.put(first);
        self.put(&rest[..held]);
        (held..power as usize).for_each(|_| self.put(b"0"));
        self.put(b".");
        self.put(if held < rest.len() { &rest[held..] } else { b"0" });
    }

    fn nested(&mut self, shape: &[i64], gap: &[u8], next: &mut impl FnMut(&mut Self)) {
        let Some((many, inner)) = shape.split_first() else {
            return next(self);
        };
        self.put(b"[");
        for i in 0..*many {
            if i > 0 {
                self.put(gap);
            }
            self.nested(inner, gap, next);
        }
        self.put(b"]");
    }
}

impl Write for Text<'_> {
    fn write_str(&mut self, part: &str) -> std::fmt::Result {
        self.put(part.as_bytes());
        Ok(())
    }
}

fn shortest<'a>(room: &'a mut [u8], number: std::fmt::Arguments) -> &'a [u8] {
    let mut text = Text { out: room, at: 0 };
    if text.write_fmt(number).is_err() {
        std::process::abort();
    }
    let end = text.at;
    &room[..end]
}

fn may_tie(value: f64, digits: usize) -> bool {
    let bits = value.to_bits();
    let (power, fraction) = ((bits >> 52 & 0x7ff) as i32, bits & ((1 << 52) - 1));
    let whole = if power == 0 { fraction } else { fraction | 1 << 52 };
    let lowest = power.max(1) - 1075 + whole.trailing_zeros() as i32;
    lowest >= 0 || value.abs().log10().floor() as i32 - lowest == digits as i32
}

fn gap(tight: bool) -> &'static [u8] {
    if tight { b"," } else { b", " }
}

#[unsafe(no_mangle)]
pub extern "C" fn fractions(values: Given<f64>, shape: Given<i64>, tight: bool, mut out: Filled<u8>) -> usize {
    let (mut text, mut values) = (Text { out: &mut out, at: 0 }, values.iter());
    text.nested(&shape, gap(tight), &mut |text| values.next().into_iter().for_each(|value| text.fraction(*value)));
    text.at
}

#[unsafe(no_mangle)]
pub extern "C" fn integers(values: Given<i64>, shape: Given<i64>, tight: bool, mut out: Filled<u8>) -> usize {
    let (mut text, mut values) = (Text { out: &mut out, at: 0 }, values.iter());
    text.nested(&shape, gap(tight), &mut |text| values.next().into_iter().for_each(|value| text.integer(*value)));
    text.at
}
