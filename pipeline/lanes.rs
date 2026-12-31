#![allow(dead_code, unused_imports)]

pub use chosen::{Any, Bytes, Doubles, Singles, Table};

pub struct Which {
    left: u64,
    wide: u32,
}

impl Iterator for Which {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        let at = self.left.trailing_zeros();
        self.left &= self.left.wrapping_sub(1);
        (at < 64).then_some((at / self.wide) as usize)
    }
}

#[cfg(all(target_arch = "aarch64", not(plain)))]
mod chosen {
    use super::Which;
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct Singles(float32x4_t);

    #[derive(Clone, Copy)]
    pub struct Doubles(float64x2_t);

    #[derive(Clone, Copy)]
    pub struct Wholes(int32x4_t);

    #[derive(Clone, Copy)]
    pub struct Bytes(int8x16_t);

    #[derive(Clone, Copy)]
    pub struct Table(int8x16x4_t);

    #[derive(Clone, Copy)]
    pub struct Any(uint32x4_t);

    impl Any {
        #[inline(always)]
        pub fn none() -> Self {
            unsafe { Self(vdupq_n_u32(0)) }
        }

        #[inline(always)]
        pub fn first(many: usize) -> Self {
            const COUNTED: [u32; 8] = [u32::MAX, u32::MAX, u32::MAX, u32::MAX, 0, 0, 0, 0];
            unsafe { Self(vld1q_u32(COUNTED[4 - many..][..4].as_ptr())) }
        }

        #[inline(always)]
        pub fn or(self, other: Self) -> Self {
            unsafe { Self(vorrq_u32(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn ones(self) -> [u32; 4] {
            let mut ones = [0; 4];
            unsafe { vst1q_u32(ones.as_mut_ptr(), vshrq_n_u32::<31>(self.0)) }
            ones
        }

        #[inline(always)]
        pub fn but(self, other: Self) -> Self {
            unsafe { Self(vbicq_u32(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn either(self, own: Singles, other: Singles) -> Singles {
            unsafe { Singles(vbslq_f32(self.0, own.0, other.0)) }
        }

        #[inline(always)]
        pub fn mark(self, number: u32, into: &mut [u32; 4]) {
            unsafe { vst1q_u32(into.as_mut_ptr(), vbslq_u32(self.0, vdupq_n_u32(number), vld1q_u32(into.as_ptr()))) }
        }

        #[inline(always)]
        pub fn and(self, other: Self) -> Self {
            unsafe { Self(vandq_u32(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn which(self) -> Which {
            unsafe {
                let left = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(self.0)));
                Which { left: left & 0x0001_0001_0001_0001, wide: 16 }
            }
        }

        #[inline(always)]
        pub fn any(self) -> bool {
            unsafe { vmaxvq_u32(self.0) != 0 }
        }
    }

    impl Singles {
        #[inline(always)]
        pub fn all(value: f32) -> Self {
            unsafe { Self(vdupq_n_f32(value)) }
        }

        #[inline(always)]
        pub fn of(from: &[f32; 4]) -> Self {
            unsafe { Self(vld1q_f32(from.as_ptr())) }
        }

        #[inline(always)]
        pub fn put_crossed([a, b, c, d]: [Self; 4], into: &mut [[f32; 4]; 4]) {
            unsafe { vst4q_f32(into.as_mut_ptr().cast(), float32x4x4_t(a.0, b.0, c.0, d.0)) }
        }

        #[inline(always)]
        pub fn crossed([a, b, c, d]: [Self; 4]) -> [Self; 4] {
            unsafe {
                let (ac, bd) = (vzipq_f32(a.0, c.0), vzipq_f32(b.0, d.0));
                let (low, high) = (vzipq_f32(ac.0, bd.0), vzipq_f32(ac.1, bd.1));
                [Self(low.0), Self(low.1), Self(high.0), Self(high.1)]
            }
        }

        #[inline(always)]
        pub fn root(self) -> Self {
            unsafe { Self(vsqrtq_f32(self.0)) }
        }

        #[inline(always)]
        pub fn round(self) -> Wholes {
            unsafe { Wholes(vcvtnq_s32_f32(self.0)) }
        }

        #[inline(always)]
        pub fn over(self, by: Self) -> Self {
            unsafe { Self(vdivq_f32(self.0, by.0)) }
        }

        #[inline(always)]
        pub fn corners([a, b, c]: [Self; 3]) -> [Self; 3] {
            unsafe {
                let [a, b, c] = [a.0, b.0, c.0];
                let (ac, ba) = (vzip1q_f32(a, c), vzip1q_f32(b, a));
                let (cb, ac_far) = (vzip2q_f32(c, b), vzip2q_f32(a, c));
                [Self(vzip1q_f32(ac, ba)), Self(vzip2q_f32(ac, ba)), Self(vzip1q_f32(cb, ac_far))]
            }
        }

        #[inline(always)]
        pub fn lane(self, lane: usize) -> f32 {
            let mut row = [0.0; 4];
            self.put(&mut row);
            row[lane]
        }

        #[inline(always)]
        pub fn put(self, into: &mut [f32; 4]) {
            unsafe { vst1q_f32(into.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        pub fn times(self, by: f32) -> Self {
            unsafe { Self(vmulq_n_f32(self.0, by)) }
        }

        #[inline(always)]
        pub fn plus(self, more: Self) -> Self {
            unsafe { Self(vaddq_f32(self.0, more.0)) }
        }

        #[inline(always)]
        pub fn less(self, by: Self) -> Self {
            unsafe { Self(vsubq_f32(self.0, by.0)) }
        }

        #[inline(always)]
        pub fn plus_times(self, a: Self, b: f32) -> Self {
            unsafe { Self(vfmaq_n_f32(self.0, a.0, b)) }
        }

        #[inline(always)]
        pub fn lower(self, other: Self) -> Self {
            unsafe { Self(vminq_f32(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn higher(self, other: Self) -> Self {
            unsafe { Self(vmaxq_f32(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn lowest(self) -> f32 {
            unsafe { vminvq_f32(self.0) }
        }

        #[inline(always)]
        pub fn highest(self) -> f32 {
            unsafe { vmaxvq_f32(self.0) }
        }

        #[inline(always)]
        pub fn times_all(self, by: Self) -> Self {
            unsafe { Self(vmulq_f32(self.0, by.0)) }
        }

        #[inline(always)]
        pub fn plus_product(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmaq_f32(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        pub fn below(self, limit: Self) -> Any {
            unsafe { Any(vcltq_f32(self.0, limit.0)) }
        }

        #[inline(always)]
        pub fn less_times(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmsq_f32(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        pub fn next(self) -> Self {
            unsafe { Self(vsetq_lane_f32::<3>(vgetq_lane_f32::<1>(self.0), vextq_f32::<1>(self.0, self.0))) }
        }

        #[inline(always)]
        pub fn size(self) -> Self {
            unsafe { Self(vabsq_f32(self.0)) }
        }

        #[inline(always)]
        pub fn sum_of_three(self) -> f32 {
            unsafe { vaddvq_f32(vsetq_lane_f32::<3>(0.0, self.0)) }
        }

        #[inline(always)]
        pub fn at_least(self, least: Self) -> Any {
            unsafe { Any(vcgeq_f32(self.0, least.0)) }
        }

        #[inline(always)]
        pub fn floor(self) -> Wholes {
            unsafe { Wholes(vcvtmq_s32_f32(self.0)) }
        }
    }

    impl Doubles {
        #[inline(always)]
        pub fn all(value: f64) -> Self {
            unsafe { Self(vdupq_n_f64(value)) }
        }

        #[inline(always)]
        pub fn of(from: &[f64; 2]) -> Self {
            unsafe { Self(vld1q_f64(from.as_ptr())) }
        }

        #[inline(always)]
        pub fn put_zipped([x, y, z]: [Self; 3], into: &mut [[f64; 3]; 2]) {
            unsafe { vst3q_f64(into.as_mut_ptr().cast(), float64x2x3_t(x.0, y.0, z.0)) }
        }

        #[inline(always)]
        pub fn zipped(one: &[f64; 3], other: &[f64; 3]) -> [Self; 3] {
            unsafe {
                let [a, b] = [one, other].map(|at| vld1q_f64(at.as_ptr()));
                let z = vld1q_lane_f64::<1>(&other[2], vld1q_dup_f64(&one[2]));
                [Self(vzip1q_f64(a, b)), Self(vzip2q_f64(a, b)), Self(z)]
            }
        }

        #[inline(always)]
        pub fn plus(self, more: Self) -> Self {
            unsafe { Self(vaddq_f64(self.0, more.0)) }
        }

        #[inline(always)]
        pub fn less(self, by: Self) -> Self {
            unsafe { Self(vsubq_f64(self.0, by.0)) }
        }

        #[inline(always)]
        pub fn times(self, by: f64) -> Self {
            unsafe { Self(vmulq_n_f64(self.0, by)) }
        }

        #[inline(always)]
        pub fn times_all(self, by: Self) -> Self {
            unsafe { Self(vmulq_f64(self.0, by.0)) }
        }

        #[inline(always)]
        pub fn plus_times(self, a: Self, b: f64) -> Self {
            unsafe { Self(vfmaq_n_f64(self.0, a.0, b)) }
        }

        #[inline(always)]
        pub fn plus_product(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmaq_f64(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        pub fn less_times(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmsq_f64(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        pub fn sum(self) -> f64 {
            unsafe { vaddvq_f64(self.0) }
        }

        #[inline(always)]
        pub fn widened([one, other]: [&[f32; 2]; 2]) -> [Self; 2] {
            unsafe {
                let (a, b) = (vld1_f32(one.as_ptr()), vld1_f32(other.as_ptr()));
                [Self(vcvt_f64_f32(vzip1_f32(a, b))), Self(vcvt_f64_f32(vzip2_f32(a, b)))]
            }
        }

        #[inline(always)]
        pub fn put(self) -> [f64; 2] {
            unsafe { [vgetq_lane_f64::<0>(self.0), vgetq_lane_f64::<1>(self.0)] }
        }

        #[inline(always)]
        pub fn over(self, by: Self) -> Self {
            unsafe { Self(vdivq_f64(self.0, by.0)) }
        }

        #[inline(always)]
        pub fn within(self, low: Self, high: Self) -> Self {
            unsafe { Self(vminq_f64(vmaxq_f64(self.0, low.0), high.0)) }
        }

        #[inline(always)]
        pub fn floor(self) -> Self {
            unsafe { Self(vrndmq_f64(self.0)) }
        }

        #[inline(always)]
        pub fn round(self) -> Self {
            unsafe { Self(vrndnq_f64(self.0)) }
        }

        #[inline(always)]
        pub fn as_singles(self) -> Self {
            unsafe { Self(vcvt_f64_f32(vcvt_f32_f64(self.0))) }
        }

        #[inline(always)]
        pub fn under(self, limit: Self) -> u32 {
            unsafe {
                let under = vmovn_u64(vcltq_f64(self.0, limit.0));
                let bits = vget_lane_u64::<0>(vreinterpret_u64_u32(under));
                (bits & 1 | bits >> 32 & 2) as u32
            }
        }
    }

    impl Bytes {
        #[inline(always)]
        pub fn all(value: i8) -> Self {
            unsafe { Self(vdupq_n_s8(value)) }
        }

        #[inline(always)]
        pub fn narrowed([a, b, c, d]: [Wholes; 4]) -> Self {
            unsafe {
                let low = vqmovn_high_s32(vqmovn_s32(a.0), b.0);
                let high = vqmovn_high_s32(vqmovn_s32(c.0), d.0);
                Self(vqmovn_high_s16(vqmovn_s16(low), high))
            }
        }

        #[inline(always)]
        pub fn put(self, into: &mut [i8; 16]) {
            unsafe { vst1q_s8(into.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        pub fn plus(self, more: Self) -> Self {
            unsafe { Self(vqaddq_s8(self.0, more.0)) }
        }

        #[inline(always)]
        pub fn higher(self, other: Self) -> Self {
            unsafe { Self(vmaxq_s8(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn at_least(self, least: Self) -> Self {
            unsafe { Self(vreinterpretq_s8_u8(vcgeq_s8(self.0, least.0))) }
        }

        #[inline(always)]
        pub fn any(self) -> bool {
            unsafe { vmaxvq_u8(vreinterpretq_u8_s8(self.0)) != 0 }
        }

        #[inline(always)]
        pub fn toward(normals: &[[i8; 16]; 3], way: [i8; 3], unsure: i16) -> [Self; 2] {
            unsafe {
                let [x, y, z] = normals.each_ref().map(|row| vld1q_s8(row.as_ptr()));
                let [u, v, w] = way.map(|k| vdupq_n_s8(k));
                let low = vmull_s8(vget_low_s8(x), vget_low_s8(u));
                let low = vmlal_s8(low, vget_low_s8(y), vget_low_s8(v));
                let low = vmlal_s8(low, vget_low_s8(z), vget_low_s8(w));
                let high = vmlal_high_s8(vmlal_high_s8(vmull_high_s8(x, u), y, v), z, w);
                let (most, least) = (vdupq_n_s16(unsure), vdupq_n_s16(-unsure));
                let both = |a: uint16x8_t, b: uint16x8_t| Self(vreinterpretq_s8_u8(vmovn_high_u16(vmovn_u16(a), b)));
                [both(vcgtq_s16(low, least), vcgtq_s16(high, least)), both(vcltq_s16(low, most), vcltq_s16(high, most))]
            }
        }

        #[inline(always)]
        pub fn lower(self, other: Self) -> Self {
            unsafe { Self(vminq_s8(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn either(self, own: Self, other: Self) -> Self {
            unsafe { Self(vbslq_s8(vreinterpretq_u8_s8(self.0), own.0, other.0)) }
        }

        #[inline(always)]
        pub fn bits([a, b, c, d]: [Self; 4]) -> u64 {
            unsafe {
                let each = vreinterpretq_s8_u8(vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201)));
                let [a, b, c, d] = [a, b, c, d].map(|k| vreinterpretq_u8_s8(vandq_s8(k.0, each)));
                let all = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
                vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(all, all)))
            }
        }

        #[inline(always)]
        pub fn or_least(self, own: Self) -> Self {
            unsafe { Self(vbslq_s8(vreinterpretq_u8_s8(self.0), own.0, vdupq_n_s8(i8::MIN))) }
        }

        #[inline(always)]
        pub fn highest(self) -> i32 {
            unsafe { i32::from(vmaxvq_s8(self.0)) }
        }

        #[inline(always)]
        pub fn both(self, other: Self) -> Self {
            unsafe { Self(vandq_s8(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn which(self) -> Which {
            unsafe {
                let halves = vshrn_n_u16::<4>(vreinterpretq_u16_s8(self.0));
                Which { left: vget_lane_u64::<0>(vreinterpret_u64_u8(halves)) & 0x1111_1111_1111_1111, wide: 4 }
            }
        }
    }

    impl Table {
        #[inline(always)]
        pub fn of(from: &[[i8; 16]; 4]) -> Self {
            unsafe { Self(vld1q_s8_x4(from.as_ptr().cast())) }
        }

        #[inline(always)]
        pub fn at(self, places: &[u8; 16]) -> Bytes {
            unsafe { Bytes(vqtbl4q_s8(self.0, vld1q_u8(places.as_ptr()))) }
        }
    }
}

#[cfg(any(plain, not(target_arch = "aarch64")))]
mod chosen {
    use super::Which;
    use std::array::from_fn;

    #[derive(Clone, Copy)]
    pub struct Singles([f32; 4]);

    #[derive(Clone, Copy)]
    pub struct Doubles([f64; 2]);

    #[derive(Clone, Copy)]
    pub struct Wholes([i32; 4]);

    #[derive(Clone, Copy)]
    pub struct Bytes([i8; 16]);

    #[derive(Clone, Copy)]
    pub struct Table([[i8; 16]; 4]);

    #[derive(Clone, Copy)]
    pub struct Any([bool; 4]);

    impl Any {
        #[inline(always)]
        pub fn none() -> Self {
            Self([false; 4])
        }

        #[inline(always)]
        pub fn first(many: usize) -> Self {
            Self(from_fn(|n| n < many))
        }

        #[inline(always)]
        pub fn or(self, other: Self) -> Self {
            Self(from_fn(|n| self.0[n] | other.0[n]))
        }

        #[inline(always)]
        pub fn ones(self) -> [u32; 4] {
            self.0.map(u32::from)
        }

        #[inline(always)]
        pub fn but(self, other: Self) -> Self {
            Self(from_fn(|n| self.0[n] & !other.0[n]))
        }

        #[inline(always)]
        pub fn either(self, own: Singles, other: Singles) -> Singles {
            Singles(from_fn(|n| if self.0[n] { own.0[n] } else { other.0[n] }))
        }

        #[inline(always)]
        pub fn mark(self, number: u32, into: &mut [u32; 4]) {
            *into = from_fn(|n| if self.0[n] { number } else { into[n] });
        }

        #[inline(always)]
        pub fn and(self, other: Self) -> Self {
            Self(from_fn(|n| self.0[n] & other.0[n]))
        }

        #[inline(always)]
        pub fn which(self) -> Which {
            Which { left: (0..4).fold(0, |left, n| left | u64::from(self.0[n]) << n), wide: 1 }
        }

        #[inline(always)]
        pub fn any(self) -> bool {
            self.0[0] | self.0[1] | self.0[2] | self.0[3]
        }
    }

    impl Singles {
        #[inline(always)]
        pub fn all(value: f32) -> Self {
            Self([value; 4])
        }

        #[inline(always)]
        pub fn of(from: &[f32; 4]) -> Self {
            Self(*from)
        }

        #[inline(always)]
        pub fn put_crossed(four: [Self; 4], into: &mut [[f32; 4]; 4]) {
            *into = from_fn(|n| from_fn(|k| four[k].0[n]));
        }

        #[inline(always)]
        pub fn crossed(four: [Self; 4]) -> [Self; 4] {
            from_fn(|n| Self(from_fn(|k| four[k].0[n])))
        }

        #[inline(always)]
        pub fn root(self) -> Self {
            Self(self.0.map(f32::sqrt))
        }

        #[inline(always)]
        pub fn round(self) -> Wholes {
            Wholes(self.0.map(|x| x.round_ties_even() as i32))
        }

        #[inline(always)]
        pub fn over(self, by: Self) -> Self {
            self.with(by, |a, b| a / b)
        }

        #[inline(always)]
        pub fn corners([a, b, c]: [Self; 3]) -> [Self; 3] {
            let [a, b, c] = [a.0, b.0, c.0];
            [Self([a[0], b[0], c[0], a[0]]), Self([a[1], b[1], c[1], a[1]]), Self([c[2], a[2], b[2], c[2]])]
        }

        #[inline(always)]
        pub fn lane(self, lane: usize) -> f32 {
            self.0[lane]
        }

        #[inline(always)]
        pub fn put(self, into: &mut [f32; 4]) {
            *into = self.0;
        }

        #[inline(always)]
        fn with(self, other: Self, both: impl Fn(f32, f32) -> f32) -> Self {
            Self(from_fn(|n| both(self.0[n], other.0[n])))
        }

        #[inline(always)]
        pub fn times(self, by: f32) -> Self {
            self.times_all(Self::all(by))
        }

        #[inline(always)]
        pub fn plus(self, more: Self) -> Self {
            self.with(more, |a, b| a + b)
        }

        #[inline(always)]
        pub fn less(self, by: Self) -> Self {
            self.with(by, |a, b| a - b)
        }

        #[inline(always)]
        pub fn plus_times(self, a: Self, b: f32) -> Self {
            self.plus_product(a, Self::all(b))
        }

        #[inline(always)]
        pub fn lower(self, other: Self) -> Self {
            self.with(other, |a, b| if b < a { b } else { a })
        }

        #[inline(always)]
        pub fn higher(self, other: Self) -> Self {
            self.with(other, |a, b| if b > a { b } else { a })
        }

        #[inline(always)]
        pub fn lowest(self) -> f32 {
            let two = self.lower(Self(from_fn(|n| self.0[(n + 2) % 4])));
            two.lower(two.next()).0[0]
        }

        #[inline(always)]
        pub fn highest(self) -> f32 {
            let two = self.higher(Self(from_fn(|n| self.0[(n + 2) % 4])));
            two.higher(two.next()).0[0]
        }

        #[inline(always)]
        pub fn times_all(self, by: Self) -> Self {
            self.with(by, |a, b| a * b)
        }

        #[inline(always)]
        pub fn plus_product(self, a: Self, b: Self) -> Self {
            Self(from_fn(|n| a.0[n].mul_add(b.0[n], self.0[n])))
        }

        #[inline(always)]
        pub fn below(self, limit: Self) -> Any {
            Any(from_fn(|n| self.0[n] < limit.0[n]))
        }

        #[inline(always)]
        pub fn less_times(self, a: Self, b: Self) -> Self {
            Self(from_fn(|n| (-a.0[n]).mul_add(b.0[n], self.0[n])))
        }

        #[inline(always)]
        pub fn next(self) -> Self {
            let [_, y, z, _] = self.0;
            Self([y, z, self.0[3], y])
        }

        #[inline(always)]
        pub fn size(self) -> Self {
            Self(self.0.map(f32::abs))
        }

        #[inline(always)]
        pub fn sum_of_three(self) -> f32 {
            (self.0[0] + self.0[1]) + (self.0[2] + 0.0)
        }

        #[inline(always)]
        pub fn at_least(self, least: Self) -> Any {
            Any(from_fn(|n| self.0[n] >= least.0[n]))
        }

        #[inline(always)]
        pub fn floor(self) -> Wholes {
            Wholes(self.0.map(|x| x.floor() as i32))
        }
    }

    impl Doubles {
        #[inline(always)]
        pub fn all(value: f64) -> Self {
            Self([value; 2])
        }

        #[inline(always)]
        pub fn of(from: &[f64; 2]) -> Self {
            Self(*from)
        }

        #[inline(always)]
        pub fn put_zipped(axes: [Self; 3], into: &mut [[f64; 3]; 2]) {
            *into = from_fn(|n| axes.map(|axis| axis.0[n]));
        }

        #[inline(always)]
        pub fn zipped(one: &[f64; 3], other: &[f64; 3]) -> [Self; 3] {
            from_fn(|k| Self([one[k], other[k]]))
        }

        #[inline(always)]
        fn with(self, other: Self, both: impl Fn(f64, f64) -> f64) -> Self {
            Self(from_fn(|n| both(self.0[n], other.0[n])))
        }

        #[inline(always)]
        pub fn plus(self, more: Self) -> Self {
            self.with(more, |a, b| a + b)
        }

        #[inline(always)]
        pub fn less(self, by: Self) -> Self {
            self.with(by, |a, b| a - b)
        }

        #[inline(always)]
        pub fn times(self, by: f64) -> Self {
            self.times_all(Self::all(by))
        }

        #[inline(always)]
        pub fn times_all(self, by: Self) -> Self {
            self.with(by, |a, b| a * b)
        }

        #[inline(always)]
        pub fn plus_times(self, a: Self, b: f64) -> Self {
            self.plus_product(a, Self::all(b))
        }

        #[inline(always)]
        pub fn plus_product(self, a: Self, b: Self) -> Self {
            Self(from_fn(|n| a.0[n].mul_add(b.0[n], self.0[n])))
        }

        #[inline(always)]
        pub fn less_times(self, a: Self, b: Self) -> Self {
            Self(from_fn(|n| (-a.0[n]).mul_add(b.0[n], self.0[n])))
        }

        #[inline(always)]
        pub fn sum(self) -> f64 {
            self.0[0] + self.0[1]
        }

        #[inline(always)]
        pub fn widened([one, other]: [&[f32; 2]; 2]) -> [Self; 2] {
            from_fn(|k| Self([one[k].into(), other[k].into()]))
        }

        #[inline(always)]
        pub fn put(self) -> [f64; 2] {
            self.0
        }

        #[inline(always)]
        pub fn over(self, by: Self) -> Self {
            self.with(by, |a, b| a / b)
        }

        #[inline(always)]
        pub fn within(self, low: Self, high: Self) -> Self {
            self.with(low, |a, low| if a < low { low } else { a }).with(high, |a, high| if a > high { high } else { a })
        }

        #[inline(always)]
        pub fn floor(self) -> Self {
            Self(self.0.map(f64::floor))
        }

        #[inline(always)]
        pub fn round(self) -> Self {
            Self(self.0.map(f64::round_ties_even))
        }

        #[inline(always)]
        pub fn as_singles(self) -> Self {
            Self(self.0.map(|x| f64::from(x as f32)))
        }

        #[inline(always)]
        pub fn under(self, limit: Self) -> u32 {
            u32::from(self.0[0] < limit.0[0]) | u32::from(self.0[1] < limit.0[1]) << 1
        }
    }

    impl Bytes {
        #[inline(always)]
        pub fn all(value: i8) -> Self {
            Self([value; 16])
        }

        #[inline(always)]
        pub fn narrowed(four: [Wholes; 4]) -> Self {
            Self(from_fn(|n| four[n / 4].0[n % 4].clamp(-128, 127) as i8))
        }

        #[inline(always)]
        pub fn put(self, into: &mut [i8; 16]) {
            *into = self.0;
        }

        #[inline(always)]
        pub fn plus(self, more: Self) -> Self {
            Self(from_fn(|n| self.0[n].saturating_add(more.0[n])))
        }

        #[inline(always)]
        pub fn higher(self, other: Self) -> Self {
            Self(from_fn(|n| self.0[n].max(other.0[n])))
        }

        #[inline(always)]
        pub fn at_least(self, least: Self) -> Self {
            Self(from_fn(|n| -i8::from(self.0[n] >= least.0[n])))
        }

        #[inline(always)]
        pub fn any(self) -> bool {
            self.0.into_iter().any(|k| k != 0)
        }

        #[inline(always)]
        pub fn toward(normals: &[[i8; 16]; 3], way: [i8; 3], unsure: i16) -> [Self; 2] {
            let along = |n: usize| (0..3).fold(0, |sum, k| sum + i16::from(normals[k][n]) * i16::from(way[k]));
            [Self(from_fn(|n| -i8::from(along(n) > -unsure))), Self(from_fn(|n| -i8::from(along(n) < unsure)))]
        }

        #[inline(always)]
        pub fn lower(self, other: Self) -> Self {
            Self(from_fn(|n| self.0[n].min(other.0[n])))
        }

        #[inline(always)]
        pub fn either(self, own: Self, other: Self) -> Self {
            Self(from_fn(|n| if self.0[n] < 0 { own.0[n] } else { other.0[n] }))
        }

        #[inline(always)]
        pub fn bits(four: [Self; 4]) -> u64 {
            (0..64).fold(0, |bits, n| bits | u64::from(four[n / 16].0[n % 16] < 0) << n)
        }

        #[inline(always)]
        pub fn or_least(self, own: Self) -> Self {
            Self(from_fn(|n| if self.0[n] < 0 { own.0[n] } else { i8::MIN }))
        }

        #[inline(always)]
        pub fn highest(self) -> i32 {
            i32::from(self.0.into_iter().max().unwrap())
        }

        #[inline(always)]
        pub fn both(self, other: Self) -> Self {
            Self(from_fn(|n| self.0[n] & other.0[n]))
        }

        #[inline(always)]
        pub fn which(self) -> Which {
            Which { left: (0..16).fold(0, |left, n| left | u64::from(self.0[n] & 1 != 0) << n), wide: 1 }
        }
    }

    impl Table {
        #[inline(always)]
        pub fn of(from: &[[i8; 16]; 4]) -> Self {
            Self(*from)
        }

        #[inline(always)]
        pub fn at(self, places: &[u8; 16]) -> Bytes {
            Bytes(places.map(|place| self.0.as_flattened().get(place as usize).copied().unwrap_or(0)))
        }
    }
}
