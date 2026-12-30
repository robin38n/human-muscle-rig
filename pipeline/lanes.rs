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
        pub fn not_under(self, limit: Self, first: usize) -> Which {
            unsafe {
                let over = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(vcgeq_f32(self.0, limit.0))));
                Which { left: over & 0x0001_0001_0001_0001 & (u64::MAX >> (64 - 16 * first)), wide: 16 }
            }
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
        pub fn higher(self, other: Self) -> Self {
            unsafe { Self(vmaxq_s8(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn at_least(self, least: Self) -> Self {
            unsafe { Self(vreinterpretq_s8_u8(vcgeq_s8(self.0, least.0))) }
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
        pub fn not_under(self, limit: Self, first: usize) -> Which {
            self.at_least(limit).and(Any::first(first)).which()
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
        pub fn higher(self, other: Self) -> Self {
            Self(from_fn(|n| self.0[n].max(other.0[n])))
        }

        #[inline(always)]
        pub fn at_least(self, least: Self) -> Self {
            Self(from_fn(|n| -i8::from(self.0[n] >= least.0[n])))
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
