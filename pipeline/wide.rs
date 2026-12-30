use std::array::from_fn;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

pub const WIDTH: usize = 8;

#[derive(Clone, Copy)]
#[repr(align(64))]
pub struct Lane(pub [f64; WIDTH]);

#[derive(Clone, Copy)]
pub struct Mask(pub [bool; WIDTH]);

pub const ZERO: Lane = Lane([0.0; WIDTH]);
pub const ONE: Lane = Lane([1.0; WIDTH]);
pub type Tangent = [[Lane; 9]; 9];

impl Mask {
    #[inline(always)]
    pub fn select(self, yes: Lane, no: Lane) -> Lane {
        Lane(from_fn(|i| if self.0[i] { yes.0[i] } else { no.0[i] }))
    }
    #[inline(always)]
    pub fn any(self) -> bool {
        self.0.into_iter().fold(false, |a, b| a | b)
    }
}

impl Lane {
    #[inline(always)]
    pub fn positive(self) -> Mask {
        Mask(self.0.map(|x| x > 0.0))
    }
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            Self::from(unsafe { _mm512_sqrt_pd(self.packed()) })
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
        {
            Self(self.0.map(f64::sqrt))
        }
    }
    #[inline(always)]
    pub fn abs(self) -> Self {
        Self(self.0.map(f64::abs))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
use std::arch::x86_64::*;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
impl Lane {
    #[inline(always)]
    fn packed(self) -> __m512d {
        unsafe { std::mem::transmute::<[f64; 8], __m512d>(self.0) }
    }
    #[inline(always)]
    fn from(v: __m512d) -> Self {
        Self(unsafe { std::mem::transmute::<__m512d, [f64; 8]>(v) })
    }
}
macro_rules! op {
    ($trait:ident,$method:ident,$sign:tt,$simd:ident) => {
        impl $trait for Lane {
            type Output = Lane;
            #[inline(always)]
            fn $method(self,other:Lane) -> Lane {
                #[cfg(all(target_arch="x86_64",target_feature="avx512f"))]
                { Lane::from(unsafe{$simd(self.packed(),other.packed())}) }
                #[cfg(not(all(target_arch="x86_64",target_feature="avx512f")))]
                { Lane(from_fn(|i|self.0[i] $sign other.0[i])) }
            }
        }
        impl $trait<f64> for Lane {
            type Output = Lane;
            #[inline(always)]
            fn $method(self,other:f64) -> Lane {
                self $sign Lane([other;WIDTH])
            }
        }
        impl $trait<Lane> for f64 {
            type Output = Lane;
            #[inline(always)]
            fn $method(self,other:Lane) -> Lane {
                Lane([self;WIDTH]) $sign other
            }
        }
    };
}
op!(Add,add,+,_mm512_add_pd);
op!(Sub,sub,-,_mm512_sub_pd);
op!(Mul,mul,*,_mm512_mul_pd);
op!(Div,div,/,_mm512_div_pd);

impl AddAssign for Lane {
    #[inline(always)]
    fn add_assign(&mut self, other: Lane) {
        *self = *self + other
    }
}

impl SubAssign for Lane {
    #[inline(always)]
    fn sub_assign(&mut self, other: Lane) {
        *self = *self - other
    }
}

impl Neg for Lane {
    type Output = Lane;
    #[inline(always)]
    fn neg(self) -> Lane {
        Lane(self.0.map(|x| -x))
    }
}

pub fn definite(a: &Tangent) -> Mask {
    let mut l = [[ZERO; 9]; 9];
    let mut good = [true; WIDTH];
    for j in 0..9 {
        let mut d = a[j][j];
        for k in 0..j {
            d -= l[j][k] * l[j][k]
        }
        let above = d.positive();
        good = from_fn(|i| good[i] & above.0[i]);
        let over = ONE / above.select(d, ONE).sqrt();
        for i in j + 1..9 {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k]
            }
            l[i][j] = s * over;
        }
    }
    Mask(good)
}

#[inline(always)]
fn rotate(a: &mut Tangent, e: &mut Tangent, p: usize, q: usize) {
    let apq = a[p][q];
    let none = Mask(apq.0.map(|x| x == 0.0));
    let theta = (a[q][q] - a[p][p]) / (2.0 * none.select(ONE, apq));
    let sign = Mask(theta.0.map(|x| x >= 0.0)).select(ONE, -ONE);
    let t = none.select(ZERO, sign / (theta.abs() + (theta * theta + 1.0).sqrt()));
    let c = ONE / (t * t + 1.0).sqrt();
    let s = t * c;
    a[p][p] -= t * apq;
    a[q][q] += t * apq;
    a[p][q] = ZERO;
    a[q][p] = ZERO;
    for k in 0..9 {
        if k != p && k != q {
            let (kp, kq) = (a[k][p], a[k][q]);
            a[k][p] = c * kp - s * kq;
            a[k][q] = s * kp + c * kq;
            a[p][k] = a[k][p];
            a[q][k] = a[k][q];
        }
        let (kp, kq) = (e[p][k], e[q][k]);
        e[p][k] = c * kp - s * kq;
        e[q][k] = s * kp + c * kq;
    }
}

pub fn project(own: &mut Tangent, good: Mask) {
    if !Mask(good.0.map(|v| !v)).any() {
        return;
    }
    let mut a = *own;
    let mut e = [[ZERO; 9]; 9];
    let mut size = ZERO;
    for i in 0..9 {
        e[i][i] = ONE;
        for j in 0..9 {
            size += a[i][j] * a[i][j]
        }
    }
    for _ in 0..30 {
        let mut off = ZERO;
        for i in 0..9 {
            for j in 0..i {
                off += a[i][j] * a[i][j]
            }
        }
        if !Mask(from_fn(|k| off.0[k] > 1e-26 * size.0[k])).any() {
            break;
        }
        macro_rules! sweep {
            ($p:literal,$($q:literal),+) => {
                $(rotate(&mut a,&mut e,$p,$q);)+
                sweep!($($q),+);
            };
            ($p:literal) => {};
        }
        sweep!(0, 1, 2, 3, 4, 5, 6, 7, 8);
    }
    let diag: [Lane; 9] = from_fn(|k| a[k][k].positive().select(a[k][k], ZERO));
    for i in 0..9 {
        for j in 0..=i {
            let mut s = ZERO;
            for k in 0..9 {
                s += e[k][i] * diag[k] * e[k][j]
            }
            own[i][j] = good.select(own[i][j], s);
            own[j][i] = good.select(own[j][i], s);
        }
    }
}
