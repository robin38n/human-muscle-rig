#![allow(dead_code)]

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::slice;

pub trait Real: Copy + Into<f64> {
    fn rounded(value: f64) -> Self;
}

impl Real for f32 {
    fn rounded(value: f64) -> Self {
        value as Self
    }
}

impl Real for f64 {
    fn rounded(value: f64) -> Self {
        value
    }
}

#[inline(always)]
pub fn added_as_scipy_rounds(sum: f64, a: f64, b: f64) -> f64 {
    if cfg!(target_arch = "aarch64") { a.mul_add(b, sum) } else { sum + a * b }
}

pub fn lower<T: PartialOrd>(a: T, b: T) -> T {
    if a < b { a } else { b }
}

pub fn higher<T: PartialOrd>(a: T, b: T) -> T {
    if a > b { a } else { b }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Given<'a, T> {
    at: *const T,
    many: usize,
    held: PhantomData<&'a [T]>,
}

impl<'a, T> From<&'a [T]> for Given<'a, T> {
    fn from(values: &'a [T]) -> Self {
        Self { at: values.as_ptr(), many: values.len(), held: PhantomData }
    }
}

impl<T> Deref for Given<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.at, self.many) }
    }
}

#[repr(C)]
pub struct Filled<'a, T> {
    at: *mut T,
    many: usize,
    held: PhantomData<&'a mut [T]>,
}

impl<T> Deref for Filled<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.at, self.many) }
    }
}

impl<T> DerefMut for Filled<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.at, self.many) }
    }
}

impl<'a, T> Filled<'a, T> {
    pub fn among_threads(self) -> Shared<'a, T> {
        Shared { at: self.at, many: self.many, held: PhantomData }
    }
}

#[repr(C)]
pub struct Shared<'a, T> {
    at: *mut T,
    many: usize,
    held: PhantomData<&'a mut [T]>,
}

impl<T> Clone for Shared<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Shared<'_, T> {}

impl<'a, T> Shared<'a, T> {
    pub fn address(self, from: usize, many: usize) -> *mut T {
        assert!(from <= self.many && many <= self.many - from);
        unsafe { self.at.add(from) }
    }

    pub unsafe fn part_of_this_thread_alone(self, from: usize, many: usize) -> &'a mut [T] {
        unsafe { slice::from_raw_parts_mut(self.address(from, many), many) }
    }

    pub unsafe fn part_nobody_writes(self, from: usize, many: usize) -> &'a [T] {
        unsafe { slice::from_raw_parts(self.address(from, many), many) }
    }
}
