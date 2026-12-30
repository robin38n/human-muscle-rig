# 66. Compiled parts are plain Rust, without packages

Accepted 2026-12-30. Superseded by [ADR 67](67-numerical-work-is-rust.md).

The longest steps of the pipeline need compiled code. It was C until now.

**Decision.**
- A compiled part is one file, `pipeline/*.rs`. `rustc` compiles it when it is first needed, and Python calls it.
- It uses Rust's standard library only, without Cargo and crates.
- NumPy and SciPy can do the same work with the same result. The model builds without Rust too.
- A step moves to Rust if that saves much time and keeps every bit.
- Python divides the work among the cores. A compiled part starts no threads.

**Rejected.**
- C: it is as fast, but an error in it goes on with wrong values. Rust stops.
- Crates and Cargo: each crate brings a licence and has to be kept up to date.
- Numba or Cython: one more package, for the same speed.
- The whole pipeline in Rust: the last bits come from the solvers of NumPy and SciPy, and Blender takes orders only from Python.

**Consequences.** A step in Rust exists twice, and a test compares both. A change of one is a change of the other.
