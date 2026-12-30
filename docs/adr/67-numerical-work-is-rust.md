# 67. Numerical work is done in Rust

Accepted 2026-12-30

Each numerical step existed twice, in Rust and in NumPy or SciPy, with the same bits. That kept slow solvers.

**Decision.**
- Work on many numbers is Rust, in `pipeline/*.rs`. Python calls it. A new step has no second version.
- Rust is necessary to build the model.
- The code uses Rust's standard library only, without Cargo and crates.
- Python divides the work among the cores. Rust starts no threads.
- A solver runs until its result settles. A fixed rule chooses between results that are equally good. Thus a very small change of the input makes a very small change of the model.

**Rejected.**
- C: an error in it goes on with wrong values. Rust stops.
- Crates: each brings a licence and has to be kept up to date.
- SciPy for the rest: loading it takes longer than most of the work.
- Marching cubes in Rust: the licence of scikit-image's tables cannot be settled, and others change every mesh.
- The whole pipeline in Rust: Blender takes orders only from Python.

**Consequences.** Tests hold a step to cases with a known answer.
