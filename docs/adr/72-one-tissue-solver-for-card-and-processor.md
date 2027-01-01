# 72. The tissue solver is written once, for the graphics card and the processor

Accepted 2026-12-31

With a graphics card the muscles' volumes come to rest in half the time. Most computers that build the model have none.

**Decision.**
- The mechanics of the tissue are kernels in Python. Warp compiles them for the card and for the processor.
- Only the factor of the matrix exists twice: in tiles for the card, in fronts for the processor.
- The card solves large systems. The processor solves small ones, as the card waits between short tasks.
- A solution takes its steps by the same rules on both.
- The processor builds a region. Thus its key is the same everywhere.

**Rejected.**
- CUDA beside Rust: each change of the mechanics is made twice.
- Several poses in one process: they are no faster.
- Steps of their own for the card: an arm comes to rest 2 mm elsewhere.

**Consequences.** This takes back what [ADR 67](67-numerical-work-is-rust.md) says of Rust, for this solver only. The card adds in any order, so its sums differ in the last digits. A pose with two places of rest can end in either.
