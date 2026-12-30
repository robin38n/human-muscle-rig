# 68. Results are reused by what made them, and models change only on purpose

Accepted 2026-12-30

The pipeline is too slow to run whole after every edit. A stale result is worse than a slow run.

**Decision.**
- A kept result records the code that ran and the files it read. It is made again only when one of these changes.
- The same inputs give the same model files, whatever the number of cores, the compiler, the processor or the graphics card.
- A better or faster method may change the numbers of the model. The change is measured, and all checks pass.
- A release is built from scratch.

**Rejected.**
- Keys from the source of every module: an edited comment rebuilt everything.
- Hand-written lists of the files read: a list repeatedly missed one.
- Keys from chosen parts of the models: a change outside them left a stale result.
- The same bits from each new method: this kept slow solvers.

**Consequences.** Records leave out environment variables and the clock. Code that starts a subprocess names the files that it reads. Renders from a graphics card are looked at, not compared byte for byte.
