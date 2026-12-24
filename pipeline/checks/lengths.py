"""The stretch check (ADR 11): the line paths' lengths over their rest lengths in poses, clip frames and range sweeps,
within bounds and without jumps."""

import numpy as np

from .. import kept, parallel, pose, rays, stretch
from . import keep_worst
from .files import _metadata

# the stretch (ADR 11): every ratio lies within STRETCH_BOUNDS in every pose, clip frame and range sweep. A line
# path shortens to 0.34 (pronator quadratus, the forearm turned in) and lengthens to 2.06 (pectoralis major's
# abdominal part, the arm overhead) in the first build; a path looping round a joint or on a wrong bone goes further
STRETCH_BOUNDS = (0.25, 2.5)
# between neighbouring clip frames and sweep steps a ratio changes smoothly: a change that halving the step
# STRETCH_HALVINGS times leaves at JUMP or more is a jump (smooth changes shrink below 1e-5 by then)
JUMP = 0.005
STRETCH_HALVINGS = 16
SWEEP_STEPS = 12  # from rest to the end of each range sweep
NEUTRAL = ("rest", "stand")  # poses that stretch nothing (stretch.STRETCHED)


def mirrored(skeleton, local_q):
    """The mirror image of local joint rotations (J, 4) across the body's midplane (x = 0)."""
    out = np.empty_like(local_q)
    out[skeleton.mirror] = local_q * [1.0, -1.0, -1.0, 1.0]
    return out


def jumps(skeleton, paths, rest, Q, at, of, ra, rb):
    """Where the ratio of a path jumps between two frames: [(which way, share of it, size)] of the ways on which it does
    not change smoothly. Way k leads from frame at[k] of the local rotations Q (n, J, 4) to the one after it; the path
    of[k] of the list `paths`, as long at `rest`, has the ratios ra[k] and rb[k] at its ends. The middle of two frames
    is posed once for all the paths that look there."""
    lo, hi, ra, rb = np.zeros(len(ra)), np.ones(len(ra)), np.array(ra), np.array(rb)
    left = np.arange(len(ra))
    for halving in range(STRETCH_HALVINGS + 1):
        left = left[np.abs(rb[left] - ra[left]) >= JUMP]
        if halving == STRETCH_HALVINGS or not len(left):
            break
        mid = (lo[left] + hi[left]) / 2
        (begin, share), row = np.unique([at[left], mid], axis=1, return_inverse=True)
        begin = begin.astype(np.int64)
        frames = stretch.Frames(skeleton, pose.slerp(Q[begin], Q[begin + 1], share[:, None, None]))
        rm = np.empty(len(left))
        for p in np.unique(of[left]):
            mine = np.flatnonzero(of[left] == p)
            rm[mine] = stretch.length(skeleton, paths[p], frames=frames, rows=row[mine]) / rest[p]
        first = np.abs(rm - ra[left]) >= np.abs(rb[left] - rm)  # the larger change lies in the first half
        a, b = left[first], left[~first]
        hi[a], rb[a] = mid[first], rm[first]
        lo[b], ra[b] = mid[~first], rm[~first]
    return [(int(k), (lo[k] + hi[k]) / 2, rb[k] - ra[k]) for k in left]


BLOCK = 512  # frames measured together
WAYS = 4096  # frames between which jumps are looked for together


def measured(skeleton, paths, Q):
    """The ratios (n, paths) of the paths in the frames with local rotations Q (n, J, 4)."""
    found, rest = [], stretch.lengths_at_rest(skeleton, paths)
    for k in range(0, len(Q), BLOCK):
        frames = stretch.Frames(skeleton, Q[k : k + BLOCK])  # posed once for all paths
        found.append([stretch.length(skeleton, p, frames=frames) / r for p, r in zip(paths.values(), rest)])
    return np.concatenate([np.array(ratios).T for ratios in found])


def stretch_ratios(skeleton, paths, series, log=print, store=True):
    """{name: ratios (n, structures)} of every series {name: local rotations (n, J, 4)}, in the order of `paths`.
    Kept per frame while the paths, the skeleton and what measures them are as they were (kept.each); `store` False
    keeps nothing (the series of a motion file are not those of the build)."""
    names = list(series)
    if not names:
        return {}
    Q = np.concatenate([series[name] for name in names])
    if not len(Q):
        return {name: np.empty((0, len(paths))) for name in names}
    measuring = []

    def measure(frames):
        measuring.append(len(frames))
        return list(measured(skeleton, paths, np.array(frames)))

    if store:
        R = np.stack(kept.each("stretch-ratios", measure, list(Q), skeleton, paths))
        if measuring:
            log(f"stretch measured in {measuring[0]} frames ({len(Q) - measuring[0]} kept)")
    else:
        R = measured(skeleton, paths, Q)
    ends = np.cumsum([len(series[name]) for name in names])
    return dict(zip(names, np.split(R, ends[:-1])))


def check_stretch(m, clips, motion, log=print, paths=None, poses=None, values=None):
    """The stretch of the paths the metadata lists (ADR 11), judged without anatomy per pose, in every authored pose and
    clip frame and along every range sweep, from rest to its end in SWEEP_STEPS:
    - bounds: every ratio within STRETCH_BOUNDS;
    - jumps: none between neighbouring clip frames or sweep steps;
    - symmetry: a pose and its mirror image give mirrored ratios, to 1e-5 (the metadata rounds the paths to 1e-6);
    - neutral: rest gives 1 and NEUTRAL stretch nothing.
    For a motion file (`pipeline motion`) give `paths` ({id: [Point]}, as stretch.listed reads them from the metadata)
    and `poses`, the names of its poses: then only those poses, their mirror images and `clips` are judged, by the
    bounds, the jumps and the symmetry; the sweeps and the neutral poses are the model's, and the build judges them.
    """
    sk = m.skeleton
    own = poses is not None
    if paths is None:
        paths = stretch.listed(sk, _metadata()["structures"])
    poses = list(poses if own else motion.poses)
    ids = list(paths)
    identity = np.tile(pose.IDENTITY, (len(sk.names), 1))
    steps = np.linspace(0.0, 1.0, SWEEP_STEPS + 1)[:, None, None]
    series = {f"pose {name}": motion.local(name)[0][None] for name in poses}
    series |= {f"mirrored {name}": mirrored(sk, motion.local(name)[0])[None] for name in poses}
    series |= {clip["name"]: clip["rotations"] for clip in clips}
    sweeps = {}
    if not own:
        sweeps = {f"sweep {name}": pose.slerp(identity, q, steps) for name, q in rays.sweeps(motion).items()}
    R = stretch_ratios(sk, paths, series | sweeps, log, store=not own)
    for name, ratios in R.items():
        if name.startswith("mirrored ") or name in sweeps:
            continue
        example = name if name.startswith("pose ") else f"clip {name}"
        keep_worst(values, example, "full", "stretch_low", float(ratios.min()))
        keep_worst(values, example, "full", "stretch_high", float(ratios.max()))
        if len(ratios) > 1:
            keep_worst(values, example, "full", "stretch_step", float(np.abs(np.diff(ratios, axis=0)).max()))
    problems = []
    # bounds
    low, high = (1.0, ""), (1.0, "")
    for name, ratios in R.items():
        if name.startswith("mirrored"):
            continue
        n, s = np.unravel_index(ratios.argmin(), ratios.shape)
        if ratios[n, s] < low[0]:
            low = (float(ratios[n, s]), f"{ids[s]} in {name}" + (f" step {n}" if name in sweeps else ""))
        n, s = np.unravel_index(ratios.argmax(), ratios.shape)
        if ratios[n, s] > high[0]:
            high = (float(ratios[n, s]), f"{ids[s]} in {name}" + (f" step {n}" if name in sweeps else ""))
    problems += [f"{where} {r:.2f} outside {STRETCH_BOUNDS}" for r, where in (low, high)
                 if not STRETCH_BOUNDS[0] <= r <= STRETCH_BOUNDS[1]]  # fmt: skip
    # jumps, per kind as (size, where)
    jumped, rest = {"clip frame": [], "sweep": []}, stretch.lengths_at_rest(sk, paths)
    ways = {clip["name"]: clip["rotations"] for clip in clips} | sweeps
    names, first = list(ways), np.cumsum([0, *(len(q) for q in ways.values())])
    steep = [np.nonzero(np.abs(np.diff(R[name], axis=0)) >= JUMP) for name in names]
    if names:
        Q, of = np.concatenate(list(ways.values())), np.concatenate([s for _, s in steep])
        at = np.concatenate([n + start for (n, _), start in zip(steep, first)])
        ra, rb = (np.concatenate([R[name][n + k, s] for name, (n, s) in zip(names, steep)]) for k in (0, 1))
        for part in parallel.runs(len(Q), WAYS):
            here = np.flatnonzero((at >= part.start) & (at < part.stop))
            for k, t, size in jumps(sk, list(paths.values()), rest, Q, at[here], of[here], ra[here], rb[here]):
                k = here[k]
                series = int(np.searchsorted(first, at[k], side="right")) - 1
                kind, step = ("sweep", "step") if names[series] in sweeps else ("clip frame", "frame")
                where = f"{names[series]} {step} {at[k] - first[series] + t:.2f}"
                jumped[kind].append((abs(size), f"{ids[of[k]]} {size:+.3f} at {where}"))
    problems += [f"jump: {what}" for _, what in sorted(jumped["clip frame"] + jumped["sweep"], reverse=True)[:5]]
    # symmetry
    twin = {sid: f"{sid[:-2]}{'_l' if sid.endswith('_r') else '_r'}" for sid in ids if sid[-2:] in ("_r", "_l")}
    order = [ids.index(twin[sid]) if sid in twin else None for sid in ids]
    paired = [s for s, o in enumerate(order) if o is not None]
    twins = [order[s] for s in paired]
    # a file of clips alone has no pose to mirror
    worst = max((float(np.abs(R[f"mirrored {name}"][0][twins] - R[f"pose {name}"][0][paired]).max(initial=0.0))
                 for name in poses), default=0.0)  # fmt: skip
    if worst > 1e-5:
        problems.append(f"a pose and its mirror image differ by {worst:.1e}")
    # neutral
    if not own:
        if np.abs(R["pose rest"] - 1).max() > 1e-9:
            problems.append("rest does not give 1")
        for name in NEUTRAL:
            over = [ids[s] for s in np.flatnonzero(R[f"pose {name}"][0] >= stretch.STRETCHED)]
            problems += [f"pose {name} stretches {', '.join(over)}"] if over else []
        neutral = max(float(R[f"pose {name}"].max()) for name in NEUTRAL)

    counts = {"pose": len(poses), "clip frame": sum(len(c["rotations"]) for c in clips)}
    if not own:
        counts["sweep step"] = len(sweeps) * (SWEEP_STEPS + 1)
    steepest = max((float(np.abs(np.diff(R[c["name"]], axis=0)).max(initial=0.0)) for c in clips), default=0.0)
    detail = (
        f"{', '.join(f'{n} {kind}s' for kind, n in counts.items())}, {len(ids)} paths; ratios {low[0]:.2f} ({low[1]}) "
        f"to {high[0]:.2f} ({high[1]}), limit {STRETCH_BOUNDS[0]:g} to {STRETCH_BOUNDS[1]:g}; mirror images agree to "
        f"{worst:.0e}; "
        + ("" if own else f"neutral poses at most {neutral:.3f}; ")
        + f"jumps: {len(jumped['clip frame'])} in clip frames"
        + ("" if own else f", {len(jumped['sweep'])} in sweeps")
        + f" (largest change between clip frames {steepest:.3f})"
    )
    return not problems, "; ".join(problems + [detail])
