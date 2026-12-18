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


def jump(skeleton, points, rest, qa, qb, ra, rb):
    """Where the ratio of a path jumps between rotations qa and qb (ratios ra and rb), or None where it changes
    smoothly: (share of the way, size)."""
    lo, hi = 0.0, 1.0
    for _ in range(STRETCH_HALVINGS):
        if abs(rb - ra) < JUMP:
            return None
        mid = (lo + hi) / 2
        rm = stretch.length(skeleton, points, pose.slerp(qa, qb, mid)) / rest
        if abs(rm - ra) >= abs(rb - rm):
            hi, rb = mid, rm
        else:
            lo, ra = mid, rm
    if abs(rb - ra) < JUMP:
        return None
    return (lo + hi) / 2, rb - ra


_stretch = {}


def _stretch_setup(skeleton, paths):
    _stretch.update(skeleton=skeleton, paths=paths, rest=[stretch.length(skeleton, p) for p in paths.values()])


def _stretch_ratios(qs):
    sk, paths, rest = _stretch["skeleton"], _stretch["paths"], _stretch["rest"]
    out = []
    for q in qs:
        world = pose.world_matrices(sk, q)  # the frame is posed once for all paths
        out.append([stretch.length(sk, p, q, world) / r for p, r in zip(paths.values(), rest)])
    return np.array(out)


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
        chunks = [frames[i : i + 24] for i in range(0, len(frames), 24)]
        found = parallel.imap(_stretch_ratios, chunks, _stretch_setup, (skeleton, paths))
        return list(np.concatenate(list(found)))

    if store:
        R = np.stack(kept.each("stretch-ratios", measure, list(Q), skeleton, paths))
        if measuring:
            log(f"stretch measured in {measuring[0]} frames ({len(Q) - measuring[0]} kept)")
    else:
        R = np.concatenate(list(parallel.imap(_stretch_ratios, [Q[i : i + 24] for i in range(0, len(Q), 24)],
                                              _stretch_setup, (skeleton, paths))))  # fmt: skip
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
    rest = [stretch.length(sk, p) for p in paths.values()]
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
    jumps = {"clip frame": [], "sweep": []}
    for name, Q in [(c["name"], c["rotations"]) for c in clips] + [(name, sweeps[name]) for name in sweeps]:
        ratios, kind = R[name], "sweep" if name in sweeps else "clip frame"
        for n, s in zip(*np.nonzero(np.abs(np.diff(ratios, axis=0)) >= JUMP)):
            found = jump(sk, paths[ids[s]], rest[s], Q[n], Q[n + 1], ratios[n, s], ratios[n + 1, s])
            if found is not None:
                t, size = found
                where = f"{ids[s]} {size:+.3f} at {name} {'frame' if kind == 'clip frame' else 'step'} {n + t:.2f}"
                jumps[kind].append((abs(size), where))
    problems += [f"jump: {what}" for _, what in sorted(jumps["clip frame"] + jumps["sweep"], reverse=True)[:5]]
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
        + f"jumps: {len(jumps['clip frame'])} in clip frames"
        + ("" if own else f", {len(jumps['sweep'])} in sweeps")
        + f" (largest change between clip frames {steepest:.3f})"
    )
    return not problems, "; ".join(problems + [detail])
