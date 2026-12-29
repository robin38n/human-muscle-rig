"""The checks of the lines along which the muscles run. The stretch check (ADR 63): the line paths' lengths over their
rest lengths in poses, clip frames and range sweeps, within bounds and without jumps. And which way each muscle pulls at
the joints it passes, on the path of its stretch and on the lines of its work (rig/muscles.yaml)."""

import numpy as np

from .. import kept, limits, lines, parallel, pose, pulls, rays, stretch
from . import keep_worst
from .files import _metadata

# the stretch (ADR 63): every ratio lies within STRETCH_BOUNDS in every pose, clip frame and range sweep. A line
# path shortens to 0.34 (pronator quadratus, the forearm turned in) and lengthens to 2.06 (pectoralis major's
# abdominal part, the arm overhead) in the first build; a path looping round a joint or on a wrong bone goes further
STRETCH_BOUNDS = (0.25, 2.5)
# between neighbouring clip frames and sweep steps a ratio changes smoothly: a change that halving the step
# STRETCH_HALVINGS times leaves at JUMP or more is a jump (smooth changes shrink below 1e-5 by then)
JUMP = 0.005
STRETCH_HALVINGS = 16
SWEEP_STEPS = 12  # from rest to the end of each range sweep
EASED = 1.1  # times its length at rest: the most a structure lengthens in `stand`, where the supinator has 1.04

# which way the muscles pull, in steps of so many degrees over the range of each rotation
TURN = 5.0
# metres: a lever arm below this is none. Those measured of one muscle at one joint lie further apart from body to body.
LEVER = 0.003
TURNING = 20.0  # degrees to both sides of where a muscle comes to pull the other way, in which it may do either
# times its length: the most by which a muscle lengthens otherwise along the line for its stretch alone than along those
# of its work together. A stretch shows from 0.045 on and in full at 0.2.
APART = 0.1
# The pose that a rotation is judged in where the rest pose is none in which one speaks of it: the arm out to the side
# before it is taken forward and back, the knee bent where the hip bends or the shin turns.
JUDGED_IN = {
    "upper_arm.horizontal": {"upper_arm": {"abduction": 90.0}},
    "thigh.flexion": {"shin": {"flexion": 90.0}},
    "shin.rotation": {"shin": {"flexion": 60.0}},
}


def mirrored(skeleton, local_q):
    """The mirror image of local joint rotations (J, 4) across the body's midplane (x = 0)."""
    out = np.empty_like(local_q)
    out[skeleton.mirror] = local_q * [1.0, -1.0, -1.0, 1.0]
    return out


def jumps(skeleton, paths, rest, Q, at, of, ra, rb):
    """Where the ratio of a path jumps between two frames (`leaps`), the path of[k] of the list `paths` being as long
    at `rest`."""

    def posed(Q):
        frames = stretch.Frames(skeleton, Q)
        return lambda p, rows: stretch.length(skeleton, paths[p], frames=frames, rows=rows) / rest[p]

    return leaps(posed, Q, at, of, ra, rb)


def leaps(posed, Q, at, of, ra, rb):
    """Where a ratio jumps between two frames: [(which way, share of it, size)] of the ways on which it does not change
    smoothly. Way k leads from frame at[k] of the local rotations Q (n, J, 4) to the one after it; the ratio of[k] is
    ra[k] and rb[k] at its ends. `posed(frames)` gives a function of a ratio's number and rows of these frames that
    measures it there: the middle of two frames is posed once for all that look there."""
    lo, hi, ra, rb = np.zeros(len(ra)), np.ones(len(ra)), np.array(ra), np.array(rb)
    left = np.arange(len(ra))
    for halving in range(STRETCH_HALVINGS + 1):
        left = left[np.abs(rb[left] - ra[left]) >= JUMP]
        if halving == STRETCH_HALVINGS or not len(left):
            break
        mid = (lo[left] + hi[left]) / 2
        (begin, share), row = np.unique([at[left], mid], axis=1, return_inverse=True)
        begin = begin.astype(np.int64)
        ratio = posed(pose.slerp(Q[begin], Q[begin + 1], share[:, None, None]))
        rm = np.empty(len(left))
        for p in np.unique(of[left]):
            mine = np.flatnonzero(of[left] == p)
            rm[mine] = ratio(p, row[mine])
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
    """The stretch of the paths the metadata lists (ADR 63), judged without anatomy per pose, in every authored pose and
    clip frame and along every range sweep, from rest to its end in SWEEP_STEPS:
    - bounds: every ratio within STRETCH_BOUNDS;
    - jumps: none between neighbouring clip frames or sweep steps;
    - symmetry: a pose and its mirror image give mirrored ratios, to 1e-5 (the metadata rounds the paths to 1e-6);
    - at ease: rest gives 1 and `stand`, whose lengths a stretch is measured against, at most EASED.
    For a motion file (`pipeline motion`) give `paths` ({id: [Point]}, as stretch.listed reads them from the metadata)
    and `poses`, the names of its poses: then only those poses, their mirror images and `clips` are judged, by the
    bounds, the jumps and the symmetry; the sweeps and the pose at ease are the model's, and the build judges them.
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
    # at ease
    if not own:
        if np.abs(R["pose rest"] - 1).max() > 1e-9:
            problems.append("rest does not give 1")
        eased = R[f"pose {stretch.RELAXED}"][0]
        over = [ids[s] for s in np.flatnonzero(eased > EASED)]
        problems += [f"pose {stretch.RELAXED} lengthens {', '.join(over)} past {EASED:g}"] if over else []

    counts = {"pose": len(poses), "clip frame": sum(len(c["rotations"]) for c in clips)}
    if not own:
        counts["sweep step"] = len(sweeps) * (SWEEP_STEPS + 1)
    steepest = max((float(np.abs(np.diff(R[c["name"]], axis=0)).max(initial=0.0)) for c in clips), default=0.0)
    detail = (
        f"{', '.join(f'{n} {kind}s' for kind, n in counts.items())}, {len(ids)} paths; ratios {low[0]:.2f} ({low[1]}) "
        f"to {high[0]:.2f} ({high[1]}), limit {STRETCH_BOUNDS[0]:g} to {STRETCH_BOUNDS[1]:g}; mirror images agree to "
        f"{worst:.0e}; "
        + ("" if own else f"standing at ease at most {eased.max():.3f} (limit {EASED:g}); ")
        + f"jumps: {len(jumped['clip frame'])} in clip frames"
        + ("" if own else f", {len(jumped['sweep'])} in sweeps")
        + f" (largest change between clip frames {steepest:.3f})"
    )
    return not problems, "; ".join(problems + [detail])


def ranges(skeleton, motion):
    """{rotation: (angles, local rotations (n, J, 4))}: every rotation of a target of a pose ("forearm.flexion") from
    one end of its range to the other, as far as a body can take it (limits.Together), in steps of TURN or less."""
    together, out = limits.Together(skeleton), {}
    for target, rotations in limits.spans(skeleton).items():
        for rotation, ends in rotations.items():
            name = f"{target}.{rotation}"
            held = JUDGED_IN.get(name, {})
            low, high = ends["limit"]
            if target not in skeleton.chains:
                low, high = together.room(skeleton.joints(target)[0], rotation, motion.angles(held))
            angles = np.linspace(low, high, int(np.ceil((high - low) / TURN)) + 1)
            posed = []
            for angle in angles:
                turned = {rotation: limits.shared(skeleton, target, rotation, float(angle))}
                posed.append(motion.solve({**held, target: {**held.get(target, {}), **turned}}))
            out[name] = angles, np.array(posed)
    return out


def against(angles, lengths, way, over):
    """(metres, degrees): the longest lever arm with which a line that is so long at these angles of a rotation turns
    the joint against its `way` (lines.does), and where."""
    middle = (angles[1:] + angles[:-1]) / 2
    wanted = np.full(len(middle), float(way))
    if over is not None:
        wanted = np.where(np.abs(middle - over) < TURNING, 0.0, np.where(middle < over, way, -way))
    wrong = wanted * np.diff(lengths) / np.radians(np.diff(angles))
    worst = int(wrong.argmax())
    return float(wrong[worst]), float(middle[worst])


def check_pulling(m, clips, motion, paths=None, does=None):
    """Which way the muscles pull at the joints they pass, on the paths of the stretch that the metadata lists and on
    the lines of the work; the right side, which the left mirrors:
    - direction: over the range of each rotation no muscle turns the joint against what rig/muscles.yaml says it does by
      a lever arm over LEVER, its lines together by their force;
    - one length: a muscle with a line for its stretch alone lengthens along it as along its others together, by their
      force, within APART of its length, over these ranges and in every clip frame;
    - jumps: no path and no line changes its length at once, over these ranges and between neighbouring clip frames;
    - every muscle and tendon has its entry in the table, and every rotation there is one of the rig.
    `paths` ({id: [Point]}) and `does` in place of the metadata's and the table's."""
    sk, pull = m.skeleton, pulls.Pulls(m)
    paths = stretch.listed(sk, _metadata()["structures"]) if paths is None else paths
    paths = {sid.removesuffix("_r"): points for sid, points in paths.items() if not sid.endswith("_l")}
    does = lines.does() if does is None else does
    turned = ranges(sk, motion)
    series = {name: q for name, (_, q) in turned.items()} | {f"clip {c['name']}": c["rotations"] for c in clips}
    Q, ends = np.concatenate(list(series.values())), np.cumsum([len(q) for q in series.values()])
    first = dict(zip(series, [0, *ends]))
    right = pull.strand_side == "r"
    strands = pull.strand_muscle[right]

    def of_lines(Q):
        return pull.lengths(pose.world_matrices(sk, Q))[:, right]

    def posed(Q):
        lengths = of_lines(Q) / rest["work"]
        return lambda line, rows: lengths[rows, line]

    rest = {"stretch": np.array(stretch.lengths_at_rest(sk, paths))}
    rest["work"] = of_lines(np.tile(pose.IDENTITY, (1, len(sk.names), 1)))[0]
    ratios = {"stretch": measured(sk, paths, Q), "work": of_lines(Q) / rest["work"]}
    together = (strands[:, None] == np.array(pull.muscles)) * pull.share[right, None]
    longer = {
        "stretch": dict(zip(paths, ((ratios["stretch"] - 1) * rest["stretch"]).T)),
        "work": dict(zip(pull.muscles, ((ratios["work"] - 1) * rest["work"] @ together).T)),
    }

    def step_of(row):
        name = list(series)[np.searchsorted(ends, row, side="right")]
        return name, row - first[name]

    unnamed = sorted({*paths, *pull.muscles} - set(does))
    unknown = sorted(f"{name} of {muscle}" for muscle, own in does.items() for name in own if name not in turned)
    problems = [f"rig/muscles.yaml does not say what {', '.join(unnamed)} does"] if unnamed else []
    problems += [f"rig/muscles.yaml has rotations that the rig has not: {', '.join(unknown)}"] if unknown else []
    found = []
    for kind, muscles in longer.items():
        for muscle, along in muscles.items():
            for name in does.get(muscle, {}).keys() & turned:
                angles = turned[name][0]
                rows = slice(first[name], first[name] + len(angles))
                arm, angle = against(angles, along[rows], *does[muscle][name])
                found.append((arm, f"{muscle} at {name} {angle:.0f} ({kind})"))
    found.sort(reverse=True)
    wrong = [f"{where} turns it the wrong way by {arm * 100:.1f} cm" for arm, where in found if arm > LEVER]
    problems += wrong[:5] + ([f"and {len(wrong) - 5} more"] if len(wrong) > 5 else [])

    alone = {line.muscle for line in lines.load(sk) if line.newtons is None} & {*pull.muscles}
    apart = [(0.0, "none")]
    for muscle, own in zip(paths, rest["stretch"]):
        if muscle in alone:
            by = np.abs(longer["stretch"][muscle] - longer["work"][muscle]) / own
            apart.append((float(by.max()), "{} at {} step {}".format(muscle, *step_of(int(by.argmax())))))
    apart.sort(reverse=True)
    problems += [f"{where} is stretched otherwise than it pulls by {by:.2f}" for by, where in apart if by > APART][:5]

    jumped = []
    find = {
        "stretch": lambda *ways: jumps(sk, list(paths.values()), rest["stretch"], Q, *ways),
        "work": lambda *ways: leaps(posed, Q, *ways),
    }
    for kind, own in (("stretch", list(paths)), ("work", strands)):
        at, of = np.nonzero(np.abs(np.diff(ratios[kind], axis=0)) >= JUMP)
        within = ~np.isin(at, ends - 1)  # not from the end of one series to the start of the next
        at, of = at[within], of[within]
        for k, share, size in find[kind](at, of, ratios[kind][at, of], ratios[kind][at + 1, of]):
            name, step = step_of(at[k])
            jumped.append((abs(size), f"{own[of[k]]} {size:+.3f} at {name} step {step + share:.2f} ({kind})"))
    problems += [f"jump: {where}" for _, where in sorted(jumped, reverse=True)[:5]]
    detail = (
        f"{len(found)} directions of {len(paths)} paths of the stretch and {len(strands)} lines of work over "
        f"{len(turned)} ranges; the furthest the wrong way {found[0][0] * 100:.2f} cm (limit {LEVER * 100:g}), "
        f"{found[0][1]}; a line for the stretch alone at most {apart[0][0]:.2f} of a muscle's length from the others "
        f"(limit {APART:g}), {apart[0][1]}; {len(jumped)} jumps in {len(Q)} steps and frames"
    )
    return not problems, "; ".join(problems + [detail])
