"""The record of the examples (DESIGN §36): every value the checks measure, per example pose and clip, on both models.

Every run of the checks (`pipeline all`, `pipeline verify`) writes them to build/verify/values.json; the tracked
tests/data/record.json holds them as recorded. tests/test_record.py fails where a value is worse than recorded by more
than NOISE, and where an example, a model or a measure is on one side only, so that no limit can hide an example getting
worse. `uv run python -m pipeline record` records the values of the last run on purpose; better values pass and may be
recorded.

Values are per example, the worst over its frames as the checks sample them: shares are fractions, distances metres,
angles degrees, volume and stretch ratios.
"""

import json
from functools import cache, partial

import numpy as np

from . import anchors, balance, pose, stretch
from .checks import body, holds, lengths, surface
from .checks.files import _metadata
from .paths import BODIES, BODY, ROOT, build_of


def files_of(body):
    """The values of the last run on a body, and their record: each body has its own (DESIGN §43)."""
    name = "record.json" if body == BODIES[0] else f"record.{body}.json"
    return build_of(body) / "verify" / "values.json", ROOT / "tests" / "data" / name


VALUES, RECORD = files_of(BODY)
LOWER_WORSE = {"volume_low", "stretch_low", "balance", "balance_held"}  # the others are worse when higher
# how much a value may come out worse than recorded without counting: the run-to-run noise. Two runs on this machine
# give the same values. Every rest position moved by one float32 step at random, as another machine's arithmetic may
# move it, changed the shares of distorted and flipped triangles by up to 2.5e-5 (a triangle of the lighter model),
# see-through by 1.5e-4 (rays at a face's edge), distances by 1e-6 m and nothing else; these allow about three times
# that, or a few triangles, points or tenths of a millimetre (DESIGN §36)
NOISE = {
    "distorted": 1e-4, "flipped": 1e-4, "crossing": 1e-4, "see_through": 5e-4, "follow": 1e-4,
    "volume_low": 1e-4, "volume_high": 1e-4, "stretch_low": 1e-4, "stretch_high": 1e-4, "stretch_step": 1e-4,
    "limbs_upper": 1e-4, "limbs_lower": 1e-4, "miss": 1e-4, "gap": 1e-4, "sunk": 1e-4, "pressed": 1e-4, "loop": 1e-4,
    "off": 1e-4, "slide": 1e-4, "roll": 0.05, "inside": 1e-4, "outside": 1e-4, "grip": 0.05, "grip_slide": 1e-4,
    "balance": 1e-4, "balance_held": 1e-4, "strap": 1e-4, "band_short": 1e-4, "band_over": 1e-4, "band_body": 1e-4,
    "band_props": 1e-4,
}  # fmt: skip
DIGITS = 6


def _worst(out, example, variant, measure, value):
    if value is None or not np.isfinite(value):
        return
    entry = out.setdefault(example, {}).setdefault(variant, {})
    lower = measure in LOWER_WORSE
    if measure not in entry or (value < entry[measure] if lower else value > entry[measure]):
        entry[measure] = float(value)


def _examples(motion, clips):
    """[(example, frame name, local rotations)] of every pose and clip frame, and the sampled clips by example."""
    frames = [(f"pose {name}", f"pose {name}", motion.local(name)[0]) for name in motion.poses]
    for clip in clips:
        frames += [(f"clip {clip['name']}", f"{clip['name']} frame {f}", q) for f, q in enumerate(clip["rotations"])]
    return frames


def _holds(out, m, named, setups, poses, clips, shown, variant, light, memo=None, surface_of=None, closed=None):
    """Anchors and props per example, as holds.check_anchors measures them (`light` the closed surface); frames the
    check measured are taken from `memo`."""
    sk = m.skeleton
    surface_of = holds.Surface(shown) if surface_of is None else surface_of
    if closed is None:
        closed = surface_of if shown is light else holds.Surface(light)

    def judge(example, q, root, setup, held, touches=()):
        props_ = setups.get(setup, {})
        found, _ = holds.once_against_props(memo, m, surface_of, shown, q, root, props_, held, light, closed)
        if touches:
            on_body, _ = holds.against_body(m, shown.layers, pose.world_matrices(sk, q, root), touches)
            found = {k: max(v, on_body.get(k, (0.0, "")), key=lambda e: e[0]) for k, v in found.items()}
        for measure, (metres, _) in found.items():
            _worst(out, example, variant, measure, metres)

    for where, q, root, setup, hold in poses:
        hold = {a: h for a, h in (hold or {}).items() if h["kind"] != anchors.PIN}
        held = [(anchor, target, hold[anchor.name]["prop"]) for anchor, target in anchors.held(hold, named).items()]
        judge(where, q, root, setup, held, anchors.touches(hold, named))
    for name, rotations, root, held_by, setup, loops in clips:
        held = anchors.held_frames(sk, m.layers, rotations, root, held_by, named)
        touching = anchors.touch_frames(held_by, named, len(rotations))
        for f in range(len(rotations)):
            judge(f"clip {name}", rotations[f], root[f], setup, held[f], touching[f])
        if loops:
            posed = [surface_of.posed(pose.skin_matrices(sk, pose.world_matrices(sk, rotations[f], root[f])))
                     for f in (0, -1)]  # fmt: skip
            _worst(out, f"clip {name}", variant, "loop", float(np.linalg.norm(posed[1] - posed[0], axis=1).max()))


def _bands(out, m, named, setups, poses, clips, light, memo=None):
    """The bands per example, as holds.check_bands measures them (on the lighter model's surface, once)."""
    has_band = {s for s, props_ in setups.items() if any(p.kind == "band" for p in props_.values())}

    def judge(example, q, root, setup):
        if setup not in has_band:
            return
        for found in holds.once_against_bands(memo, m, light, q, root, setup, setups.get(setup, {}), named).values():
            for key in ("short", "over", "body", "props"):
                _worst(out, example, "full", f"band_{key}", found[key])

    for where, q, root, setup, _ in poses:
        judge(where, q, root, setup)
    for name, rotations, root, _, setup, _ in clips:
        for f in range(len(rotations)):
            judge(f"clip {name}", rotations[f], root[f], setup)


def _per_example(out, m, named, setups, poses, clips, shown, variant, memo=None):
    """Stance, grip and balance per example: each runs once over all examples (or reuses the checks' memo) instead of
    rebuilding Feet, Support and Mass per example."""
    ex_stance = memo.get(("stance", variant)) if memo is not None else None
    if ex_stance is None:
        ex_stance = {}
        stance_poses = [entry[:3] + entry[4:] for entry in poses]
        stance_clips = [entry[:4] for entry in clips]
        holds.stance(m, named, stance_poses, stance_clips, shown, per_example=ex_stance)
    for example, (worst, judged) in ex_stance.items():
        if judged:
            for measure, (value, _) in worst.items():
                _worst(out, example, variant, measure, value)

    ex_grip = memo.get(("grip", variant)) if memo is not None else None
    if ex_grip is None:
        ex_grip = {}
        holds.grip(m, named, setups, poses, clips, per_example=ex_grip)
    for example, (worst, judged) in ex_grip.items():
        if judged:
            _worst(out, example, variant, "grip", max(worst[k][0] for k in holds.GRIPS))
            _worst(out, example, variant, "grip_slide", worst["slide"][0])

    ex_balance = memo.get(("balance", variant)) if memo is not None else None
    if ex_balance is None:
        ex_balance = {}
        balance.judge(m, named, poses, clips, shown, setups=setups, per_example=ex_balance)
    for example, least in ex_balance.items():
        _balance(out, least, variant, example)


def _balance(out, least, variant, example):
    """The balance on surfaces alone and on a bar or ring (DESIGN §41), each the least over the example's frames."""
    for kind, measure in zip(balance.KINDS, ("balance", "balance_held")):
        _worst(out, example, variant, measure, least[kind][0])


def _stance(out, m, named, poses, clips, shown, variant, example):
    worst, judged = holds.stance(m, named, poses, clips, shown)
    if judged:
        for measure, (value, _) in worst.items():
            _worst(out, example, variant, measure, value)


def _grip(out, m, named, setups, poses, clips, variant, example):
    worst, judged = holds.grip(m, named, setups, poses, clips)
    if judged:
        _worst(out, example, variant, "grip", max(worst[k][0] for k in holds.GRIPS))
        _worst(out, example, variant, "grip_slide", worst["slide"][0])


def _frames(out, release, motion, counts, memo):
    """Deformation, contacts, follow, limbs and see-through per example, each as its check measures a frame: the
    frames in `memo` (body.once) are not measured again."""
    rigged, full, light, clips = release.rigged, release.full, release.lite, release.clips
    frames = _examples(motion, clips)
    sampled = [(e, w, q) for e, w, q in frames if e.startswith("pose ") or int(w.rsplit(" ", 1)[1]) % 6 == 0]
    # made when a frame is not in the memo
    contacts, limbs = cache(lambda: body.Contacts(rigged)), cache(lambda: body.Limbs(rigged))
    follows = cache(lambda: surface.follower(full, light))

    def crossing(q):
        return body.crossing_share(contacts(), q)

    def follow(q):
        return follows()(q)

    def reach(q):
        return body.deepest(limbs(), q)

    for example, _, q in sampled:  # as the deformation, contacts and follow checks sample clips
        for variant, m in (("full", rigged), ("lite", light)):
            distorted, flipped, volume = body.once(memo, "deformation", variant, q, partial(body.deformation, m, q))
            _worst(out, example, variant, "distorted", distorted)
            _worst(out, example, variant, "flipped", flipped)
            if variant == "full":
                _worst(out, example, variant, "volume_low", min(volume.values()))
                _worst(out, example, variant, "volume_high", max(volume.values()))
        _worst(out, example, "full", "crossing", body.once(memo, "crossing", "full", q, partial(crossing, q)))
        _worst(out, example, "lite", "follow", body.once(memo, "follow", "lite", q, partial(follow, q))[0])
    for example, where, q in frames:  # every frame, as the checks of limbs and see-through
        upper, lower = body.once(memo, "limbs", "full", q, partial(reach, q))
        _worst(out, example, "full", "limbs_upper", upper[2])
        _worst(out, example, "full", "limbs_lower", lower[2])
        for variant in ("full", "lite"):
            back, hit = counts[variant][where]
            _worst(out, example, variant, "see_through", back / max(hit, 1))


def measure(release, motion, counts, log=print, memo=None, written_by_variant=None, surfaces=None):
    """{example: {variant: {measure: value}}} of every example pose ("pose <name>") and clip ("clip <name>").

    release: build.Release; counts: {variant: {frame: (rays met from behind, rays)}} of the see-through check; memo:
    what the checks of this run measured on each frame (body.once), which is not measured again."""
    from . import rays

    rigged, full, light, clips = release.rigged, release.full, release.lite, release.clips
    out = {}
    _frames(out, release, motion, counts, memo)
    sk = rigged.skeleton
    # the stretch, read from the store the stretch check made
    paths = stretch.listed(sk, _metadata()["structures"])
    identity = np.tile(pose.IDENTITY, (len(sk.names), 1))
    steps = np.linspace(0.0, 1.0, lengths.SWEEP_STEPS + 1)[:, None, None]
    series = {f"pose {name}": motion.local(name)[0][None] for name in motion.poses}
    series |= {f"mirrored {name}": lengths.mirrored(sk, motion.local(name)[0])[None] for name in motion.poses}
    series |= {clip["name"]: clip["rotations"] for clip in clips}
    sweeps = {f"sweep {name}": pose.slerp(identity, q, steps) for name, q in rays.sweeps(motion).items()}
    R = lengths.stretch_ratios(sk, paths, series | sweeps, log)
    for name, ratios in R.items():
        if name.startswith(("mirrored ", "sweep ")):
            continue
        example = name if name.startswith("pose ") else f"clip {name}"
        _worst(out, example, "full", "stretch_low", float(ratios.min()))
        _worst(out, example, "full", "stretch_high", float(ratios.max()))
        if len(ratios) > 1:
            _worst(out, example, "full", "stretch_step", float(np.abs(np.diff(ratios, axis=0)).max()))
    # on the props and the floor, read from dist/ as the checks read it
    surfaces = surfaces or {}
    closed_surface = surfaces.get("lite") or holds.Surface(light)
    for variant, shown in (("full", full), ("lite", light)):
        named, setups, poses, written_clips = (
            written_by_variant[variant]
            if written_by_variant and variant in written_by_variant
            else holds.written(full, variant)
        )
        surface_of = surfaces.get(variant) or (closed_surface if shown is light else holds.Surface(shown))
        _holds(out, full, named, setups, poses, written_clips, shown, variant, light, memo, surface_of, closed_surface)
        _per_example(out, full, named, setups, poses, written_clips, shown, variant, memo)
        if variant == "full":
            _bands(out, full, named, setups, poses, written_clips, light, memo)
    return {e: {v: {k: round(x, DIGITS) for k, x in sorted(vals.items())} for v, vals in sorted(by.items())}
            for e, by in sorted(out.items())}  # fmt: skip


def write(values):
    VALUES.parent.mkdir(parents=True, exist_ok=True)
    VALUES.write_text(json.dumps({"examples": values}, indent=1, sort_keys=True) + "\n")


def worse(values, recorded, noise=NOISE):
    """What `values` has worse than `recorded` (both {example: {variant: {measure: value}}}) by more than the noise,
    and what is on one side only, as lines."""
    lines = []
    for example in sorted(set(values) | set(recorded)):
        if example not in values or example not in recorded:
            lines.append(f"{example}: {'not in this run' if example not in values else 'not recorded'}")
            continue
        for variant in sorted(set(values[example]) | set(recorded[example])):
            got, was = values[example].get(variant, {}), recorded[example].get(variant, {})
            for measure in sorted(set(got) | set(was)):
                if measure not in got or measure not in was:
                    side = "not measured in this run" if measure not in got else "not recorded"
                    lines.append(f"{example}, {variant}: {measure} {side}")
                    continue
                sign = -1 if measure in LOWER_WORSE else 1
                if (got[measure] - was[measure]) * sign > noise[measure]:
                    lines.append(f"{example}, {variant}: {measure} {got[measure]:.6g}, recorded {was[measure]:.6g}")
    return lines


def record():
    """`pipeline record`: the values of the last run become the record."""
    if not VALUES.exists():
        raise SystemExit(f"no {VALUES.relative_to(ROOT)}: run `uv run python -m pipeline all` first")
    values = json.loads(VALUES.read_text())["examples"]
    before = json.loads(RECORD.read_text())["examples"] if RECORD.exists() else {}
    changed = sum(
        values.get(e, {}).get(v, {}).get(k) != before.get(e, {}).get(v, {}).get(k)
        for side in (values, before) for e in side for v in side[e] for k in side[e][v]
    )  # fmt: skip
    RECORD.write_text(json.dumps({"examples": values}, indent=1, sort_keys=True) + "\n")
    print(f"{RECORD.relative_to(ROOT)}: {len(values)} examples recorded, {changed} values changed (both sides counted)")
