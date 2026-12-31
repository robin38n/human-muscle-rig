import copy
import re
import threading
from collections.abc import Callable, Collection
from functools import cached_property, partial
from typing import NamedTuple, Protocol

from . import balance, judged, kept, limits, parallel, pose, rays, stretch, timing, trace
from .checks import body, holds, keep_worst, lengths, surface
from .model import Model


class Source(Protocol):
    keeps: bool
    given: tuple
    keys: Collection[str]
    rigged: Model
    full: Model
    lite: Model
    clips: list
    motion: pose.Motion
    known: dict | None

    def held(self) -> tuple: ...

    def see_through(self, values: dict) -> tuple[bool, str]: ...

    def stretch(self, values: dict) -> tuple[bool, str]: ...


def _once(make):
    made = trace.once(lambda own: make(own.it))
    return lambda m: made(pose.Own(m))


surface_of = _once(pose.Surface)
figure_of = _once(lambda m: judged.Figure(surface_of(m)))
faces_of = _once(lambda m: body.Faces(m, surface_of(m), figure_of(m)))
contacts_of = _once(lambda m: body.Contacts(m, surface_of(m), figure_of(m)))
lying_of = _once(lambda m: body.Lying(m, surface_of(m), figure_of(m)))
support_of = _once(lambda m: balance.Support(m, figure_of(m)))
paths_of = _once(stretch.model_paths)
_limbs = trace.once(lambda full, lite: body.Limbs(full.it, lite.it, surface_of(full.it), figure_of(full.it)))

_against = trace.once(lambda full, lite: holds.Against(full.it, figure_of(full.it), figure_of(lite.it)))


def limbs_of(source):
    return _limbs(pose.Own(source.rigged), pose.Own(source.lite))


def against_of(source):
    return _against(pose.Own(source.full), pose.Own(source.lite))


def range_of_motion(source, values):
    motion = source.motion
    outside = body.outside_limits(motion, limits.Together(motion.skeleton), source.held()[2], source.clips)
    if outside:
        return False, "; ".join(outside[:5]) + (f"; and {len(outside) - 5} more" if len(outside) > 5 else "")
    frames = sum(len(clip["rotations"]) for clip in source.clips)
    return True, f"{len(motion.poses)} poses and {frames} frames within their limits"


def _moving(source):
    return source.rigged, source.clips, source.motion


def deformation(source, values):
    return body.check_deformation(*_moving(source), values, faces_of(source.rigged), source.known)


def contacts(source, values):
    return body.check_contacts(*_moving(source), values, contacts_of(source.rigged), source.known)


def lying(source, values):
    return body.check_lying(*_moving(source), values, lying_of(source.rigged), source.known)


def limbs(source, values):
    return body.check_limbs(*_moving(source), limbs_of(source), values, source.known)


def anchors_and_props(source, values):
    return holds.check_anchors(source.full, *source.held(), against=against_of(source), values=values)


def lite_anchors(source, values):
    lite = pose.Own(source.lite)
    return holds.check_anchors(
        source.full, *source.held(), against=_against(lite, lite), shown=source.lite, values=values
    )


def lite_stance(source, values):
    lite = pose.Own(source.lite)
    return holds.check_stance(source.lite, *source.held(), values=values, regions=_against(lite, lite))


def grip(source, values):
    return holds.check_grip(source.full, *source.held(), values=values)


def bands(source, values):
    return holds.check_bands(source.full, *source.held(), figure_of(source.lite), values)


def stance(source, values):
    return holds.check_stance(source.full, *source.held(), values=values, regions=against_of(source))


def balanced(source, values):
    each, support = {}, support_of(source.lite)
    found = balance.check(source.full, *source.held(), source.lite, source.keys, support=support, per_example=each)
    for example, least in each.items():
        for kind, measure in zip(balance.KINDS, ("balance", "balance_held")):
            keep_worst(values, example, measure, least[kind][0])
    return found


def see_through(source, values):
    return source.see_through(values)


def stretched(source, values):
    return source.stretch(values)


CHECKS = {
    "range of motion": range_of_motion,
    "deformation": deformation,
    "structures stay apart": contacts,
    "broad muscles lie close": lying,
    "limbs out of the trunk": limbs,
    "anchors and props": anchors_and_props,
    "anchors and props, lite": lite_anchors,
    "grip on a bar": grip,
    "bands": bands,
    "stance": stance,
    "stance, lite": lite_stance,
    "balance": balanced,
    "see-through": see_through,
    "stretch": stretched,
}


def held(motion, poses, clips):
    from . import anchors

    return (
        [(f"pose {name}", q, root, *anchors.pose_hold(motion, name)) for name, (q, root) in poses.items()],
        [(c["name"], c["rotations"], c["root_translation"], c["holds"], c["setup"], c["loop"]) for c in clips],
    )


def rays_from_outside(m, frames, known=None):
    found = body.each_frame(m.skeleton, list(frames.values()), figure_of(m).seen_through, known)
    return dict(zip(frames, map(tuple, found)))


LIMITS = {
    "see-through": {"see_through": surface.SEE_THROUGH},
    "limbs out of the trunk": {f"limbs_{part}": limit for part, limit in body.LIMB_LIMITS.items()},
    "broad muscles lie close": {
        "standing_off": body.LYING_LIMIT,
        "come_through": body.THROUGH_LIMIT,
        "hole": body.HOLE_LIMIT,
    },
    "structures stay apart": {"crossing": body.CONTACT_LIMITS["clip"]},
}


class Placed:
    keeps = False
    given = ()

    def __init__(self, rigged, light, motion, placed, clips, alike=None, close=1.0):
        self.alike, self.close, self.known = dict(alike or {}), close, None
        if unknown := self.alike.keys() - LIMITS.keys():
            raise ValueError(f"no frame stands for others in {sorted(unknown)}; it may in {', '.join(LIMITS)}")
        self.rigged = self.full = rigged
        self.lite, self.placed, self.clips = light, placed, clips
        self.motion = motion.only(placed, [c["name"] for c in clips])
        self.keys = balance.keyed(motion, motion.clips)
        self._held = (motion.anchors, motion.setups, *held(motion, placed, clips))

    def held(self):
        return self._held

    def apart(self, clips, known):
        out = copy.copy(self)
        out.clips, out.known = clips, known
        for measured in ("frames", "rays"):
            vars(out).pop(measured, None)
        return out

    def thinned(self, degrees):
        poses = [self.motion.local(name)[0] for name in self.motion.poses]
        return [clip | {"rotations": judged.alike(poses, clip["rotations"], degrees)} for clip in self.clips]

    @cached_property
    def frames(self):
        out = {"pose": {f"pose {name}": self.motion.local(name)[0] for name in self.motion.poses}}
        if self.clips:
            out["clip frame"] = {f"{c['name']} frame {f}": q for c in self.clips for f, q in enumerate(c["rotations"])}
        return out

    @cached_property
    def rays(self):
        frames = {name: q for group in self.frames.values() for name, q in group.items()}
        return rays_from_outside(self.rigged, frames, self.known)

    def see_through(self, values):
        kinds = {kind: list(group) for kind, group in self.frames.items()}

        def place(name):
            return surface.see_through_place(self.rigged, next(g[name] for g in self.frames.values() if name in g))

        return surface.check_see_through(self.rays, kinds, place, values)

    def stretch(self, values):
        m, paths = self.rigged, paths_of(self.rigged)
        return lengths.check_stretch(m, self.clips, self.motion, paths=paths, poses=self.placed, values=values)


def _release(given):
    from . import stages

    return timing.timed("models", stages.release) if given is None else given


def _quiet(*_):
    pass


class Released:
    keeps = True
    keys = frozenset()
    alike, known = {}, None

    def __init__(self, release=None, log=print):
        self.given = () if release is None else (kept.key(release),)
        self.log = log
        self.release = trace.once(partial(_release, release))
        self._motion = trace.once(self._loaded)
        self.held = trace.once(self._held)
        self.rays = trace.once(self._rays)

    @property
    def rigged(self):
        return self.release().rigged

    @property
    def full(self):
        return self.release().full

    @property
    def lite(self):
        return self.release().lite

    @property
    def clips(self):
        return self.release().clips

    @property
    def motion(self):
        return self._motion()

    def _loaded(self):
        return pose.Motion.of(self.release().rigged)

    def _held(self):
        return holds.written(self.release().full)

    def _rays(self):
        kinds = surface.see_through_frames(self.release(), self.motion)
        frames = {name: q for group in kinds.values() for name, q in group.items()}
        counts, seen, fronts = rays.measured({"full": self.full}, frames, self.log)
        return counts, {kind: list(group) for kind, group in kinds.items()}, seen, fronts, frames

    def see_through(self, values):
        counts, kinds, _, _, frames = self.rays()
        place = lambda name: surface.see_through_place(self.full, frames[name])  # noqa: E731
        return surface.check_see_through(counts["full"], kinds, place, values)

    def stretch(self, values):
        return lengths.check_stretch(self.rigged, self.clips, self.motion, self.log, values=values)


MODELS, WRITTEN, RUNTIME = range(3)
OF_THE_MODELS = {
    "deformation",
    "structures stay apart",
    "broad muscles lie close",
    "limbs out of the trunk",
    "see-through",
}
OF_THE_SAME_RAYS = {"see-through", "cells and patches seen", "colours read clean", "stretch"}
WORTH_PROCESSES = 200


def kept_as(name):
    return "checks/" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


class Check(NamedTuple):
    name: str
    check: Callable
    given: Callable
    reads: int


def listed(source: Source, checks):
    out = []
    for check in checks:
        if not isinstance(check, Check):
            if isinstance(check, str):
                check = check, partial(_first_alike, check, source), (), MODELS if check in OF_THE_MODELS else WRITTEN
            name, judge, given, reads = check
            check = Check(name, judge, partial(_given, given, source.given), reads)
        out.append(check)
    return out


def _first_alike(name, source, values):
    if name not in source.alike:
        return CHECKS[name](source, values)
    known, found = {}, {}
    said = CHECKS[name](source.apart(source.thinned(source.alike[name]), known), found)
    limits = LIMITS[name]
    if any(value > source.close * limits[measure] for own in found.values() for measure, value in own.items()):
        found.clear()
        said = CHECKS[name](source.apart(source.clips, known), found)
    values.update(found)
    return said


def _given(given, more):
    return (*(given() if callable(given) else given), *more)


def _judged(check):
    values = {}
    ok, detail = check(values)
    return ok if ok is None else bool(ok), detail, values


def _found(source, check):
    judge, name = partial(_judged, check.check), kept_as(check.name)
    with timing.step(f"check: {check.name}"):
        if not source.keeps:
            return judge(), False
        found = kept.result(name, judge, *check.given(), keep=lambda found: found[0] is True)
        return found, not kept.ran(name)


_apart = {}


def _begin(again):
    source, checks = again()
    _apart.update({check.name: partial(_found, source, check) for check in listed(source, checks)})


def _found_apart(name):
    return _apart[name](), timing.taken()


def _all_found(source, checks, waits, again):
    asking = threading.Lock()

    def here(check):
        waits.get(check.reads, _quiet)()
        return _found(source, check)

    def apart(check):
        waits.get(check.reads, _quiet)()
        with asking:
            if source.keeps and kept.stands(kept_as(check.name), *check.given()):
                return _found(source, check)
        found, rows = pool.call(_found_apart, check.name)
        timing.add(rows)
        return found

    spread = {check.name for check in checks if again} - OF_THE_SAME_RAYS
    with (
        parallel.Pool(_begin, (again,)) as pool,
        parallel.beside(1) as one,
        parallel.beside(len(spread) or 1) as many,
    ):
        yield from [many.submit(apart, c) if c.name in spread else one.submit(here, c) for c in checks]


def run(source: Source, checks, log=print, waits=None, again=None):
    checks = listed(source, checks)
    results, measured, reused = [], [], 0
    if len(checks) < 2 or parallel.jobs() == 1:
        again = None
    for (name, *_), found in zip(checks, _all_found(source, checks, waits or {}, again)):
        (ok, detail, values), cached = found.result()
        measured.append(values)
        reused += cached
        log(f"{'PASS' if ok else 'SKIP' if ok is None else 'FAIL'}  {name:31s} {detail}{' [cached]' if cached else ''}")
        results.append({"name": name, "ok": ok, "detail": detail})
    if reused:
        log(f"per-check cache: {reused}/{len(checks)} checks reused")
    return results, measured
