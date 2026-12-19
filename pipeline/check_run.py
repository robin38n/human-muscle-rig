"""The check run (GLOSSARY.md): chosen checks over one source, the release files (`Released`, which `pipeline all`
checks) or the placed motion (`Placed`, which `pipeline motion` and carry check). Each check gives (ok, detail) and
the worst value per example of each of its measures (checks.keep_worst), which the record collects (ADR 36).

The checks that both sources have are one table (`CHECKS`), each a function of the source and the values it fills. A
source (`Source`) gives them the models, the sampled clips, the motion, its poses and clips as held (`held`), its rays
from outside and its stretch. Where the sources differ, they differ on purpose:
- the release files are read from dist/: the metadata's poses and the clips each model's file has, every pose they
  list judged alone. Their rays are kept per posture and take the range sweeps as well (rays.measured); the stretch
  takes the metadata's paths and judges the sweeps and the neutral poses, which judge the model. Each check is kept
  (kept.result), and `verify.run` adds the checks that only the files have.
- placed motion is never written: both models take the same clips and holds, and a pose that keys clips and has no
  hold of its own is judged in their frames, where their holds place it, not alone (balance.judge). Its rays and then
  its stretch run in worker processes beside the checks before them.
"""

import re
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple, Protocol

from . import balance, kept, limits, pose, rays, stretch, timing, trace
from .checks import body, holds, keep_worst, lengths, surface
from .model import Model


class Source(Protocol):
    """What the checks of a run take from its source (`Released`, `Placed`)."""

    keeps: bool  # whether each check is kept (kept.result) by what it reads and runs and by `given`
    given: tuple  # the values from outside that a kept check is kept by beside those
    keys: Collection[str]  # poses judged in the frames of the clips they key, not alone (balance.keyed)
    rigged: Model  # as model.build makes it
    full: Model  # the same with its patches cut in
    lite: Model  # the lighter model
    clips: list  # the clips sampled (build.sample_clips)
    motion: pose.Motion  # the poses and clips checked

    def model(self, variant: str) -> Model: ...

    def held(self, variant: str) -> tuple:
        """(anchors, setups, poses, clips) as the checks of the figure on its equipment take them (`held`)."""

    def surface(self, variant: str) -> holds.Surface: ...

    def limbs(self) -> body.Limbs: ...

    def start(self, names: list[str]) -> None:
        """Begin what the checks `names` take and that runs beside them."""

    def see_through(self, variant: str, values: dict) -> tuple[bool, str]: ...

    def stretch(self, values: dict) -> tuple[bool, str]: ...


def check_range(motion):
    """Every angle the poses give, and the poses the clips' keys name, lies within the range of motion."""
    outside = body.outside_limits(motion, limits.load(motion.skeleton))
    more = f"; and {len(outside) - 5} more" if len(outside) > 5 else ""
    return not outside, "; ".join(outside[:5]) + more if outside else f"{len(motion.poses)} poses within their limits"


def deformation(source, values, variant="full"):
    if variant == "full":  # on the rigged model: the patches change cells, not the surface
        return body.check_deformation(source.rigged, source.clips, source.motion, values=values)
    return body.check_deformation(source.lite, source.clips, source.motion, body.LITE_LIMITS, "lite", values)


def contacts(source, values):
    return body.check_contacts(source.rigged, source.clips, source.motion, values)


def limbs(source, values):
    return body.check_limbs(source.rigged, source.clips, source.motion, source.limbs(), values)


def anchors_and_props(source, values, variant="full"):
    return holds.check_anchors(
        source.full,
        *source.held(variant),
        None if variant == "full" else source.lite,
        closed=source.lite,
        body=source.surface(variant),
        enclosing=source.surface("lite"),
        values=values,
        variant=variant,
    )


def grip(source, values, variant="full"):
    return holds.check_grip(source.full, *source.held(variant), values=values, variant=variant)


def bands(source, values):
    return holds.check_bands(source.full, *source.held("full"), source.lite, values)


def stance(source, values, variant="full"):
    shown = None if variant == "full" else source.lite
    return holds.check_stance(source.full, *source.held(variant), shown, values=values, variant=variant)


def balanced(source, values):
    """The least of each kind per example as the check judges it, on the lighter model's surface."""
    each = {}
    found = balance.check(source.full, *source.held("full"), source.lite, source.keys, per_example=each)
    for example, least in each.items():
        for kind, measure in zip(balance.KINDS, ("balance", "balance_held")):
            keep_worst(values, example, "full", measure, least[kind][0])
    return found


def follows(source, values):
    return surface.check_follows(source.full, source.lite, source.clips, source.motion, values)


def range_of_motion(source, values):
    return check_range(source.motion)


def see_through(source, values, variant="full"):
    return source.see_through(variant, values)


def stretched(source, values):
    return source.stretch(values)


CHECKS = {  # name: check(source, values), by the names the reports give
    "range of motion": range_of_motion,
    "deformation": deformation,
    "deformation, lite": partial(deformation, variant="lite"),
    "structures stay apart": contacts,
    "limbs out of the trunk": limbs,
    "anchors and props": anchors_and_props,
    "anchors and props, lite": partial(anchors_and_props, variant="lite"),
    "grip on a bar": grip,
    "grip on a bar, lite": partial(grip, variant="lite"),
    "bands": bands,
    "stance": stance,
    "stance, lite": partial(stance, variant="lite"),
    "balance": balanced,
    "see-through": see_through,
    "see-through, lite": partial(see_through, variant="lite"),
    "lite follows the full": follows,
    "stretch": stretched,
}


def held(motion, poses, clips):
    """(poses, clips) as the checks of the figure on its equipment take them, of these poses ({name: (rotations, root
    translation)}, placed by themselves) and sampled clips (build.sample_clips) of `motion`."""
    from . import anchors

    return (
        [(f"pose {name}", q, root, *anchors.pose_hold(motion, name)) for name, (q, root) in poses.items()],
        [(c["name"], c["rotations"], c["root_translation"], c["holds"], c["setup"], c["loop"]) for c in clips],
    )


def rays_from_outside(models, frames):
    """{variant: {frame: (rays met from behind, rays)}}: rays.measured, without its store in build/kept/ and the
    faces seen."""
    sk = next(iter(models.values())).skeleton
    arrays = {f"{v}_{k}": a for v, m in models.items() for k, a in zip("VJWF", rays.joined(m))}
    items = [(v, pose.skin_matrices(sk, pose.world_matrices(sk, q))) for v in models for q in frames.values()]
    counts, found = {v: {} for v in models}, rays.measure_postings(arrays, items, fronts=False)
    for (variant, _), name, (back, hit, _) in zip(items, [*frames] * len(models), found):
        counts[variant][name] = (back, hit)
    return counts


class Placed:
    """Placed motion as the checks take it: these poses ({name: (rotations, root translation)}, each placed by itself)
    and sampled clips (build.sample_clips) of `motion` (pose.Motion), on the rigged model and the lighter one. A pose
    that keys clips of `motion` and has no hold of its own is judged in their frames, not alone."""

    keeps = False
    given = ()

    def __init__(self, rigged, light, motion, placed, clips):
        self.rigged = self.full = rigged  # the patches change cells, not the surface
        self.lite, self.placed, self.clips = light, placed, clips
        self.motion = motion.only(placed, [c["name"] for c in clips])
        self.keys = balance.keyed(motion, motion.clips)
        self._held = (motion.anchors, motion.setups, *held(motion, placed, clips))
        self._surfaces, self._later = {}, {}

    def model(self, variant):
        return {"full": self.rigged, "lite": self.lite}[variant]

    def held(self, variant):
        return self._held  # both models take the same clips

    def surface(self, variant):
        if variant not in self._surfaces:
            self._surfaces[variant] = holds.Surface(self.model(variant))
        return self._surfaces[variant]

    def limbs(self):
        return body.Limbs(self.rigged)

    def frames(self):
        """{kind: {name: local rotations}}: every pose and, where there are clips, every clip frame."""
        out = {"pose": {f"pose {name}": self.motion.local(name)[0] for name in self.motion.poses}}
        if self.clips:
            out["clip frame"] = {f"{c['name']} frame {f}": q for c in self.clips for f, q in enumerate(c["rotations"])}
        return out

    def start(self, names):
        """The rays, where `names` asks for the see-through, and then the stretch, where it asks for that, in a thread
        beside the checks before them: both run in worker processes."""
        asked = {"see-through", "see-through, lite", "stretch"} & set(names)
        if not asked:
            return
        background = ThreadPoolExecutor(1)
        if asked - {"stretch"}:
            self._frames = {name: q for group in self.frames().values() for name, q in group.items()}
            models = {"full": self.rigged, "lite": self.lite}
            self._later["rays"] = background.submit(rays_from_outside, models, self._frames)
        if "stretch" in asked:
            self._later["stretch"] = background.submit(self._stretch)
        background.shutdown(wait=False)

    def _stretch(self):
        found = {}
        paths = stretch.model_paths(self.rigged)
        return (*lengths.check_stretch(self.rigged, self.clips, self.motion, paths=paths, poses=self.placed,
                                       values=found), found)  # fmt: skip

    def _taken(self, what):
        if what not in self._later:
            self.start(["stretch" if what == "stretch" else "see-through"])
        return self._later[what].result()

    def see_through(self, variant, values):
        counts, shown = self._taken("rays"), self.model(variant)
        kinds = {kind: list(group) for kind, group in self.frames().items()}
        place = lambda name: surface.see_through_place(shown, self._frames[name])  # noqa: E731
        return surface.check_see_through(counts[variant], kinds, variant, place, values)

    def stretch(self, values):
        ok, detail, found = self._taken("stretch")
        for example, variants in found.items():
            for variant, measures in variants.items():
                for measure, value in measures.items():
                    keep_worst(values, example, variant, measure, value)
        return ok, detail


def _release(given):
    """`given`, else the release of the build as it last ran, else models built here."""
    from . import build, stages

    if given is not None:
        return given
    if stages.release_stands():
        return timing.timed("models", stages.release)
    return timing.timed("models", build.models, _quiet)


def _quiet(*_):
    pass


class Released:
    """The release files as the checks take them: those of `release` (build.Release) and dist/, else of the build as
    it last ran, else of models built here. Each check is kept by what it reads and runs."""

    keeps = True
    keys = frozenset()  # every pose the files list is shown, and judged, alone

    def __init__(self, release=None, log=print):
        self.given = () if release is None else (kept.key(release),)  # a release in memory: no record sees it
        self.log = log
        self.release = trace.once(lambda: _release(release))
        self._motion = trace.once(lambda: pose.Motion.of(self.release().rigged))
        self.limbs = trace.once(lambda: body.Limbs(self.release().rigged))
        self.surface = trace.once(lambda variant: holds.Surface(self.release().model(variant)))
        self.held = trace.once(lambda variant: holds.written(self.release().full, variant))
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

    def model(self, variant):
        return self.release().model(variant)

    def start(self, names):
        pass  # the rays are measured when a check first takes them, the stretch in its turn

    def _rays(self):
        """(counts, kinds, seen, fronts, frames) of rays.measured over the authored poses, every clip frame and the
        range sweeps (surface.see_through_frames)."""
        kinds = surface.see_through_frames(self.release(), self.motion)
        frames = {name: q for group in kinds.values() for name, q in group.items()}
        counts, seen, fronts = rays.measured({"full": self.full, "lite": self.lite}, frames, self.log)
        return counts, {kind: list(group) for kind, group in kinds.items()}, seen, fronts, frames

    def see_through(self, variant, values):
        counts, kinds, _, _, frames = self.rays()
        shown = self.model(variant)
        place = lambda name: surface.see_through_place(shown, frames[name])  # noqa: E731
        return surface.check_see_through(counts[variant], kinds, variant, place, values)

    def stretch(self, values):
        return lengths.check_stretch(self.rigged, self.clips, self.motion, self.log, values=values)


def kept_as(name):
    """The name a check is kept by (kept.result)."""
    return "checks/" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


class Check(NamedTuple):
    """A check of a run: its name, check(values) giving (ok, detail), given() and whether it reads the runtime's
    renders and reports."""

    name: str
    check: Callable
    given: Callable
    runtime: bool


def listed(source: Source, checks):
    """[Check]: `checks`, each a Check, a name of CHECKS or one of the source's own as (name, check(values), given,
    runtime). `given`: the files that a command or a library outside Python reads for it and the values from outside it
    (a function of them, where the build runs first), by which, with the source's and what it reads and runs, a check
    of a source that keeps them is kept."""
    out = []
    for check in checks:
        if not isinstance(check, Check):
            name, judge, given, runtime = (
                (check, partial(CHECKS[check], source), (), False) if isinstance(check, str) else check
            )
            check = Check(name, judge, partial(_given, given, source.given), runtime)
        out.append(check)
    return out


def _given(given, more):
    return (*(given() if callable(given) else given), *more)


def run(source: Source, checks, log=print, rendered=None):
    """The check run: `checks` (names of CHECKS, or a source's own as `listed` takes them) over `source`, one
    after the other in their order, each logged as it ends. Returns ([{"name", "ok", "detail"}], [each check's values
    per example]); ok is None for a check skipped. `rendered`, when given, runs before the first check that reads the
    runtime's renders and reports."""
    checks = listed(source, checks)
    source.start([name for name, *_ in checks])
    results, measured, waited, reused = [], [], False, 0
    for name, check, given, runtime in checks:
        if runtime and rendered and not waited:
            rendered()
            waited = True

        def judged(check=check):
            values = {}
            return (*check(values), values)

        if source.keeps:
            passed = lambda found: found[0] is True  # noqa: E731
            found = timing.timed(f"check: {name}", kept.result, kept_as(name), judged, *given(), keep=passed)
            cached = not kept.ran(kept_as(name))
        else:
            found, cached = timing.timed(f"check: {name}", judged), False
        ok, detail, values = found
        measured.append(values)
        reused += cached
        log(f"{'PASS' if ok else 'SKIP' if ok is None else 'FAIL'}  {name:31s} {detail}{' [cached]' if cached else ''}")
        results.append({"name": name, "ok": ok, "detail": detail})
    if reused:
        log(f"per-check cache: {reused}/{len(checks)} checks reused")
    return results, measured
