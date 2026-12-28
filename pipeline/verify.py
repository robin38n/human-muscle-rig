import functools
import json
import shutil
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

from . import check_run, kept, limits, metadata, trace
from .check_run import MODELS, RUNTIME, WRITTEN
from .checks.body import (  # noqa: F401
    CONTACT_LIMITS,
    CROSSING,
    JOINT_LIMITS,
    LIMB_LIMITS,
    LIMITS,
    Contacts,
    Limbs,
    check_contacts,
    check_deformation,
    check_flecks,
    check_limbs,
    check_limits,
    check_symmetry,
    outside_limits,
    posed_ends,
)
from .checks.colour import (  # noqa: F401
    ROLE_SHARE,
    check_clean,
    check_highlights,
    check_outlines,
    check_roles,
    clean_colourings,
    highlight_fraction,
    role_shares,
    role_view,
)
from .checks.edges import check_edges
from .checks.everywhere import check_everywhere
from .checks.files import (  # noqa: F401
    FILES,
    VALIDATOR,
    _metadata,
    check_beside,
    check_blender_import,
    check_budgets,
    check_external,
    check_glb_structure,
    check_gltf_validator,
    check_setup_files,
    check_smooth_head,
    check_usd_checker,
    check_usd_skinning,
    glb_clips,
    read_glb,
    setup_paths,
)
from .checks.holds import (  # noqa: F401
    HOLD_LIMITS,
    STANCE_LIMITS,
    against_props,
    check_anchors,
    check_grip,
    stance,
    stance_detail,
    written,
)
from .checks.lengths import (  # noqa: F401
    JUMP,
    STRETCH_BOUNDS,
    check_pulling,
    check_stretch,
    jumps,
)
from .checks.places import check_places
from .checks.raised import check_shoulders
from .checks.surface import (  # noqa: F401
    SEE_THROUGH,
    check_closed,
    check_see_through,
    check_seen,
    closed_manifold,
)
from .checks.tissue import check_shapes_in_step, check_tissue
from .fixtures import reference_path as _reference
from .paths import BUILD, DIST, NAME


def _nothing(source):
    return ()


class FileCheck(NamedTuple):
    name: str
    check: Callable
    given: Callable = _nothing
    reads: int = WRITTEN


class Files(check_run.Released):
    def __init__(self, release=None, log=print, blender=True, ran=False):
        from . import runtime

        super().__init__(release, log)
        self.blender, self.ran = blender, ran
        self.stale = functools.cache(runtime.stale)
        self.listed = trace.once(_listed)
        self.lattice = trace.once(_lattice)
        self.colourings = trace.once(self._colourings)
        self.setup_paths = trace.once(_setup_paths)
        self.ends = trace.once(self._ends)

    def _colourings(self):
        return clean_colourings(self.release(), self.motion, self.log)

    def _ends(self):
        together = limits.Together(self.motion.skeleton)
        return together, posed_ends(self.motion, together)

    def lacking(self, names):
        return [name for name in self.stale() if name in names]


def _listed():
    return _metadata().get("patches", ())


def _lattice():
    from . import patches

    return patches.Lattice.load()


def _setup_paths(kind):
    with trace.aside():
        if not _meta().exists():
            return ()
        return tuple(sorted(setup_paths(kind).values()))


def _meta():
    return DIST / f"{NAME}.json"


def _glb():
    return DIST / FILES["full"]["glb"]


def _usdz():
    return DIST / FILES["full"]["usdz"]


def _beside(*kinds):
    return [DIST / files(NAME)[kind] for files in (metadata.face_files, metadata.complete_files) for kind in kinds]


def _files(check, *of):

    def judged(source, values):
        return check(*of)

    return judged


def setup_files(source, values):
    return check_setup_files()


def beside(source, values):
    return check_beside()


def smooth_head(source, values):
    return check_smooth_head()


def blender_import(source, values):
    if not source.blender:
        return None, "skipped: Blender checks run with --blender"
    return check_blender_import()


def covered(source, values):
    return check_flecks(source.rigged, source.clips, source.motion)


def shoulders(source, values):
    return check_shoulders(source.rigged)


def edges(source, values):
    return check_edges(source.rigged)


def places(source, values):
    return check_places(source.rigged)


def everywhere(source, values):
    return check_everywhere(source.rigged)


def pulling(source, values):
    return check_pulling(source.rigged, source.clips, source.motion)


def limits_hold(source, values):
    together, ends = source.ends()
    return check_limits(
        source.rigged,
        source.motion,
        limbs=check_run.limbs_of(source),
        faces=check_run.faces_of(source.rigged),
        together=together,
        placed=source.held()[2],
        clips=source.clips,
        ends=ends,
    )


def shapes_in_step(source, values):
    return check_shapes_in_step()


def tissue(source, values):
    return check_tissue(source.rigged)


def symmetry(source, values, variant="full"):
    return check_symmetry(source.model(variant), source.listed())


def closed(source, values):
    return check_closed(source.lite)


def seen(source, values):
    return check_seen(source.release(), source.motion, source.lattice(), source.rays()[2]["full"])


def clean(source, values):
    from .checks.regions import Regions

    regions = Regions(source.full, "full", source.lattice())
    return check_clean(regions, source.colourings(), source.rays()[3]["full"])


def outlines(source, values):
    return check_outlines(source.full, source.lattice())


def highlights(source, values):
    return check_highlights()


def roles(source, values):
    return check_roles(source.release(), source.motion, source.listed())


def three_js(source, values, report):
    def deviation(d):
        if "shift" not in d:
            return f"max deviation {d['maxDeviation'] * 1000:.4f} mm"
        line = (
            f"shift {d['shift'] * 1000:.4f} mm (limit {d['shiftLimit'] * 1000:g}), "
            f"left {d['left'] * 1000:.4f} mm (limit {d['tolerance'] * 1000:g})"
        )
        return f"{line}: {d['note']}" if d.get("note") else line

    return check_external(BUILD / "verify" / report, deviation)


def realitykit(source, values):
    def passed(d):
        return f"{sum(c['ok'] for c in d['checks'])}/{len(d['checks'])} checks passed"

    return check_external(BUILD / "verify" / "realitykit" / "rkcheck.json", passed)


def _outside(name, check, *reads):

    def judged(source, values):
        if lacking := source.lacking(reads):
            return False if source.ran else None, f"not passed on these files: {', '.join(lacking)}"
        return check(source, values)

    return FileCheck(name, judged, lambda source: (source.lacking(reads),), RUNTIME)


RENDERERS = ("web-shots", "realitykit")


def _table():
    return (
        FileCheck(
            "glTF validator",
            _files(check_gltf_validator),
            lambda s: (_glb(), _meta(), VALIDATOR, *_beside("glb"), *s.setup_paths("glb")),
        ),
        FileCheck("GLB structure", _files(check_glb_structure)),
        FileCheck("budgets", _files(check_budgets)),
        FileCheck("budgets, lite", _files(check_budgets, "lite")),
        FileCheck(
            "usdchecker --arkit",
            _files(check_usd_checker),
            lambda s: (_meta(), _usdz(), *_beside("usdz"), *s.setup_paths("usdz"), shutil.which("usdchecker")),
        ),
        FileCheck(
            "OpenUSD skinning", _files(check_usd_skinning), lambda s: (_usdz("full"), _meta(), _reference("full"))
        ),
        FileCheck("shapes in step", shapes_in_step, lambda s: (_meta(), _glb("full"))),
        FileCheck("files beside the figure", beside, lambda s: (_meta(), _glb("full"), *_beside("glb", "usdz"))),
        FileCheck("smooth head", smooth_head, lambda s: (_meta(), _glb("full"))),
        FileCheck("setup files", setup_files, lambda s: (_meta(), *s.setup_paths("glb"), *s.setup_paths("usdz"))),
        FileCheck("Blender import skinning", blender_import, lambda s: (_glb(), _reference("full"), s.blender)),
        "deformation",
        "structures stay apart",
        "broad muscles lie close",
        "limbs out of the trunk",
        FileCheck("covered muscle parts stay covered", covered, reads=MODELS),
        FileCheck("muscles of raised arms", shoulders, reads=MODELS),
        FileCheck("edges of the back muscles", edges, reads=MODELS),
        FileCheck("muscles smooth place by place", places, reads=MODELS),
        FileCheck("muscles smooth everywhere", everywhere, reads=MODELS),
        FileCheck("limits hold", limits_hold),
        FileCheck("muscles as the tissue rests", tissue),
        "anchors and props",
        "grip on a bar",
        "bands",
        "stance",
        "balance",
        FileCheck("left/right symmetry", symmetry),
        FileCheck("closed 2-manifold, lite", closed, reads=MODELS),
        "see-through",
        FileCheck("cells and patches seen", seen),
        FileCheck("colours read clean", clean),
        FileCheck("outlines smooth", outlines, reads=MODELS),
        "stretch",
        FileCheck("muscles pull their way", pulling),
        _outside("highlights visible", highlights, *RENDERERS),
        _outside("roles visible", roles, *RENDERERS),
        _outside("three.js skinning", partial(three_js, report="web-skin-check.json"), "web-skin"),
        _outside(
            "three.js skinning, meshopt", partial(three_js, report="web-skin-check-meshopt.json"), "web-skin-meshopt"
        ),
        _outside(
            "three.js skinning, face meshopt",
            partial(three_js, report="web-skin-check-face-meshopt.json"),
            "web-skin-face",
        ),
        _outside(
            "three.js skinning, complete", partial(three_js, report="web-skin-check-complete.json"), "web-skin-complete"
        ),
        _outside(
            "three.js skinning, complete meshopt",
            partial(three_js, report="web-skin-check-complete-meshopt.json"),
            "web-skin-complete-meshopt",
        ),
        _outside("RealityKit", realitykit, "realitykit"),
    )


RUN = _table()
RUNTIME_CHECKS = tuple(c.name for c in RUN if isinstance(c, FileCheck) and c.reads == RUNTIME)


def _bound(source):
    return [
        c if isinstance(c, str) else (c.name, partial(c.check, source), partial(c.given, source), c.reads) for c in RUN
    ]


def _again(blender, ran):
    source = Files(blender=blender, ran=ran)
    return source, _bound(source)


def _filter_terms(only):
    if not only:
        return []
    return [t.strip().lower() for t in only.split(",") if t.strip()]


def _filter_checks(checks, only):
    terms = _filter_terms(only)
    if not terms:
        return checks
    selected = [c for c in checks if any(term in c[0].lower() for term in terms)]
    if not selected:
        names = ", ".join(c[0] for c in checks)
        raise SystemExit(f"no verification checks match {only!r}; available: {names}")
    return selected


def needs_runtime(only=None, include_runtime=True):
    if not include_runtime:
        return False
    terms = _filter_terms(only)
    return not terms or any(any(term in name.lower() for term in terms) for name in RUNTIME_CHECKS)


def run(
    release=None,
    log=print,
    blender=True,
    exported=None,
    rendered=None,
    only=None,
    list_checks=False,
    measure_record=True,
    include_runtime=True,
):
    from . import stages

    source = Files(release, log, blender, ran=rendered is not None)
    checks = sorted(check_run.listed(source, _bound(source)), key=lambda check: check.reads)
    active = checks if include_runtime else [c for c in checks if c.reads != RUNTIME]
    selected = _filter_checks(active, only)
    if list_checks:
        built = release is not None or stages.models_stand()
        summary = []
        for name, _, given, _ in selected:
            try:
                hit = built and kept.stands(check_run.kept_as(name), *given())
            except Exception:
                hit = False
            status = "cached" if hit else "stale"
            log(f"{status:6s}  {name}")
            summary.append({"name": name, "status": status})
        return summary

    again = None
    if release is None:
        if not stages.models_stand():
            stages.models(log)
        again = partial(_again, blender, source.ran)
    waits = {what: wait for what, wait in ((WRITTEN, exported), (RUNTIME, rendered)) if wait}
    results, measured = check_run.run(source, selected, log, waits, again)
    if not only:
        if include_runtime:
            (BUILD / "verify").mkdir(parents=True, exist_ok=True)
            with open(BUILD / "verify" / "report.json", "w", encoding="utf-8", newline="\n") as f:
                json.dump(results, f, indent=1)
        if measure_record:
            from . import record

            examples = record.write(measured)
            log(f"values of {len(examples)} examples in {record.VALUES.relative_to(BUILD.parent)}")
    if failed := sum(r["ok"] is False for r in results):
        raise SystemExit(f"{failed} check(s) failed")
    return results
