"""Checks on the built files in dist/: the check run over the release files (check_run.py) with the checks only they
have. RUN is the run in its order: the checks both sources have by name (check_run.CHECKS), and those only the files
have (FileCheck) beside them, each a function of the source (Files) like those. Each check returns (ok, detail); `run`
prints a table and fails loudly.

The skinning checks hold independent implementations (OpenUSD's UsdSkel, Blender's glTF importer,
three.js, RealityKit) to the reference positions in build/verify/reference.json. Most checks run on both
models, the full one and the lighter one (`variant` "full" or "lite", ADR 13.7).

The checks live in checks/, a module per area. The names other code reads as verify.X (tests, bake, space, an
outside build) stay importable from here, hence the noqa.
"""

import functools
import json
import shutil
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

from . import check_run, kept, limits, metadata, trace
from .checks.body import (  # noqa: F401
    CONTACT_LIMITS,
    CROSSING,
    JOINT_LIMITS,
    LIMB_LIMITS,
    LIMITS,
    LITE_JOINT_LIMITS,
    LITE_LIMITS,
    Contacts,
    Limbs,
    check_contacts,
    check_deformation,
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
from .checks.cover import check_cover, check_raised
from .checks.files import (  # noqa: F401
    FILES,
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
    check_usd_without_timeline,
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
    check_stretch,
    jumps,
)
from .checks.raised import check_shoulders
from .checks.surface import (  # noqa: F401
    SEE_THROUGH,
    check_closed,
    check_follows,
    check_see_through,
    check_seen,
    closed_manifold,
)
from .paths import BUILD, DIST, NAME, ROOT

VALIDATOR = ROOT / "tools" / "validate-gltf.mjs"


def _nothing(source):
    return ()


class FileCheck(NamedTuple):
    """A check only the release files have: its name, check(source, values) giving (ok, detail), given(source) (the
    files that a command or a library outside Python reads for it and the values from outside it, check_run.listed)
    and whether it reads the runtime's renders and reports."""

    name: str
    check: Callable
    given: Callable = _nothing
    runtime: bool = False


class Files(check_run.Released):
    """The release files as their own checks take them as well: whether Blender runs and, each worked out once, the
    metadata's patches, the lattice of the patch cells, the colourings judged clean and the files of the setups.
    `ran`: whether this run runs the checks outside Python, before the first check of what they wrote."""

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
        """The rules of the body's joints and the poses at the ends of their ranges (posed_ends): the same on both
        models."""
        together = limits.Together(self.motion.skeleton)
        return together, posed_ends(self.motion, together)

    def lacking(self, names):
        """Those of the checks outside Python `names` (runtime.py) that have not passed on the files as they are."""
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


def _glb(variant):
    return DIST / FILES[variant]["glb"]


def _usdz(variant):
    return DIST / FILES[variant]["usdz"]


def _reference(variant):
    return BUILD / "verify" / ("reference.json" if variant == "full" else "reference-lite.json")


def _beside(*kinds, of=(metadata.face_files, metadata.cover_files, metadata.complete_files)):
    """The files of these kinds (glb, usdz) that lie beside the figure's: face, cover and complete."""
    return [DIST / files(NAME)[kind] for files in of for kind in kinds]


def _files(check):
    """A check that reads the release files by itself, check(variant), as a check of the run."""

    def judged(source, values, variant="full"):
        return check(variant)

    return judged


def setup_files(source, values):
    return check_setup_files()


def beside(source, values):
    return check_beside()


def smooth_head(source, values):
    return check_smooth_head()


def without_timeline(source, values):
    return check_usd_without_timeline()


def blender_import(source, values, variant="full"):
    if not source.blender:
        return None, "skipped: Blender checks run with --blender"
    return check_blender_import(variant)


def covered(source, values):
    return check_cover(source.release(), source.motion, values)


def raised(source, values):
    key = json.loads(_meta().read_text())["compatibility"]["skeletonSha256"]
    return check_raised(source.release(), source.motion, key)


def shoulders(source, values):
    return check_shoulders(source.rigged)


def limits_hold(source, values, variant="full"):
    together, ends = source.ends()
    m = source.rigged if variant == "full" else source.lite
    known = {"together": together, "ends": ends, "faces": check_run.faces_of(m)}
    if variant == "full":  # on the rigged model: the patches change cells, not the surface
        known |= {"limbs": check_run.limbs_of(source), "placed": source.held("full")[2], "clips": source.clips}
        return check_limits(source.rigged, source.motion, trunk=True, **known)
    return check_limits(source.lite, source.motion, LITE_JOINT_LIMITS, **known)


def symmetry(source, values, variant="full"):
    return check_symmetry(source.model(variant), source.listed())


def closed(source, values):
    return check_closed(source.lite)


def seen(source, values, variant="full"):
    return check_seen(source.release(), variant, source.motion, source.lattice(), source.rays()[2][variant])


def clean(source, values, variant="full"):
    from .checks.regions import Regions

    regions = Regions(source.model(variant), variant, source.lattice())
    return check_clean(regions, source.colourings(), source.rays()[3][variant])


def outlines(source, values, variant="full"):
    return check_outlines(source.model(variant), variant, source.lattice())


def highlights(source, values):
    return check_highlights()


def roles(source, values):
    return check_roles(source.release(), source.motion, source.listed())


def three_js(source, values, report):
    def deviation(d):
        if "shift" not in d:  # an uncompressed file: one deviation against the skin's own limit
            return f"max deviation {d['maxDeviation'] * 1000:.4f} mm"
        # a compressed file: the rigid shift of the figure apart from the deviation left (ADR 36)
        line = (
            f"shift {d['shift'] * 1000:.4f} mm (limit {d['shiftLimit'] * 1000:g}), "
            f"left {d['left'] * 1000:.4f} mm (limit {d['tolerance'] * 1000:g})"
        )
        return f"{line}: {d['note']}" if d.get("note") else line

    return check_external(BUILD / "verify" / report, deviation)


def realitykit(source, values, folder):
    def passed(d):
        return f"{sum(c['ok'] for c in d['checks'])}/{len(d['checks'])} checks passed"

    return check_external(BUILD / "verify" / folder / "rkcheck.json", passed)


def _lite(check):
    return partial(check, variant="lite")


def _outside(name, check, *reads):
    """A FileCheck of what the checks outside Python `reads` (runtime.py) wrote, judged only where they passed on these
    files: else what lies there is an older build's, or a tool's that stopped."""

    def judged(source, values):
        if lacking := source.lacking(reads):
            return False if source.ran else None, f"not passed on these files: {', '.join(lacking)}"
        return check(source, values)

    return FileCheck(name, judged, lambda source: (source.lacking(reads),), runtime=True)


RENDERERS = ("web-shots", "realitykit", "realitykit-lite")  # the checks outside Python that render the shots


def _table():
    """The check run over the release files, in its order: a check of check_run.CHECKS by name, or a FileCheck. In a
    function of its own: what stands at the top level of this file is in the record of every check kept that runs code
    of it, and an edit to one line would leave none of them standing."""
    return (
        FileCheck(
            "glTF validator",
            _files(check_gltf_validator),
            lambda s: (_glb("full"), _meta(), VALIDATOR, *_beside("glb"), *s.setup_paths("glb")),
        ),
        FileCheck("GLB structure", _files(check_glb_structure)),
        FileCheck("budgets", _files(check_budgets)),
        FileCheck(
            "usdchecker --arkit",
            _files(check_usd_checker),
            lambda s: (_meta(), _usdz("full"), *_beside("usdz"), *s.setup_paths("usdz"), shutil.which("usdchecker")),
        ),
        FileCheck(
            "OpenUSD skinning", _files(check_usd_skinning), lambda s: (_usdz("full"), _meta(), _reference("full"))
        ),
        FileCheck("files beside the figure", beside, lambda s: (_meta(), _glb("full"), *_beside("glb", "usdz"))),
        FileCheck(
            "smooth head",
            smooth_head,
            lambda s: (_meta(), _glb("full"), *_beside("glb", "usdz", of=(metadata.cover_files,))),
        ),
        FileCheck("setup files", setup_files, lambda s: (_meta(), *s.setup_paths("glb"), *s.setup_paths("usdz"))),
        FileCheck("Blender import skinning", blender_import, lambda s: (_glb("full"), _reference("full"), s.blender)),
        "deformation",
        "structures stay apart",
        "broad muscles lie close",
        "limbs out of the trunk",
        FileCheck("muscles of raised arms", shoulders),
        FileCheck("skin and fat cover", covered),
        FileCheck("skin of raised arms", raised),
        FileCheck("limits hold", limits_hold),
        "anchors and props",
        "grip on a bar",
        "bands",
        "stance",
        "balance",
        FileCheck("left/right symmetry", symmetry),
        "see-through",
        FileCheck("cells and patches seen", seen),
        FileCheck("colours read clean", clean),
        FileCheck("outlines smooth", outlines),
        FileCheck("glTF validator, lite", _lite(_files(check_gltf_validator)), lambda s: (_glb("lite"), VALIDATOR)),
        FileCheck("GLB structure, lite", _lite(_files(check_glb_structure))),
        FileCheck("budgets, lite", _lite(_files(check_budgets))),
        FileCheck(
            "usdchecker --arkit, lite",
            _lite(_files(check_usd_checker)),
            lambda s: (
                *(DIST / p for k, p in FILES["lite"].items() if k.startswith("usdz")),
                shutil.which("usdchecker"),
            ),
        ),
        FileCheck(
            "OpenUSD skinning, lite",
            _lite(_files(check_usd_skinning)),
            lambda s: (_usdz("lite"), _meta(), _reference("lite")),
        ),
        FileCheck(
            "lite USDZ without the timeline",
            without_timeline,
            lambda s: (_meta(), _usdz("lite"), DIST / FILES["lite"]["usdzNoClips"]),
        ),
        FileCheck(
            "Blender import skinning, lite",
            _lite(blender_import),
            lambda s: (_glb("lite"), _reference("lite"), s.blender),
        ),
        "deformation, lite",
        FileCheck("limits hold, lite", _lite(limits_hold)),
        "anchors and props, lite",
        "grip on a bar, lite",
        "stance, lite",
        FileCheck("left/right symmetry, lite", _lite(symmetry)),
        FileCheck("closed 2-manifold, lite", closed),
        "see-through, lite",
        FileCheck("cells and patches seen, lite", _lite(seen)),
        FileCheck("colours read clean, lite", _lite(clean)),
        FileCheck("outlines smooth, lite", _lite(outlines)),
        "lite follows the full",
        "stretch",
        _outside("highlights visible", highlights, *RENDERERS),
        _outside("roles visible", roles, *RENDERERS),
        _outside("three.js skinning", partial(three_js, report="web-skin-check.json"), "web-skin"),
        _outside(
            "three.js skinning, meshopt", partial(three_js, report="web-skin-check-meshopt.json"), "web-skin-meshopt"
        ),
        _outside("three.js skinning, lite", partial(three_js, report="web-skin-check-lite.json"), "web-skin-lite"),
        _outside(
            "three.js skinning, lite meshopt",
            partial(three_js, report="web-skin-check-lite-meshopt.json"),
            "web-skin-lite-meshopt",
        ),
        _outside(
            "three.js skinning, face meshopt",
            partial(three_js, report="web-skin-check-face-meshopt.json"),
            "web-skin-face",
        ),
        _outside(
            "three.js skinning, cover meshopt",
            partial(three_js, report="web-skin-check-cover-meshopt.json"),
            "web-skin-cover",
        ),
        _outside(
            "three.js skinning, complete",
            partial(three_js, report="web-skin-check-complete.json"),
            "web-skin-complete",
        ),
        _outside("RealityKit", partial(realitykit, folder="realitykit"), "realitykit"),
        _outside("RealityKit, lite", partial(realitykit, folder="realitykit-lite"), "realitykit-lite"),
        _outside("RealityKit, cover", partial(realitykit, folder="realitykit-cover"), "realitykit-cover"),
    )


RUN = _table()
RUNTIME_CHECKS = tuple(c.name for c in RUN if isinstance(c, FileCheck) and c.runtime)


def _filter_terms(only):
    if not only:
        return []
    return [t.strip().lower() for t in (only.split(",") if isinstance(only, str) else only) if t.strip()]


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
    """Whether verifying with these options selects any check that depends on runtime renders or reports."""
    if not include_runtime:
        return False
    terms = _filter_terms(only)
    return not terms or any(any(term in name.lower() for term in terms) for name in RUNTIME_CHECKS)


def run(
    release=None,
    log=print,
    blender=True,
    rendered=None,
    only=None,
    list_checks=False,
    measure_record=True,
    include_runtime=True,
):
    """The check run over the release files (Files): RUN, on both models where it applies (ADR 13.7); `release` is
    build.Release; `rendered`, when given, runs before the first check that reads the renders and the reports of the
    tools outside Python.

    `only`: comma-separated case-insensitive substrings to filter checks (no values of the examples, no report.json).
    `list_checks`: list every check and its cache status (cached/stale) without running them.
    `measure_record`: write build/verify/values.json (skipped automatically when `only` is set).
    `include_runtime`: include checks that read three.js/RealityKit renders and reports (False under `--no-runtime`).
    """
    from . import stages

    source = Files(release, log, blender, ran=rendered is not None)
    bound = (
        c if isinstance(c, str) else (c.name, partial(c.check, source), partial(c.given, source), c.runtime)
        for c in RUN
    )
    checks = check_run.listed(source, list(bound))
    active = checks if include_runtime else [c for c in checks if not c[3]]
    selected = _filter_checks(active, only)
    if list_checks:  # a listing reads what the build left and never builds: while the build is stale, all are stale
        built = release is not None or stages.release_stands()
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

    results, measured = check_run.run(source, selected, log, rendered)
    if not only:
        if include_runtime:
            (BUILD / "verify").mkdir(parents=True, exist_ok=True)
            with open(BUILD / "verify" / "report.json", "w", encoding="utf-8", newline="\n") as f:
                json.dump(results, f, indent=1)
        if measure_record:
            from . import record  # every value of every example, for the record (ADR 36)

            examples = record.write(measured)
            log(f"values of {len(examples)} examples on both models in {record.VALUES.relative_to(BUILD.parent)}")
    if failed := sum(r["ok"] is False for r in results):
        raise SystemExit(f"{failed} check(s) failed")
    return results
