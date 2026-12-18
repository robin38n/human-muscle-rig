"""Checks on the built files in dist/. Each check returns (ok, detail); `run` prints a table and fails loudly.

The skinning checks hold independent implementations (OpenUSD's UsdSkel, Blender's glTF importer,
three.js, RealityKit) to the reference positions in build/verify/reference.json. Most checks run on both
models, the full one and the lighter one (`variant` "full" or "lite", ADR 13.7).

The checks live in checks/, a module per area. The names other code reads as verify.X (tests, bake, space, lite, an
outside build) stay importable from here, hence the noqa.
"""

import hashlib
import json
import re
import shutil
from pathlib import Path

from . import kept, pose, rays, trace
from .checks.body import (  # noqa: F401
    CONTACT_LIMITS,
    CROSSING,
    JOINT_LIMITS,
    LIMB_LIMITS,
    LIMITS,
    LITE_JOINT_LIMITS,
    LITE_LIMITS,
    STRETCH_LIMIT,
    Contacts,
    Limbs,
    check_contacts,
    check_deformation,
    check_limbs,
    check_limits,
    check_symmetry,
    deformation,
    outside_limits,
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
from .checks.files import (  # noqa: F401
    FILES,
    _metadata,
    check_blender_import,
    check_budgets,
    check_external,
    check_glb_structure,
    check_gltf_validator,
    check_setup_files,
    check_usd_checker,
    check_usd_skinning,
    check_usd_without_timeline,
    glb_clips,
    read_glb,
    setup_paths,
)
from .checks.holds import (  # noqa: F401
    GRIP_LIMITS,
    HOLD_LIMITS,
    STANCE_LIMITS,
    Surface,
    against_props,
    check_anchors,
    check_bands,
    check_grip,
    check_stance,
    stance,
    stance_detail,
    written,
)
from .checks.lengths import (  # noqa: F401
    JUMP,
    STRETCH_BOUNDS,
    SWEEP_STEPS,
    check_stretch,
    jump,
    mirrored,
    stretch_ratios,
)
from .checks.surface import (  # noqa: F401
    SEE_THROUGH,
    check_closed,
    check_follows,
    check_see_through,
    check_seen,
    closed_manifold,
    see_through_frames,
    see_through_place,
)
from .paths import BUILD, CATALOG, DIST, NAME, RIG, ROOT  # noqa: F401

RUNTIME_CHECKS = (
    "highlights visible",
    "roles visible",
    "three.js skinning",
    "three.js skinning, meshopt",
    "three.js skinning, lite",
    "three.js skinning, lite meshopt",
    "RealityKit",
    "RealityKit, lite",
)


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _file_sig(path):
    path = Path(path)
    rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    with trace.aside():
        if not path.is_file():
            return (rel, "missing")
        with open(path, "rb") as f:
            return (rel, hashlib.file_digest(f, "sha256").hexdigest())


def _dir_sig(folder, suffix=".png"):
    folder = Path(folder)
    with trace.aside():
        if not folder.exists():
            return ()
        return tuple(_file_sig(p) for p in sorted(folder.rglob(f"*{suffix}")) if p.is_file())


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


def _kept(name):
    """The name a check is kept by (kept.result)."""
    return f"checks/{_slug(name)}"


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
    """Every check, on both models where it applies (ADR 13.7); `release` is build.Release; `rendered`, when
    given, runs before the first check that reads the renders and the reports of the tools outside Python.

    `only`: comma-separated case-insensitive substrings to filter checks (skips record.measure and report.json).
    `list_checks`: list every check and its cache status (cached/stale) without running them.
    `measure_record`: write build/verify/values.json (skipped automatically when `only` is set).
    `include_runtime`: include checks that read three.js/RealityKit renders and reports (False under `--no-runtime`).
    """
    from . import balance, build, patches, stages, timing

    given_release = () if release is None else (kept.key(release),)  # a release in memory: no record sees it

    @trace.once
    def get_release():
        if release is not None:
            return release
        if stages.build().stale() is None and stages.RELEASE.exists():
            return timing.timed("models", stages.release)
        return timing.timed("models", build.models, lambda *_: None)

    @trace.once
    def get_motion():
        return pose.Motion.of(get_release().rigged)

    @trace.once
    def get_listed():
        return _metadata().get("patches", ())

    @trace.once
    def lattice():
        return patches.Lattice.load()

    @trace.once
    def get_limbs():
        return Limbs(get_release().rigged)

    @trace.once
    def get_surface(variant):
        return Surface(get_release().model(variant))

    @trace.once
    def get_written(variant):
        return written(get_release().full, variant)

    @trace.once
    def rays_from_outside():
        rel = get_release()
        mot = get_motion()
        kinds = see_through_frames(rel, mot)
        frames = {name: q for group in kinds.values() for name, q in group.items()}
        counts, seen, fronts = rays.measured({"full": rel.full, "lite": rel.lite}, frames, log)
        return counts, {kind: list(group) for kind, group in kinds.items()}, seen, fronts, frames

    def see_through(variant):
        counts, kinds, _, _, frames = rays_from_outside()
        shown = get_release().model(variant)
        return check_see_through(counts[variant], kinds, variant, lambda name: see_through_place(shown, frames[name]))

    def seen(variant):
        return check_seen(get_release(), variant, get_motion(), lattice(), rays_from_outside()[2][variant])

    memo = {}  # what the checks measure on each frame; the record of the examples reads it too

    @trace.once
    def colourings():
        return clean_colourings(get_release(), get_motion(), log)

    def clean(variant):
        regions = patches.Regions(get_release().model(variant), variant, lattice())
        return check_clean(regions, colourings(), rays_from_outside()[3][variant])

    def blender_import(variant):
        if not blender:
            return None, "skipped: Blender checks run with --blender"
        return check_blender_import(variant)

    def web(file):
        def deviation(d):
            if "shift" not in d:  # an uncompressed file: one deviation against the skin's own limit
                return f"max deviation {d['maxDeviation'] * 1000:.4f} mm"
            # a compressed file: the rigid shift of the figure apart from the deviation left (ADR 36)
            line = (
                f"shift {d['shift'] * 1000:.4f} mm (limit {d['shiftLimit'] * 1000:g}), "
                f"left {d['left'] * 1000:.4f} mm (limit {d['tolerance'] * 1000:g})"
            )
            return f"{line}: {d['note']}" if d.get("note") else line

        return check_external("web", BUILD / "verify" / file, deviation)

    def realitykit(folder):
        def passed(d):
            return f"{sum(c['ok'] for c in d['checks'])}/{len(d['checks'])} checks passed"

        return check_external("rk", BUILD / "verify" / folder / "rkcheck.json", passed)

    @trace.once
    def setup_file_paths(kind):
        with trace.aside():
            if not (DIST / f"{NAME}.json").exists():
                return ()
            return tuple(sorted(setup_paths(kind).values()))

    meta_path = DIST / f"{NAME}.json"
    validate_mjs = ROOT / "tools" / "validate-gltf.mjs"

    def _run_stance(variant):
        rel = get_release()
        shown = None if variant == "full" else rel.lite
        ex = {}
        res = check_stance(rel.full, variant, shown, written_data=get_written(variant), per_example=ex)
        memo[("stance", variant)] = ex
        return res

    def _run_grip(variant):
        ex = {}
        res = check_grip(get_release().full, *get_written(variant), per_example=ex)
        memo[("grip", variant)] = ex
        return res

    def item(name, fn, given=(), runtime=False):
        """A check, kept by what it reads and runs (kept.result) and by `given`: the files that a command or a library
        outside Python reads for it and the values from outside it (a function of them, where the build runs first)."""
        return (name, fn, lambda: (*(given() if callable(given) else given), *given_release), runtime)

    def variant_checks(variant):
        full_v = variant == "full"
        sfx = "" if full_v else ", lite"
        glb = DIST / FILES[variant]["glb"]
        usdz = DIST / FILES[variant]["usdz"]
        ref_json = BUILD / "verify" / ("reference.json" if full_v else "reference-lite.json")
        out = [
            item(
                f"glTF validator{sfx}",
                check_gltf_validator if full_v else (lambda: check_gltf_validator("lite")),
                (lambda: (glb, meta_path, validate_mjs, *setup_file_paths("glb"))) if full_v else (glb, validate_mjs),
            ),
            item(
                f"GLB structure{sfx}",
                check_glb_structure if full_v else (lambda: check_glb_structure("lite")),
            ),
            item(
                f"budgets{sfx}",
                check_budgets if full_v else (lambda: check_budgets("lite")),
            ),
            item(
                f"usdchecker --arkit{sfx}",
                check_usd_checker if full_v else (lambda: check_usd_checker("lite")),
                (lambda: (meta_path, usdz, *setup_file_paths("usdz"), shutil.which("usdchecker")))
                if full_v
                else (
                    *(DIST / p for k, p in FILES["lite"].items() if k.startswith("usdz")),
                    shutil.which("usdchecker"),
                ),
            ),
            item(
                f"OpenUSD skinning{sfx}",
                check_usd_skinning if full_v else (lambda: check_usd_skinning("lite")),
                (usdz, meta_path, ref_json),
            ),
        ]
        if full_v:
            out.append(
                item(
                    "setup files",
                    check_setup_files,
                    lambda: (meta_path, *setup_file_paths("glb"), *setup_file_paths("usdz")),
                )
            )
        else:
            out.append(
                item(
                    "lite USDZ without the timeline",
                    check_usd_without_timeline,
                    (meta_path, usdz, DIST / FILES["lite"]["usdzNoClips"]),
                )
            )
        out.extend(
            [
                item(
                    f"Blender import skinning{sfx}",
                    lambda v=variant: blender_import(v),
                    (glb, ref_json, blender),
                ),
                item(
                    f"deformation{sfx}",
                    (lambda: check_deformation(get_release().rigged, get_release().clips, get_motion(), memo=memo))
                    if full_v
                    else (
                        lambda: check_deformation(
                            get_release().lite, get_release().clips, get_motion(), LITE_LIMITS, memo, "lite"
                        )
                    ),
                ),
            ]
        )
        if full_v:
            out.extend(
                [
                    item(
                        "structures stay apart",
                        lambda: check_contacts(get_release().rigged, get_release().clips, get_motion(), memo),
                    ),
                    item(
                        "limbs out of the trunk",
                        lambda: check_limbs(
                            get_release().rigged, get_release().clips, get_motion(), memo, limbs=get_limbs()
                        ),
                    ),
                ]
            )
        out.extend(
            [
                item(
                    f"limits hold{sfx}",
                    (lambda: check_limits(get_release().rigged, get_motion(), trunk=True, limbs=get_limbs()))
                    if full_v
                    else (lambda: check_limits(get_release().lite, get_motion(), LITE_JOINT_LIMITS)),
                ),
                item(
                    f"anchors and props{sfx}",
                    (
                        lambda: check_anchors(
                            get_release().full,
                            *get_written("full"),
                            closed=get_release().lite,
                            memo=memo,
                            body=get_surface("full"),
                            enclosing=get_surface("lite"),
                        )
                    )
                    if full_v
                    else (
                        lambda: check_anchors(
                            get_release().full,
                            *get_written("lite"),
                            get_release().lite,
                            closed=get_release().lite,
                            memo=memo,
                            body=get_surface("lite"),
                            enclosing=get_surface("lite"),
                        )
                    ),
                ),
                item(
                    "grip on a bar" if full_v else "grip on a bar, lite",
                    lambda v=variant: _run_grip(v),
                ),
            ]
        )
        if full_v:
            out.append(
                item(
                    "bands",
                    lambda: check_bands(get_release().full, *get_written("full"), get_release().lite, memo=memo),
                )
            )
        out.append(
            item(
                f"stance{sfx}",
                lambda v=variant: _run_stance(v),
            )
        )
        if full_v:
            out.append(
                item(
                    "balance",
                    lambda: balance.check(get_release().full, *get_written("full"), get_release().lite),
                )
            )
        out.append(
            item(
                f"left/right symmetry{sfx}",
                lambda v=variant: check_symmetry(get_release().model(v), get_listed()),
            )
        )
        if not full_v:
            out.append(
                item(
                    "closed 2-manifold, lite",
                    lambda: check_closed(get_release().lite),
                )
            )
        out.extend(
            [
                item(
                    f"see-through{sfx}",
                    lambda v=variant: see_through(v),
                ),
                item(
                    f"cells and patches seen{sfx}",
                    lambda v=variant: seen(v),
                ),
                item(
                    f"colours read clean{sfx}",
                    lambda v=variant: clean(v),
                ),
                item(
                    f"outlines smooth{sfx}",
                    lambda v=variant: check_outlines(get_release().model(v), v, lattice()),
                ),
            ]
        )
        return out

    # deformation, contacts, limbs and limits on the rigged model: the patches change cells, not the surface
    checks = [
        *variant_checks("full"),
        *variant_checks("lite"),
        item(
            "lite follows the full",
            lambda: check_follows(get_release().full, get_release().lite, get_release().clips, get_motion(), memo),
        ),
        item(
            "stretch",
            lambda: check_stretch(get_release().rigged, get_release().clips, get_motion(), log),
        ),
        item(
            "highlights visible",
            check_highlights,
            runtime=True,
        ),
        item(
            "roles visible",
            lambda: check_roles(get_release(), get_motion(), get_listed()),
            runtime=True,
        ),
        *(
            item(
                label,
                lambda f=filename: web(f),
                runtime=True,
            )
            for label, tag, filename in (
                ("three.js skinning", "full", "web-skin-check.json"),
                ("three.js skinning, meshopt", "meshopt", "web-skin-check-meshopt.json"),
                ("three.js skinning, lite", "lite", "web-skin-check-lite.json"),
                ("three.js skinning, lite meshopt", "lite_meshopt", "web-skin-check-lite-meshopt.json"),
            )
        ),
        *(
            item(
                label,
                lambda d=folder: realitykit(d),
                runtime=True,
            )
            for label, tag, folder in (
                ("RealityKit", "full", "realitykit"),
                ("RealityKit, lite", "lite", "realitykit-lite"),
            )
        ),
    ]

    active = checks if include_runtime else [c for c in checks if not c[3]]
    selected = _filter_checks(active, only)
    if list_checks:  # a listing reads what the build left and never builds: while the build is stale, all are stale
        built = release is not None or (stages.build().stale() is None and stages.RELEASE.exists())
        summary = []
        for name, _, given, _ in selected:
            try:
                hit = built and kept.stands(_kept(name), *given())
            except Exception:
                hit = False
            status = "cached" if hit else "stale"
            log(f"{status:6s}  {name}")
            summary.append({"name": name, "status": status})
        return summary

    results, failed, waited, cached_hits = [], 0, False, 0
    for name, check, given, after_rendered in selected:
        if after_rendered and rendered and not waited:
            rendered()
            waited = True
        ran = []

        def judged(name=name, check=check, ran=ran):
            ran.append(name)
            return check()

        passed = lambda found: found[0] is True  # noqa: E731
        ok, detail = timing.timed(f"check: {name}", kept.result, _kept(name), judged, *given(), keep=passed)
        cached_hits += not ran
        log(f"{'PASS' if ok else 'SKIP' if ok is None else 'FAIL'}  {name:31s} {detail}{'' if ran else ' [cached]'}")
        results.append({"name": name, "ok": ok, "detail": detail})
        failed += ok is False

    if cached_hits:
        log(f"per-check cache: {cached_hits}/{len(selected)} checks reused")

    if not only:
        if include_runtime:
            (BUILD / "verify").mkdir(parents=True, exist_ok=True)
            with open(BUILD / "verify" / "report.json", "w", encoding="utf-8", newline="\n") as f:
                json.dump(results, f, indent=1)
        if measure_record:
            from . import record  # every value of every example, for the record (ADR 36)

            measured = []

            def measure():
                written_cache = {v: get_written(v) for v in ("full", "lite")}
                surf_cache = {v: get_surface(v) for v in ("full", "lite")}
                rays = rays_from_outside()[0]
                values = record.measure(get_release(), get_motion(), rays, log, memo, written_cache, surf_cache)
                record.write(values)
                measured.append(len(values))

            # it takes what the checks measured (memo): made anew where one of them was
            checks_kept = [kept.where(_kept(name)) for name, *_ in selected]
            timing.timed("record", kept.result, "record", measure, *checks_kept, made=[record.VALUES])
            with trace.aside():
                count = measured[0] if measured else len(json.loads(record.VALUES.read_text("utf-8"))["examples"])
            where = record.VALUES.relative_to(BUILD.parent)
            log(f"values of {count} examples on both models in {where}{'' if measured else ' [cached]'}")
    if failed:
        raise SystemExit(f"{failed} check(s) failed")
    return results
