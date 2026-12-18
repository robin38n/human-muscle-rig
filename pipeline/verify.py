"""Checks on the built files in dist/. Each check returns (ok, detail); `run` prints a table and fails loudly.

The skinning checks hold independent implementations (OpenUSD's UsdSkel, Blender's glTF importer,
three.js, RealityKit) to the reference positions in build/verify/reference.json. Most checks run on both
models, the full one and the lighter one (`variant` "full" or "lite", DESIGN §13.7).

The checks live in checks/, a module per area. The names other code reads as verify.X (tests, bake, space, lite, an
outside build) stay importable from here, hence the noqa.
"""

import hashlib
import json
import os
import pickle
import re
import shutil
from functools import cache as memoize
from pathlib import Path

from . import cache as disk_cache
from . import pose, rays, trace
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
    """Where a check that passed is kept, by the key of what it read."""
    return BUILD / "stages" / "checks" / f"{_slug(name)}.json"


def _kept_check(name, key):
    """(True, detail) of a check that passed with this key, as `_keep_check` kept it; else None."""
    if not disk_cache.enabled:
        return None
    with trace.aside():
        try:
            saved = json.loads(_kept(name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return (True, saved["detail"]) if saved.get("key") == key and saved.get("ok") is True else None


def _keep_check(name, key, detail):
    """Keep a check that passed, with the key of what it read."""
    path = _kept(name)
    with trace.aside():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".tmp.{os.getpid()}.{path.name}")
        tmp.write_text(json.dumps({"name": name, "key": key, "ok": True, "detail": detail}), encoding="utf-8")
        os.replace(tmp, path)


def _record(key, read, measure, log):
    """The values of every example, `measure()`, written to the record's file (record.write) and kept there while `key`
    stays the same; `read`: the files they are measured from, counted as read where they are kept."""
    from . import record, timing

    stamp = _kept("_record").with_name("_record.key")
    with trace.aside():
        kept = disk_cache.valid(stamp, key, record.VALUES)
    where = record.VALUES.relative_to(BUILD.parent)
    if kept:
        with trace.aside():
            count = len(json.loads(record.VALUES.read_text(encoding="utf-8"))["examples"])
            mods = disk_cache.sources("record")
        trace.used_code(*mods)
        trace.read(record.VALUES, *read)
        log(f"values of {count} examples on both models in {where} [cached]")
        return
    values = timing.timed("record", measure)
    record.write(values)
    with trace.aside():
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(key)
    log(f"values of {len(values)} examples on both models in {where}")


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
    """Every check, on both models where it applies (DESIGN §13.7); `release` is build.Release; `rendered`, when
    given, runs before the first check that reads the renders and the reports of the tools outside Python.

    `only`: comma-separated case-insensitive substrings to filter checks (skips record.measure and report.json).
    `list_checks`: list every check and its cache status (cached/stale) without running them.
    `measure_record`: write build/verify/values.json (skipped automatically when `only` is set).
    `include_runtime`: include checks that read three.js/RealityKit renders and reports (False under `--no-runtime`).
    """
    from . import balance, build, contact, patches, stages, timing

    @memoize
    def get_release():
        if release is not None:
            return release
        if stages.build().stale() is None and stages.RELEASE.exists():
            return timing.timed("models", stages.release)
        return timing.timed("models", build.models, lambda *_: None)

    @memoize
    def get_motion():
        return pose.Motion.of(get_release().rigged)

    @memoize
    def get_listed():
        return _metadata().get("patches", ())

    @memoize
    def lattice():
        return patches.Lattice.load()

    @memoize
    def get_limbs():
        return Limbs(get_release().rigged)

    @memoize
    def get_surface(variant):
        return Surface(get_release().model(variant))

    @memoize
    def get_written(variant):
        return written(get_release().full, variant)

    @memoize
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

    @memoize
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
            # a compressed file: the rigid shift of the figure apart from the deviation left (DESIGN §36)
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

    @memoize
    def fsig(path):
        return _file_sig(path)

    @memoize
    def code_sig(*modules, include_lock=False):
        return disk_cache.code_key(*modules, include_lock=include_lock)

    @memoize
    def release_sig():
        """The release as one hash: the models with their skeletons (all that rig/joints.yaml gives them), the clips and
        the patches."""
        return hashlib.sha256(pickle.dumps(get_release(), protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()

    @memoize
    def inputs():
        """What a check of the models may read beside the release: every file of rig/ and catalog/, and the examples
        (rig/motion/, or what carry made of them for this body)."""
        with trace.aside():
            return tuple(dict.fromkeys(stages.files(RIG, CATALOG, pose.examples())))

    @memoize
    def setup_file_paths(kind):
        with trace.aside():
            if not (DIST / f"{NAME}.json").exists():
                return ()
            return tuple(sorted(setup_paths(kind).values()))

    def render_sigs():
        folders = {folder for _, folder in (*contact.SOURCES, *contact.LITE_SOURCES)}
        return tuple((str(f), _dir_sig(f, ".png")) for f in sorted(folders))

    meta_path = DIST / f"{NAME}.json"
    shots_path = BUILD / "verify" / "shots.json"
    body_npz = BUILD / "body.npz"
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

    def item(name, fn, tag, *, models=False, files=(), mods=(), lock=False, extra=(), runtime=False):
        """A check kept by the key of what it reads: `files` (by content; counted as read where it is kept), its code
        (`mods`) and, with `models`, the whole release and every file it may read beside it (`inputs`), which a list of
        its own would miss in part."""

        def key_fn():
            file_list = (*(inputs() if models else ()), *(files() if callable(files) else files))
            vals = [tag, release_sig() if models else None, *map(fsig, file_list)]
            vals += [*(extra() if callable(extra) else extra), code_sig(*mods, include_lock=lock)]
            return disk_cache.key(*vals), mods, file_list

        return (name, fn, key_fn, runtime)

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
                ("gltf_val", variant),
                files=(lambda: (glb, meta_path, validate_mjs, *setup_file_paths("glb")))
                if full_v
                else (glb, validate_mjs),
                mods=("checks.files",),
            ),
            item(
                f"GLB structure{sfx}",
                check_glb_structure if full_v else (lambda: check_glb_structure("lite")),
                ("glb_struct", variant),
                files=(glb, meta_path),
                mods=("checks.files",),
            ),
            item(
                f"budgets{sfx}",
                check_budgets if full_v else (lambda: check_budgets("lite")),
                ("budgets", variant),
                files=(meta_path, *(DIST / p for p in FILES[variant].values())),
                mods=("checks.files",),
            ),
            item(
                f"usdchecker --arkit{sfx}",
                check_usd_checker if full_v else (lambda: check_usd_checker("lite")),
                ("usdchecker", variant),
                files=(lambda: (meta_path, usdz, *setup_file_paths("usdz")))
                if full_v
                else tuple(DIST / p for k, p in FILES["lite"].items() if k.startswith("usdz")),
                extra=lambda: (shutil.which("usdchecker"),),
                mods=("checks.files",),
            ),
            item(
                f"OpenUSD skinning{sfx}",
                check_usd_skinning if full_v else (lambda: check_usd_skinning("lite")),
                ("usd_skin", variant),
                files=(usdz, meta_path, ref_json),
                mods=("checks.files",),
                lock=True,
            ),
        ]
        if full_v:
            out.append(
                item(
                    "setup files",
                    check_setup_files,
                    "setups",
                    files=lambda: (meta_path, *setup_file_paths("glb"), *setup_file_paths("usdz")),
                    mods=("checks.files",),
                    lock=True,
                )
            )
        else:
            out.append(
                item(
                    "lite USDZ without the timeline",
                    check_usd_without_timeline,
                    "usd_bare",
                    files=(meta_path, usdz, DIST / FILES["lite"]["usdzNoClips"]),
                    mods=("checks.files",),
                    lock=True,
                )
            )
        out.extend(
            [
                item(
                    f"Blender import skinning{sfx}",
                    lambda v=variant: blender_import(v),
                    ("blender_imp", variant),
                    files=(glb, ref_json),
                    extra=(blender,),
                    mods=("checks.files", "blender_ops"),
                    lock=True,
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
                    ("deform", variant),
                    models=True,
                    mods=("checks.body",),
                ),
            ]
        )
        if full_v:
            out.extend(
                [
                    item(
                        "structures stay apart",
                        lambda: check_contacts(get_release().rigged, get_release().clips, get_motion(), memo),
                        "contacts",
                        models=True,
                        mods=("checks.body",),
                    ),
                    item(
                        "limbs out of the trunk",
                        lambda: check_limbs(
                            get_release().rigged, get_release().clips, get_motion(), memo, limbs=get_limbs()
                        ),
                        "limbs",
                        models=True,
                        mods=("checks.body",),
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
                    ("limits", variant),
                    models=True,
                    mods=("checks.body",),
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
                    ("anchors", variant),
                    models=True,
                    files=(glb, meta_path),
                    mods=("checks.holds",),
                ),
                item(
                    "grip on a bar" if full_v else "grip on a bar, lite",
                    lambda v=variant: _run_grip(v),
                    ("grip", variant),
                    models=True,
                    files=(glb, meta_path),
                    mods=("checks.holds",),
                ),
            ]
        )
        if full_v:
            out.append(
                item(
                    "bands",
                    lambda: check_bands(get_release().full, *get_written("full"), get_release().lite, memo=memo),
                    "bands",
                    models=True,
                    files=(glb, meta_path),
                    mods=("checks.holds",),
                )
            )
        out.append(
            item(
                f"stance{sfx}",
                lambda v=variant: _run_stance(v),
                ("stance", variant),
                models=True,
                files=(glb, meta_path),
                mods=("checks.holds",),
            )
        )
        if full_v:
            out.append(
                item(
                    "balance",
                    lambda: balance.check(get_release().full, *get_written("full"), get_release().lite),
                    "balance",
                    models=True,
                    files=(glb, meta_path),
                    mods=("balance",),
                )
            )
        out.append(
            item(
                f"left/right symmetry{sfx}",
                lambda v=variant: check_symmetry(get_release().model(v), get_listed()),
                ("sym", variant),
                models=True,
                files=(meta_path,),
                mods=("checks.body",),
            )
        )
        if not full_v:
            out.append(
                item(
                    "closed 2-manifold, lite",
                    lambda: check_closed(get_release().lite),
                    ("closed", "lite"),
                    models=True,
                    mods=("checks.surface",),
                )
            )
        out.extend(
            [
                item(
                    f"see-through{sfx}",
                    lambda v=variant: see_through(v),
                    ("seethrough", variant),
                    models=True,
                    mods=("checks.surface", "rays"),
                ),
                item(
                    f"cells and patches seen{sfx}",
                    lambda v=variant: seen(v),
                    ("seen", variant),
                    models=True,
                    files=(body_npz, shots_path, meta_path),
                    mods=("checks.surface", "rays", "patches"),
                ),
                item(
                    f"colours read clean{sfx}",
                    lambda v=variant: clean(v),
                    ("clean", variant),
                    models=True,
                    files=(body_npz, shots_path, meta_path),
                    mods=("checks.colour", "checks.lengths", "rays", "patches"),
                ),
                item(
                    f"outlines smooth{sfx}",
                    lambda v=variant: check_outlines(get_release().model(v), v, lattice()),
                    ("outlines", variant),
                    models=True,
                    files=(body_npz,),
                    mods=("checks.colour", "patches"),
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
            "follows",
            models=True,
            mods=("checks.surface",),
        ),
        item(
            "stretch",
            lambda: check_stretch(get_release().rigged, get_release().clips, get_motion(), log),
            "stretch",
            models=True,
            files=(meta_path,),
            mods=("checks.lengths",),
        ),
        item(
            "highlights visible",
            check_highlights,
            "highlights",
            files=(shots_path,),
            extra=lambda: (render_sigs(),),
            mods=("checks.colour", "contact"),
            runtime=True,
        ),
        item(
            "roles visible",
            lambda: check_roles(get_release(), get_motion(), get_listed()),
            "roles",
            models=True,
            files=(shots_path, meta_path),
            extra=lambda: (render_sigs(),),
            mods=("checks.colour", "contact", "rays"),
            runtime=True,
        ),
        *(
            item(
                label,
                lambda f=filename: web(f),
                ("web", tag),
                files=(BUILD / "verify" / filename,),
                mods=("checks.files",),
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
                ("rk", tag),
                files=(BUILD / "verify" / folder / "rkcheck.json",),
                mods=("checks.files",),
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
        for name, _, key_fn, _ in selected:
            try:
                hit = built and _kept_check(name, key_fn()[0]) is not None
            except Exception:
                hit = False
            status = "cached" if hit else "stale"
            log(f"{status:6s}  {name}")
            summary.append({"name": name, "status": status})
        return summary

    results, failed, waited, cached_hits = [], 0, False, 0
    for name, check, key_fn, after_rendered in selected:
        if after_rendered and rendered and not waited:
            rendered()
            waited = True
        key, code_mods, file_reads = key_fn()
        hit = _kept_check(name, key)
        if hit is not None:
            ok, detail = hit
            cached_hits += 1
            with trace.aside():
                mods = disk_cache.sources(*code_mods) if code_mods else []
            if mods:
                trace.used_code(*mods)
            if file_reads:
                trace.read(*file_reads)
            log(f"PASS  {name:31s} {detail} [cached]")
        else:
            ok, detail = timing.timed(f"check: {name}", check)
            if ok is True:
                _keep_check(name, key, detail)
            log(f"{'PASS' if ok else 'SKIP' if ok is None else 'FAIL'}  {name:31s} {detail}")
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
            from . import record  # every value of every example, for the record (DESIGN §36)

            rec_files = (*inputs(), DIST / FILES["full"]["glb"], DIST / FILES["lite"]["glb"], meta_path)
            rec_key = disk_cache.key(
                "record",
                release_sig(),
                *map(fsig, rec_files),
                code_sig(
                    "record", "checks.body", "checks.holds", "checks.lengths", "checks.surface", "balance", "rays"
                ),
            )

            def measure():
                written_cache = {v: get_written(v) for v in ("full", "lite")}
                surf_cache = {v: get_surface(v) for v in ("full", "lite")}
                rays = rays_from_outside()[0]
                return record.measure(get_release(), get_motion(), rays, log, memo, written_cache, surf_cache)

            _record(rec_key, rec_files, measure, log)
    if failed:
        raise SystemExit(f"{failed} check(s) failed")
    return results
