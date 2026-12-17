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
from .paths import BUILD, DIST, NAME, RIG, ROOT  # noqa: F401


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


def _model_sig(m):
    sk = m.skeleton
    return disk_cache.key(
        sk.names,
        sk.parents,
        sk.positions,
        sk.offsets,
        [(n, la.V, la.N, la.UV, la.joints, la.weights, la.F, la.cell, la.occlusion) for n, la in m.layers.items()],
        [(i.id, i.cell, i.side, i.triangles) for i in m.instances],
    )


def _clips_sig(clips):
    return disk_cache.key(
        [
            (
                c["name"],
                c["times"],
                c["rotations"],
                c["root_translation"],
                c.get("loop"),
                c.get("setup"),
                c.get("holds"),
            )
            for c in clips
        ]
    )


def _motion_sig(motion):
    return disk_cache.key(
        motion.poses,
        motion.clips,
        {n: [p.describe() for p in s.values()] for n, s in motion.setups.items()},
        [
            (n, a.joint, a.offset, a.region, a.within, a.facing, a.along, a.back)
            for n, a in sorted(motion.anchors.items())
        ],
    )


def _filter_checks(checks, only):
    if not only:
        return checks
    terms = [t.strip().lower() for t in (only.split(",") if isinstance(only, str) else only) if t.strip()]
    if not terms:
        return checks
    selected = [c for c in checks if any(term in c[0].lower() for term in terms)]
    if not selected:
        names = ", ".join(c[0] for c in checks)
        raise SystemExit(f"no verification checks match {only!r}; available: {names}")
    return selected


def run(release=None, log=print, blender=True, rendered=None, only=None, list_checks=False, measure_record=True):
    """Every check, on both models where it applies (DESIGN §13.7); `release` is build.Release; `rendered`, when
    given, runs before the first check that reads the renders and the reports of the tools outside Python.

    `only`: comma-separated case-insensitive substrings to filter checks (skips record.measure and report.json).
    `list_checks`: list every check and its cache status (cached/stale) without running them.
    `measure_record`: write build/verify/values.json (skipped automatically when `only` is set).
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

    # Cached digests for per-check invalidation (all evaluated lazily inside trace.aside())
    @memoize
    def fsig(path):
        return _file_sig(path)

    @memoize
    def code_sig(*modules, include_lock=False):
        return disk_cache.code_key(*modules, include_lock=include_lock)

    @memoize
    def rel_sig(part):
        rel = get_release()
        if part == "rigged":
            return _model_sig(rel.rigged)
        if part == "full":
            return _model_sig(rel.full)
        if part == "lite":
            return _model_sig(rel.lite)
        if part == "clips":
            return _clips_sig(rel.clips)
        if part == "motion":
            return _motion_sig(get_motion())
        raise KeyError(part)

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
    limits_yaml = RIG / "limits.yaml"
    patches_yaml = RIG / "patches.yaml"
    usage_yaml = RIG / "usage.yaml"
    structures_yaml = RIG / "structures.yaml"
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

    def _run_balance():
        rel = get_release()
        ex = {}
        res = balance.check(rel.full, *get_written("full"), rel.lite, per_example=ex)
        memo[("balance", "lite")] = ex
        return res

    # (name, fn, key_fn -> (key, code_modules, file_reads), after_rendered)
    # deformation, contacts, limbs and limits on the rigged model: the patches change cells, not the surface
    checks = [
        (
            "glTF validator",
            check_gltf_validator,
            lambda: (
                disk_cache.key(
                    "gltf_val",
                    "full",
                    fsig(DIST / FILES["full"]["glb"]),
                    fsig(meta_path),
                    fsig(validate_mjs),
                    [fsig(p) for p in setup_file_paths("glb")],
                    code_sig("checks.files"),
                ),
                ("checks.files",),
                (DIST / FILES["full"]["glb"], meta_path, validate_mjs, *setup_file_paths("glb")),
            ),
            False,
        ),
        (
            "GLB structure",
            check_glb_structure,
            lambda: (
                disk_cache.key(
                    "glb_struct", "full", fsig(DIST / FILES["full"]["glb"]), fsig(meta_path), code_sig("checks.files")
                ),
                ("checks.files",),
                (DIST / FILES["full"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "budgets",
            check_budgets,
            lambda: (
                disk_cache.key(
                    "budgets",
                    "full",
                    fsig(meta_path),
                    [fsig(DIST / p) for p in FILES["full"].values()],
                    code_sig("checks.files"),
                ),
                ("checks.files",),
                (meta_path, *(DIST / p for p in FILES["full"].values())),
            ),
            False,
        ),
        (
            "usdchecker --arkit",
            check_usd_checker,
            lambda: (
                disk_cache.key(
                    "usdchecker",
                    "full",
                    shutil.which("usdchecker"),
                    fsig(meta_path),
                    fsig(DIST / FILES["full"]["usdz"]),
                    [fsig(p) for p in setup_file_paths("usdz")],
                    code_sig("checks.files"),
                ),
                ("checks.files",),
                (meta_path, DIST / FILES["full"]["usdz"], *setup_file_paths("usdz")),
            ),
            False,
        ),
        (
            "OpenUSD skinning",
            check_usd_skinning,
            lambda: (
                disk_cache.key(
                    "usd_skin",
                    "full",
                    fsig(DIST / FILES["full"]["usdz"]),
                    fsig(meta_path),
                    fsig(BUILD / "verify" / "reference.json"),
                    code_sig("checks.files", include_lock=True),
                ),
                ("checks.files",),
                (DIST / FILES["full"]["usdz"], meta_path, BUILD / "verify" / "reference.json"),
            ),
            False,
        ),
        (
            "setup files",
            check_setup_files,
            lambda: (
                disk_cache.key(
                    "setups",
                    fsig(meta_path),
                    [fsig(p) for p in setup_file_paths("glb")],
                    [fsig(p) for p in setup_file_paths("usdz")],
                    code_sig("checks.files", include_lock=True),
                ),
                ("checks.files",),
                (meta_path, *setup_file_paths("glb"), *setup_file_paths("usdz")),
            ),
            False,
        ),
        (
            "Blender import skinning",
            lambda: blender_import("full"),
            lambda: (
                disk_cache.key(
                    "blender_imp",
                    "full",
                    blender,
                    fsig(DIST / FILES["full"]["glb"]),
                    fsig(BUILD / "verify" / "reference.json"),
                    code_sig("checks.files", "blender_ops", include_lock=True),
                ),
                ("checks.files", "blender_ops"),
                (DIST / FILES["full"]["glb"], BUILD / "verify" / "reference.json"),
            ),
            False,
        ),
        (
            "deformation",
            lambda: check_deformation(get_release().rigged, get_release().clips, get_motion(), memo=memo),
            lambda: (
                disk_cache.key(
                    "deform", "full", rel_sig("rigged"), rel_sig("clips"), rel_sig("motion"), code_sig("checks.body")
                ),
                ("checks.body",),
                (),
            ),
            False,
        ),
        (
            "structures stay apart",
            lambda: check_contacts(get_release().rigged, get_release().clips, get_motion(), memo),
            lambda: (
                disk_cache.key(
                    "contacts", rel_sig("rigged"), rel_sig("clips"), rel_sig("motion"), code_sig("checks.body")
                ),
                ("checks.body",),
                (),
            ),
            False,
        ),
        (
            "limbs out of the trunk",
            lambda: check_limbs(get_release().rigged, get_release().clips, get_motion(), memo, limbs=get_limbs()),
            lambda: (
                disk_cache.key(
                    "limbs", rel_sig("rigged"), rel_sig("clips"), rel_sig("motion"), code_sig("checks.body")
                ),
                ("checks.body",),
                (),
            ),
            False,
        ),
        (
            "limits hold",
            lambda: check_limits(get_release().rigged, get_motion(), trunk=True, limbs=get_limbs()),
            lambda: (
                disk_cache.key(
                    "limits", "full", rel_sig("rigged"), rel_sig("motion"), fsig(limits_yaml), code_sig("checks.body")
                ),
                ("checks.body",),
                (limits_yaml,),
            ),
            False,
        ),
        (
            "anchors and props",
            lambda: check_anchors(
                get_release().full,
                *get_written("full"),
                closed=get_release().lite,
                memo=memo,
                body=get_surface("full"),
                enclosing=get_surface("lite"),
            ),
            lambda: (
                disk_cache.key(
                    "anchors",
                    "full",
                    rel_sig("full"),
                    rel_sig("lite"),
                    fsig(DIST / FILES["full"]["glb"]),
                    fsig(meta_path),
                    code_sig("checks.holds"),
                ),
                ("checks.holds",),
                (DIST / FILES["full"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "grip on a bar",
            lambda: _run_grip("full"),
            lambda: (
                disk_cache.key(
                    "grip",
                    "full",
                    rel_sig("full"),
                    fsig(DIST / FILES["full"]["glb"]),
                    fsig(meta_path),
                    code_sig("checks.holds"),
                ),
                ("checks.holds",),
                (DIST / FILES["full"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "bands",
            lambda: check_bands(get_release().full, *get_written("full"), get_release().lite, memo=memo),
            lambda: (
                disk_cache.key(
                    "bands",
                    rel_sig("full"),
                    rel_sig("lite"),
                    fsig(DIST / FILES["full"]["glb"]),
                    fsig(meta_path),
                    code_sig("checks.holds"),
                ),
                ("checks.holds",),
                (DIST / FILES["full"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "stance",
            lambda: _run_stance("full"),
            lambda: (
                disk_cache.key(
                    "stance",
                    "full",
                    rel_sig("full"),
                    fsig(DIST / FILES["full"]["glb"]),
                    fsig(meta_path),
                    code_sig("checks.holds"),
                ),
                ("checks.holds",),
                (DIST / FILES["full"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "balance",
            _run_balance,
            lambda: (
                disk_cache.key(
                    "balance",
                    rel_sig("full"),
                    rel_sig("lite"),
                    fsig(DIST / FILES["full"]["glb"]),
                    fsig(meta_path),
                    code_sig("balance"),
                ),
                ("balance",),
                (DIST / FILES["full"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "left/right symmetry",
            lambda: check_symmetry(get_release().full, get_listed()),
            lambda: (
                disk_cache.key(
                    "sym", "full", rel_sig("full"), fsig(meta_path), fsig(structures_yaml), code_sig("checks.body")
                ),
                ("checks.body",),
                (meta_path, structures_yaml),
            ),
            False,
        ),
        (
            "see-through",
            lambda: see_through("full"),
            lambda: (
                disk_cache.key(
                    "seethrough",
                    "full",
                    rel_sig("full"),
                    rel_sig("clips"),
                    rel_sig("motion"),
                    fsig(limits_yaml),
                    code_sig("checks.surface", "rays"),
                ),
                ("checks.surface", "rays"),
                (limits_yaml,),
            ),
            False,
        ),
        (
            "cells and patches seen",
            lambda: seen("full"),
            lambda: (
                disk_cache.key(
                    "seen",
                    "full",
                    rel_sig("full"),
                    rel_sig("clips"),
                    rel_sig("motion"),
                    fsig(body_npz),
                    fsig(shots_path),
                    fsig(meta_path),
                    fsig(patches_yaml),
                    fsig(limits_yaml),
                    code_sig("checks.surface", "rays", "patches"),
                ),
                ("checks.surface", "rays", "patches"),
                (body_npz, shots_path, meta_path, patches_yaml, limits_yaml),
            ),
            False,
        ),
        (
            "colours read clean",
            lambda: clean("full"),
            lambda: (
                disk_cache.key(
                    "clean",
                    "full",
                    rel_sig("full"),
                    rel_sig("lite"),
                    rel_sig("clips"),
                    rel_sig("motion"),
                    fsig(body_npz),
                    fsig(shots_path),
                    fsig(meta_path),
                    fsig(usage_yaml),
                    fsig(patches_yaml),
                    fsig(limits_yaml),
                    code_sig("checks.colour", "checks.lengths", "rays", "patches"),
                ),
                ("checks.colour", "checks.lengths", "rays", "patches"),
                (body_npz, shots_path, meta_path, usage_yaml, patches_yaml, limits_yaml),
            ),
            False,
        ),
        (
            "outlines smooth",
            lambda: check_outlines(get_release().full, "full", lattice()),
            lambda: (
                disk_cache.key(
                    "outlines",
                    "full",
                    rel_sig("full"),
                    fsig(body_npz),
                    fsig(patches_yaml),
                    code_sig("checks.colour", "patches"),
                ),
                ("checks.colour", "patches"),
                (body_npz, patches_yaml),
            ),
            False,
        ),
        (
            "glTF validator, lite",
            lambda: check_gltf_validator("lite"),
            lambda: (
                disk_cache.key(
                    "gltf_val", "lite", fsig(DIST / FILES["lite"]["glb"]), fsig(validate_mjs), code_sig("checks.files")
                ),
                ("checks.files",),
                (DIST / FILES["lite"]["glb"], validate_mjs),
            ),
            False,
        ),
        (
            "GLB structure, lite",
            lambda: check_glb_structure("lite"),
            lambda: (
                disk_cache.key(
                    "glb_struct", "lite", fsig(DIST / FILES["lite"]["glb"]), fsig(meta_path), code_sig("checks.files")
                ),
                ("checks.files",),
                (DIST / FILES["lite"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "budgets, lite",
            lambda: check_budgets("lite"),
            lambda: (
                disk_cache.key(
                    "budgets",
                    "lite",
                    fsig(meta_path),
                    [fsig(DIST / p) for p in FILES["lite"].values()],
                    code_sig("checks.files"),
                ),
                ("checks.files",),
                (meta_path, *(DIST / p for p in FILES["lite"].values())),
            ),
            False,
        ),
        (
            "usdchecker --arkit, lite",
            lambda: check_usd_checker("lite"),
            lambda: (
                disk_cache.key(
                    "usdchecker",
                    "lite",
                    shutil.which("usdchecker"),
                    [fsig(DIST / p) for k, p in FILES["lite"].items() if k.startswith("usdz")],
                    code_sig("checks.files"),
                ),
                ("checks.files",),
                tuple(DIST / p for k, p in FILES["lite"].items() if k.startswith("usdz")),
            ),
            False,
        ),
        (
            "OpenUSD skinning, lite",
            lambda: check_usd_skinning("lite"),
            lambda: (
                disk_cache.key(
                    "usd_skin",
                    "lite",
                    fsig(DIST / FILES["lite"]["usdz"]),
                    fsig(meta_path),
                    fsig(BUILD / "verify" / "reference-lite.json"),
                    code_sig("checks.files", include_lock=True),
                ),
                ("checks.files",),
                (DIST / FILES["lite"]["usdz"], meta_path, BUILD / "verify" / "reference-lite.json"),
            ),
            False,
        ),
        (
            "lite USDZ without the timeline",
            check_usd_without_timeline,
            lambda: (
                disk_cache.key(
                    "usd_bare",
                    fsig(meta_path),
                    fsig(DIST / FILES["lite"]["usdz"]),
                    fsig(DIST / FILES["lite"]["usdzNoClips"]),
                    code_sig("checks.files", include_lock=True),
                ),
                ("checks.files",),
                (meta_path, DIST / FILES["lite"]["usdz"], DIST / FILES["lite"]["usdzNoClips"]),
            ),
            False,
        ),
        (
            "Blender import skinning, lite",
            lambda: blender_import("lite"),
            lambda: (
                disk_cache.key(
                    "blender_imp",
                    "lite",
                    blender,
                    fsig(DIST / FILES["lite"]["glb"]),
                    fsig(BUILD / "verify" / "reference-lite.json"),
                    code_sig("checks.files", "blender_ops", include_lock=True),
                ),
                ("checks.files", "blender_ops"),
                (DIST / FILES["lite"]["glb"], BUILD / "verify" / "reference-lite.json"),
            ),
            False,
        ),
        (
            "deformation, lite",
            lambda: check_deformation(get_release().lite, get_release().clips, get_motion(), LITE_LIMITS, memo, "lite"),
            lambda: (
                disk_cache.key(
                    "deform", "lite", rel_sig("lite"), rel_sig("clips"), rel_sig("motion"), code_sig("checks.body")
                ),
                ("checks.body",),
                (),
            ),
            False,
        ),
        (
            "limits hold, lite",
            lambda: check_limits(get_release().lite, get_motion(), LITE_JOINT_LIMITS),
            lambda: (
                disk_cache.key(
                    "limits", "lite", rel_sig("lite"), rel_sig("motion"), fsig(limits_yaml), code_sig("checks.body")
                ),
                ("checks.body",),
                (limits_yaml,),
            ),
            False,
        ),
        (
            "anchors and props, lite",
            lambda: check_anchors(
                get_release().full,
                *get_written("lite"),
                get_release().lite,
                closed=get_release().lite,
                memo=memo,
                body=get_surface("lite"),
                enclosing=get_surface("lite"),
            ),
            lambda: (
                disk_cache.key(
                    "anchors",
                    "lite",
                    rel_sig("full"),
                    rel_sig("lite"),
                    fsig(DIST / FILES["lite"]["glb"]),
                    fsig(meta_path),
                    code_sig("checks.holds"),
                ),
                ("checks.holds",),
                (DIST / FILES["lite"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "grip on a bar, lite",
            lambda: _run_grip("lite"),
            lambda: (
                disk_cache.key(
                    "grip",
                    "lite",
                    rel_sig("full"),
                    fsig(DIST / FILES["lite"]["glb"]),
                    fsig(meta_path),
                    code_sig("checks.holds"),
                ),
                ("checks.holds",),
                (DIST / FILES["lite"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "stance, lite",
            lambda: _run_stance("lite"),
            lambda: (
                disk_cache.key(
                    "stance",
                    "lite",
                    rel_sig("full"),
                    rel_sig("lite"),
                    fsig(DIST / FILES["lite"]["glb"]),
                    fsig(meta_path),
                    code_sig("checks.holds"),
                ),
                ("checks.holds",),
                (DIST / FILES["lite"]["glb"], meta_path),
            ),
            False,
        ),
        (
            "left/right symmetry, lite",
            lambda: check_symmetry(get_release().lite, get_listed()),
            lambda: (
                disk_cache.key(
                    "sym", "lite", rel_sig("lite"), fsig(meta_path), fsig(structures_yaml), code_sig("checks.body")
                ),
                ("checks.body",),
                (meta_path, structures_yaml),
            ),
            False,
        ),
        (
            "closed 2-manifold, lite",
            lambda: check_closed(get_release().lite),
            lambda: (
                disk_cache.key("closed", "lite", rel_sig("lite"), code_sig("checks.surface")),
                ("checks.surface",),
                (),
            ),
            False,
        ),
        (
            "see-through, lite",
            lambda: see_through("lite"),
            lambda: (
                disk_cache.key(
                    "seethrough",
                    "lite",
                    rel_sig("lite"),
                    rel_sig("clips"),
                    rel_sig("motion"),
                    fsig(limits_yaml),
                    code_sig("checks.surface", "rays"),
                ),
                ("checks.surface", "rays"),
                (limits_yaml,),
            ),
            False,
        ),
        (
            "cells and patches seen, lite",
            lambda: seen("lite"),
            lambda: (
                disk_cache.key(
                    "seen",
                    "lite",
                    rel_sig("lite"),
                    rel_sig("clips"),
                    rel_sig("motion"),
                    fsig(body_npz),
                    fsig(shots_path),
                    fsig(meta_path),
                    fsig(patches_yaml),
                    fsig(limits_yaml),
                    code_sig("checks.surface", "rays", "patches"),
                ),
                ("checks.surface", "rays", "patches"),
                (body_npz, shots_path, meta_path, patches_yaml, limits_yaml),
            ),
            False,
        ),
        (
            "colours read clean, lite",
            lambda: clean("lite"),
            lambda: (
                disk_cache.key(
                    "clean",
                    "lite",
                    rel_sig("full"),
                    rel_sig("lite"),
                    rel_sig("clips"),
                    rel_sig("motion"),
                    fsig(body_npz),
                    fsig(shots_path),
                    fsig(meta_path),
                    fsig(usage_yaml),
                    fsig(patches_yaml),
                    fsig(limits_yaml),
                    code_sig("checks.colour", "checks.lengths", "rays", "patches"),
                ),
                ("checks.colour", "checks.lengths", "rays", "patches"),
                (body_npz, shots_path, meta_path, usage_yaml, patches_yaml, limits_yaml),
            ),
            False,
        ),
        (
            "outlines smooth, lite",
            lambda: check_outlines(get_release().lite, "lite", lattice()),
            lambda: (
                disk_cache.key(
                    "outlines",
                    "lite",
                    rel_sig("lite"),
                    fsig(body_npz),
                    fsig(patches_yaml),
                    code_sig("checks.colour", "patches"),
                ),
                ("checks.colour", "patches"),
                (body_npz, patches_yaml),
            ),
            False,
        ),
        (
            "lite follows the full",
            lambda: check_follows(get_release().full, get_release().lite, get_release().clips, get_motion(), memo),
            lambda: (
                disk_cache.key(
                    "follows",
                    rel_sig("full"),
                    rel_sig("lite"),
                    rel_sig("clips"),
                    rel_sig("motion"),
                    code_sig("checks.surface"),
                ),
                ("checks.surface",),
                (),
            ),
            False,
        ),
        (
            "stretch",
            lambda: check_stretch(get_release().rigged, get_release().clips, get_motion(), log),
            lambda: (
                disk_cache.key(
                    "stretch",
                    rel_sig("rigged"),
                    rel_sig("clips"),
                    rel_sig("motion"),
                    fsig(meta_path),
                    fsig(limits_yaml),
                    code_sig("checks.lengths"),
                ),
                ("checks.lengths",),
                (meta_path, limits_yaml),
            ),
            False,
        ),
        (
            "highlights visible",
            check_highlights,
            lambda: (
                disk_cache.key("highlights", fsig(shots_path), render_sigs(), code_sig("checks.colour", "contact")),
                ("checks.colour", "contact"),
                (shots_path,),
            ),
            True,
        ),
        (
            "roles visible",
            lambda: check_roles(get_release(), get_motion(), get_listed()),
            lambda: (
                disk_cache.key(
                    "roles",
                    rel_sig("full"),
                    rel_sig("lite"),
                    rel_sig("clips"),
                    rel_sig("motion"),
                    fsig(shots_path),
                    fsig(meta_path),
                    render_sigs(),
                    code_sig("checks.colour", "contact", "rays"),
                ),
                ("checks.colour", "contact", "rays"),
                (shots_path, meta_path),
            ),
            True,
        ),
        (
            "three.js skinning",
            lambda: web("web-skin-check.json"),
            lambda: (
                disk_cache.key("web", "full", fsig(BUILD / "verify" / "web-skin-check.json"), code_sig("checks.files")),
                ("checks.files",),
                (BUILD / "verify" / "web-skin-check.json",),
            ),
            True,
        ),
        (
            "three.js skinning, meshopt",
            lambda: web("web-skin-check-meshopt.json"),
            lambda: (
                disk_cache.key(
                    "web", "meshopt", fsig(BUILD / "verify" / "web-skin-check-meshopt.json"), code_sig("checks.files")
                ),
                ("checks.files",),
                (BUILD / "verify" / "web-skin-check-meshopt.json",),
            ),
            True,
        ),
        (
            "three.js skinning, lite",
            lambda: web("web-skin-check-lite.json"),
            lambda: (
                disk_cache.key(
                    "web", "lite", fsig(BUILD / "verify" / "web-skin-check-lite.json"), code_sig("checks.files")
                ),
                ("checks.files",),
                (BUILD / "verify" / "web-skin-check-lite.json",),
            ),
            True,
        ),
        (
            "three.js skinning, lite meshopt",
            lambda: web("web-skin-check-lite-meshopt.json"),
            lambda: (
                disk_cache.key(
                    "web",
                    "lite_meshopt",
                    fsig(BUILD / "verify" / "web-skin-check-lite-meshopt.json"),
                    code_sig("checks.files"),
                ),
                ("checks.files",),
                (BUILD / "verify" / "web-skin-check-lite-meshopt.json",),
            ),
            True,
        ),
        (
            "RealityKit",
            lambda: realitykit("realitykit"),
            lambda: (
                disk_cache.key(
                    "rk", "full", fsig(BUILD / "verify" / "realitykit" / "rkcheck.json"), code_sig("checks.files")
                ),
                ("checks.files",),
                (BUILD / "verify" / "realitykit" / "rkcheck.json",),
            ),
            True,
        ),
        (
            "RealityKit, lite",
            lambda: realitykit("realitykit-lite"),
            lambda: (
                disk_cache.key(
                    "rk", "lite", fsig(BUILD / "verify" / "realitykit-lite" / "rkcheck.json"), code_sig("checks.files")
                ),
                ("checks.files",),
                (BUILD / "verify" / "realitykit-lite" / "rkcheck.json",),
            ),
            True,
        ),
    ]

    selected = _filter_checks(checks, only)
    cache_dir = BUILD / "stages" / "checks"

    def _read_cached(name, key):
        if not disk_cache.enabled:
            return None
        path = cache_dir / f"{_slug(name)}.json"
        with trace.aside():
            if not path.exists():
                return None
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if saved.get("key") == key and saved.get("ok") is True:
                return True, saved["detail"]
        return None

    def _write_cached(name, key, detail):
        path = cache_dir / f"{_slug(name)}.json"
        with trace.aside():
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".tmp.{os.getpid()}.{path.name}")
            tmp.write_text(json.dumps({"name": name, "key": key, "ok": True, "detail": detail}), encoding="utf-8")
            os.replace(tmp, path)

    if list_checks:
        summary = []
        for name, _, key_fn, _ in selected:
            try:
                key, _, _ = key_fn()
                hit = _read_cached(name, key) is not None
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
        hit = _read_cached(name, key)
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
                _write_cached(name, key, detail)
            log(f"{'PASS' if ok else 'SKIP' if ok is None else 'FAIL'}  {name:31s} {detail}")
        results.append({"name": name, "ok": ok, "detail": detail})
        failed += ok is False

    if cached_hits:
        log(f"per-check cache: {cached_hits}/{len(selected)} checks reused")

    if not only:
        (BUILD / "verify").mkdir(parents=True, exist_ok=True)
        with open(BUILD / "verify" / "report.json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(results, f, indent=1)
        if measure_record:
            from . import record  # every value of every example, for the record (DESIGN §36)

            rec_key = disk_cache.key(
                "record",
                rel_sig("rigged"),
                rel_sig("full"),
                rel_sig("lite"),
                rel_sig("clips"),
                rel_sig("motion"),
                fsig(DIST / FILES["full"]["glb"]),
                fsig(DIST / FILES["lite"]["glb"]),
                fsig(meta_path),
                fsig(limits_yaml),
                code_sig(
                    "record", "checks.body", "checks.holds", "checks.lengths", "checks.surface", "balance", "rays"
                ),
            )
            rec_stamp = cache_dir / "_record.key"
            with trace.aside():
                rec_hit = disk_cache.valid(rec_stamp, rec_key, record.VALUES)
            if rec_hit:
                with trace.aside():
                    count = len(json.loads(record.VALUES.read_text(encoding="utf-8"))["examples"])
                    mods = disk_cache.sources("record")
                trace.used_code(*mods)
                trace.read(
                    record.VALUES, DIST / FILES["full"]["glb"], DIST / FILES["lite"]["glb"], meta_path, limits_yaml
                )
                log(f"values of {count} examples on both models in {record.VALUES.relative_to(BUILD.parent)} [cached]")
            else:
                written_cache = {v: get_written(v) for v in ("full", "lite")}
                surf_cache = {v: get_surface(v) for v in ("full", "lite")}
                values = timing.timed(
                    "record",
                    record.measure,
                    get_release(),
                    get_motion(),
                    rays_from_outside()[0],
                    log,
                    memo,
                    written_cache,
                    surf_cache,
                )
                record.write(values)
                with trace.aside():
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    rec_stamp.write_text(rec_key)
                log(f"values of {len(values)} examples on both models in {record.VALUES.relative_to(BUILD.parent)}")
    if failed:
        raise SystemExit(f"{failed} check(s) failed")
    return results
