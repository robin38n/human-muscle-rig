"""Checks on the built files in dist/. Each check returns (ok, detail); `run` prints a table and fails loudly.

The skinning checks hold independent implementations (OpenUSD's UsdSkel, Blender's glTF importer,
three.js, RealityKit) to the reference positions in build/verify/reference.json. Most checks run on both
models, the full one and the lighter one (`variant` "full" or "lite", DESIGN §13.7).

The checks live in checks/, a module per area. The names other code reads as verify.X (tests, bake, space, lite, an
outside build) stay importable from here, hence the noqa.
"""

import json

from . import pose, rays
from .build import NAME  # noqa: F401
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
from .paths import BUILD


def run(release=None, log=print, blender=True, rendered=None):
    """Every check, on both models where it applies (DESIGN §13.7); `release` is build.Release; `rendered`, when
    given, runs before the first check that reads the renders and the reports of the tools outside Python."""
    from functools import cache

    from . import balance, build, patches, timing

    release = release or timing.timed("models", build.models, lambda *_: None)
    rigged, full, light, clips = release.rigged, release.full, release.lite, release.clips
    motion = pose.Motion.of(rigged)
    listed = _metadata().get("patches", ())

    @cache
    def lattice():
        return patches.Lattice.load()

    @cache
    def rays_from_outside():
        kinds = see_through_frames(release, motion)
        frames = {name: q for group in kinds.values() for name, q in group.items()}
        counts, seen, fronts = rays.measured({"full": full, "lite": light}, frames, log)
        return counts, {kind: list(group) for kind, group in kinds.items()}, seen, fronts, frames

    def see_through(variant):
        counts, kinds, _, _, frames = rays_from_outside()
        shown = {"full": full, "lite": light}[variant]
        return check_see_through(counts[variant], kinds, variant, lambda name: see_through_place(shown, frames[name]))

    def seen(variant):
        return check_seen(release, variant, motion, lattice(), rays_from_outside()[2][variant])

    memo = {}  # what the checks measure on each frame; the record of the examples reads it too

    @cache
    def colourings():
        return clean_colourings(release, motion, log)

    def clean(variant):
        regions = patches.Regions(release.model(variant), variant, lattice())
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

    # deformation, contacts, limbs and limits on the rigged model: the patches change cells, not the surface
    checks = [
        ("glTF validator", check_gltf_validator),
        ("GLB structure", check_glb_structure),
        ("budgets", check_budgets),
        ("usdchecker --arkit", check_usd_checker),
        ("OpenUSD skinning", check_usd_skinning),
        ("setup files", check_setup_files),
        ("Blender import skinning", lambda: blender_import("full")),
        ("deformation", lambda: check_deformation(rigged, clips, motion, memo=memo)),
        ("structures stay apart", lambda: check_contacts(rigged, clips, motion, memo)),
        ("limbs out of the trunk", lambda: check_limbs(rigged, clips, motion, memo)),
        ("limits hold", lambda: check_limits(rigged, motion, trunk=True)),
        ("anchors and props", lambda: check_anchors(full, *written(full), closed=light, memo=memo)),
        ("grip on a bar", lambda: check_grip(full, *written(full))),
        ("bands", lambda: check_bands(full, *written(full), light)),
        ("stance", lambda: check_stance(full)),
        ("balance", lambda: balance.check(full, *written(full), light)),
        ("left/right symmetry", lambda: check_symmetry(full, listed)),
        ("see-through", lambda: see_through("full")),
        ("cells and patches seen", lambda: seen("full")),
        ("colours read clean", lambda: clean("full")),
        ("outlines smooth", lambda: check_outlines(full, "full", lattice())),
        ("glTF validator, lite", lambda: check_gltf_validator("lite")),
        ("GLB structure, lite", lambda: check_glb_structure("lite")),
        ("budgets, lite", lambda: check_budgets("lite")),
        ("usdchecker --arkit, lite", lambda: check_usd_checker("lite")),
        ("OpenUSD skinning, lite", lambda: check_usd_skinning("lite")),
        ("lite USDZ without the timeline", check_usd_without_timeline),
        ("Blender import skinning, lite", lambda: blender_import("lite")),
        ("deformation, lite", lambda: check_deformation(light, clips, motion, LITE_LIMITS, memo, "lite")),
        ("limits hold, lite", lambda: check_limits(light, motion, LITE_JOINT_LIMITS)),
        (
            "anchors and props, lite",
            lambda: check_anchors(full, *written(full, "lite"), light, closed=light, memo=memo),
        ),
        ("grip on a bar, lite", lambda: check_grip(full, *written(full, "lite"))),
        ("stance, lite", lambda: check_stance(full, "lite", light)),
        ("left/right symmetry, lite", lambda: check_symmetry(light, listed)),
        ("closed 2-manifold, lite", lambda: check_closed(light)),
        ("see-through, lite", lambda: see_through("lite")),
        ("cells and patches seen, lite", lambda: seen("lite")),
        ("colours read clean, lite", lambda: clean("lite")),
        ("outlines smooth, lite", lambda: check_outlines(light, "lite", lattice())),
        ("lite follows the full", lambda: check_follows(full, light, clips, motion, memo)),
        ("stretch", lambda: check_stretch(rigged, clips, motion, log)),
        ("highlights visible", check_highlights),
        ("roles visible", lambda: check_roles(release, motion, listed)),
        ("three.js skinning", lambda: web("web-skin-check.json")),
        ("three.js skinning, meshopt", lambda: web("web-skin-check-meshopt.json")),
        ("three.js skinning, lite", lambda: web("web-skin-check-lite.json")),
        ("three.js skinning, lite meshopt", lambda: web("web-skin-check-lite-meshopt.json")),
        ("RealityKit", lambda: realitykit("realitykit")),
        ("RealityKit, lite", lambda: realitykit("realitykit-lite")),
    ]
    results, failed = [], 0
    assert not rendered or "highlights visible" in dict(checks)  # the wait below hangs on this name
    for name, check in checks:
        if name == "highlights visible" and rendered:
            rendered()
        ok, detail = timing.timed(f"check: {name}", check)
        results.append({"name": name, "ok": ok, "detail": detail})
        failed += ok is False
        log(f"{'PASS' if ok else 'SKIP' if ok is None else 'FAIL'}  {name:31s} {detail}")
    (BUILD / "verify").mkdir(parents=True, exist_ok=True)
    json.dump(results, open(BUILD / "verify" / "report.json", "w"), indent=1)
    from . import record  # every value of every example, for the record (DESIGN §36)

    values = timing.timed("record", record.measure, release, motion, rays_from_outside()[0], log, memo)
    record.write(values)
    log(f"values of {len(values)} examples on both models in {record.VALUES.relative_to(BUILD.parent)}")
    if failed:
        raise SystemExit(f"{failed} check(s) failed")
    return results
