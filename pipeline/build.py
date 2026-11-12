"""Build the release files into dist/."""

import hashlib
import shutil

from . import export_glb, export_usd, fixtures, metadata, model, pose
from .paths import DIST, ROOT

NAME = "human-muscle-rig"
COPYRIGHT = "© 2026 Robin Neubauer"
ATTRIBUTION = (
    "human-muscle-rig © 2026 Robin Neubauer, licensed under CC BY 4.0. Adapted from BodyParts3D, "
    "© The Database Center for Life Science licensed under CC Attribution 4.0 International."
)


def info():
    return {
        "name": NAME,
        "version": (ROOT / "VERSION").read_text().strip(),
        "license": "CC-BY-4.0",
        "copyright": COPYRIGHT,
        "attribution": ATTRIBUTION,
        "files": {"glb": f"{NAME}.glb", "usdz": f"{NAME}.usdz", "palette": "palette.png", "notice": "NOTICE.md"},
    }


def sample_clips(m, motion):
    clips = []
    for name, spec in motion.clips.items():
        times, rotations, ground = motion.sample(name)
        clips.append(
            {
                "name": name,
                "times": times,
                "rotations": rotations,
                "ground": ground,
                "loop": spec.get("loop", False),
                "root_translation": pose.ground_offset(m.skeleton, m.layers, ground),
            }
        )
    return clips


def run(log=print):
    m = model.build(log)
    motion = pose.Motion(m.skeleton)
    clips = sample_clips(m, motion)
    meta = info()
    DIST.mkdir(exist_ok=True)
    glb_bytes = export_glb.write(DIST / meta["files"]["glb"], m, clips, meta)
    usdz_bytes, starts = export_usd.write(str(DIST / meta["files"]["usdz"]), m, clips, meta)
    (DIST / meta["files"]["palette"]).write_bytes(export_glb.palette_png(model.palette_image()))
    metadata.write(DIST / f"{NAME}.json", metadata.build(m, clips, starts, meta, motion))
    shutil.copy(ROOT / "NOTICE.md", DIST / "NOTICE.md")
    names = sorted(p.name for p in DIST.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    sums = [f"{hashlib.sha256((DIST / n).read_bytes()).hexdigest()}  {n}" for n in names]
    (DIST / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    log(f"{m.triangles} triangles, {len(m.skeleton.names)} joints, {len(m.instances)} structures, {len(clips)} clips")
    log(f"glb {glb_bytes / 1e6:.2f} MB, usdz {usdz_bytes / 1e6:.2f} MB")
    fixtures.write(m, clips)
    return m
