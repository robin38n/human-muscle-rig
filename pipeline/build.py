"""Build the release files into dist/."""

import hashlib
import shutil
import subprocess

import numpy as np

from . import anchors, export_glb, export_usd, fixtures, metadata, model, pose, props, stretch
from .paths import DIST, ROOT

NAME = "human-muscle-rig"
COPYRIGHT = "© 2026 Robin Neubauer"
ATTRIBUTION = (
    "human-muscle-rig © 2026 Robin Neubauer, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). "
    "Adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 "
    "International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/)."
)


def info():
    return {
        "name": NAME,
        "version": (ROOT / "VERSION").read_text().strip(),
        "license": "CC-BY-4.0",
        "copyright": COPYRIGHT,
        "attribution": ATTRIBUTION,
        "files": {
            "glb": f"{NAME}.glb",
            "glbMeshopt": f"{NAME}.meshopt.glb",
            "usdz": f"{NAME}.usdz",
            "palette": "palette.png",
            "notice": "NOTICE.md",
        },
    }


def sample_clips(m, motion):
    clips = []
    for name, spec in motion.clips.items():
        times, rotations, lift = motion.sample(name)
        setup, holds = anchors.clip_holds(motion, name)
        rotations, root = anchors.place_clip(m, motion, name, rotations, lift)
        clips.append(
            {
                "name": name,
                "times": times,
                "rotations": rotations,
                "loop": spec.get("loop", False),
                "root_translation": root,
                "check_at": spec.get("check_at"),
                "setup": setup,
                "holds": holds,
            }
        )
    return clips


def compress(source, target):
    """Quantised, meshopt-compressed copy of the GLB for web and Android (glTF-Transform, pinned in package.json)."""
    tool = ROOT / "node_modules" / ".bin" / "gltf-transform"
    if not tool.exists():
        raise RuntimeError("glTF-Transform is missing: run `pnpm install` first")
    # 16-bit weights and texture coordinates: 8-bit weights alone move vertices by up to 0.4 mm in a deep bend
    options = ["--quantize-weight", "16", "--quantize-texcoord", "16"]
    subprocess.run([str(tool), "meshopt", str(source), str(target), *options], check=True, capture_output=True)


def write_clip_files(m, clips, meta):
    """One small USDZ per clip: the skeleton, the clip from time 0 and a single triangle.

    RealityKit plays the animation of such a file on the main figure (the skeletons are identical),
    so an app can ship or download clips separately. The triangle only exists because RealityKit
    needs a mesh to bind the skeleton to.
    """
    first = next(iter(m.layers.values()))
    stub = model.Layer(
        first.name,
        first.V[:3],
        first.N[:3],
        first.UV[:3],
        first.joints[:3],
        first.weights[:3],
        np.array([[0, 1, 2]], np.uint32),
        first.cell[:3],
        first.occlusion[:3],
    )
    carrier = model.Model(m.skeleton, {first.name: stub}, [])
    (DIST / "clips").mkdir(exist_ok=True)
    for clip in clips:
        export_usd.write(str(DIST / clip_file(clip["name"])), carrier, [clip], meta, rest_frame=False)


def write_setup_files(motion, meta):
    """A GLB and a USDZ of the props of every setup: static meshes in the figure's world, in the prop colour."""
    (DIST / "setups").mkdir(exist_ok=True)
    color = props.color()
    for name, setup in motion.setups.items():
        meshes = props.static_meshes(setup)
        files = props.files(name)
        export_glb.write_static(DIST / files["glb"], name, meshes, color, meta)
        export_usd.write_static(str(DIST / files["usdz"]), name, meshes, color, meta)


def clip_file(name):
    return f"clips/{name}.usdz"


def run(log=print):
    m = model.build(log)
    motion = pose.Motion.of(m)
    clips = sample_clips(m, motion)
    meta = info()
    DIST.mkdir(exist_ok=True)
    glb_bytes = export_glb.write(DIST / meta["files"]["glb"], m, clips, meta)
    usdz_bytes, starts = export_usd.write(str(DIST / meta["files"]["usdz"]), m, clips, meta)
    compress(DIST / meta["files"]["glb"], DIST / meta["files"]["glbMeshopt"])
    write_clip_files(m, clips, meta)
    write_setup_files(motion, meta)
    (DIST / meta["files"]["palette"]).write_bytes(export_glb.palette_png(model.palette_image()))
    attached = stretch.describe(m.skeleton, stretch.attachments(m))
    data = metadata.build(m, clips, starts, meta, motion, attached)
    metadata.write(DIST / f"{NAME}.json", data)
    shutil.copy(ROOT / "NOTICE.md", DIST / "NOTICE.md")
    names = sorted(str(p.relative_to(DIST)) for p in DIST.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    sums = [f"{hashlib.sha256((DIST / n).read_bytes()).hexdigest()}  {n}" for n in names]
    (DIST / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    log(f"{m.triangles} triangles, {len(m.skeleton.names)} joints, {len(m.instances)} structures, {len(clips)} clips")
    small = (DIST / meta["files"]["glbMeshopt"]).stat().st_size
    log(f"glb {glb_bytes / 1e6:.2f} MB, meshopt glb {small / 1e6:.2f} MB, usdz {usdz_bytes / 1e6:.2f} MB")
    out = fixtures.write(m, clips)
    stretch.write_fixture(out / "stretch.json", m.skeleton, stretch.listed(m.skeleton, data["structures"]), motion)
    fixtures.write_holds(out / "holds.json", m, motion, clips)
    return m
