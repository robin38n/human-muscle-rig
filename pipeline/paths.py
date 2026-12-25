import os
from pathlib import Path

PROJECT = "human-muscle-rig"
BODIES = ("male", "female")
# The body this process works on: `--body`, which sets PIPELINE_BODY for the processes a run starts as well. Each body
# has its own folders and file names (ADR 43): no kept result and no file of one can stand for the other's, though
# a record of what a result used (trace.py) does not see the environment.
BODY = os.environ.get("PIPELINE_BODY") or BODIES[0]
if BODY not in BODIES:
    raise SystemExit(f"PIPELINE_BODY is {BODY!r}: one of {', '.join(BODIES)}")
CARRIED = BODY != BODIES[0]  # whether it is the male one, BodyParts3D's own, carried to another shape (shape.py)

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
CATALOG = ROOT / "catalog"
RIG = ROOT / "rig"


def build_of(body):
    """The folder a body is built in."""
    return ROOT / "build" if body == BODIES[0] else ROOT / "build" / body


def dist_of(body):
    """The folder a body's release files are built in. The folders of the same names at the top hold the last release,
    which apps pin by its checksums: a build never writes there, a release moves what it verified there (ADR 4.4)."""
    return ROOT / "unreleased" / ("dist" if body == BODIES[0] else f"dist-{body}")


BUILD = build_of(BODY)
DIST = dist_of(BODY)
NAME = f"{PROJECT}.{BODY}" if CARRIED else PROJECT  # what every file of its release is named by


def lite_files(name):
    """The lighter model's files, beside the full ones: `usdzNoClips` is the USDZ without the examples' timeline."""
    return {
        "glb": f"{name}.lite.glb",
        "glbMeshopt": f"{name}.lite.meshopt.glb",
        "usdz": f"{name}.lite.usdz",
        "usdzNoClips": f"{name}.lite.noclips.usdz",
    }


def face_files(name):
    """The files of what makes the face beneath the skin (pack.py)."""
    return {"glb": f"{name}.face.glb", "glbMeshopt": f"{name}.face.meshopt.glb", "usdz": f"{name}.face.usdz"}


def cover_files(name):
    """The files of the skin with its hair and the fat beneath it (cover.py)."""
    return {"glb": f"{name}.cover.glb", "glbMeshopt": f"{name}.cover.meshopt.glb", "usdz": f"{name}.cover.usdz"}


def complete_files(name):
    """The files with all of it: the figure, its face and what covers both."""
    return {"glb": f"{name}.complete.glb", "usdz": f"{name}.complete.usdz"}
