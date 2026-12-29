import os
from pathlib import Path

PROJECT = "human-muscle-rig"
BODIES = ("male", "female")
BODY = os.environ.get("PIPELINE_BODY") or BODIES[0]
if BODY not in BODIES:
    raise SystemExit(f"PIPELINE_BODY is {BODY!r}: one of {', '.join(BODIES)}")
CARRIED = BODY != BODIES[0]

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
CATALOG = ROOT / "catalog"
RIG = ROOT / "rig"


def build_of(body):
    return ROOT / "build" if body == BODIES[0] else ROOT / "build" / body


def dist_of(body):
    return ROOT / "unreleased" / ("dist" if body == BODIES[0] else f"dist-{body}")


BUILD = build_of(BODY)
DIST = dist_of(BODY)
NAME = f"{PROJECT}.{BODY}" if CARRIED else PROJECT


def lite_files(name):
    return {
        "glb": f"{name}.lite.glb",
        "glbMeshopt": f"{name}.lite.meshopt.glb",
        "usdz": f"{name}.lite.usdz",
        "usdzNoClips": f"{name}.lite.noclips.usdz",
    }


def face_files(name):
    return {"glb": f"{name}.face.glb", "glbMeshopt": f"{name}.face.meshopt.glb", "usdz": f"{name}.face.usdz"}


def complete_files(name):
    return {
        "glb": f"{name}.complete.glb",
        "glbMeshopt": f"{name}.complete.meshopt.glb",
        "usdz": f"{name}.complete.usdz",
    }
