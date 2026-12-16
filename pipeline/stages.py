"""Stages of `pipeline all` taken as they are while nothing they read has changed.

A stage's key is the hash of every file it reads (the pipeline's code, rig/, catalog/, schema/, the locks of the
Python and Node dependencies, the stamps of the stored models, and what the stages before it wrote); its stamp in
build/stages/ holds the key and the hashes of the files it wrote. While both match the files as they are, the stage
is not run again. `--fresh` runs every stage.
"""

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

from . import cache
from .paths import BUILD, DIST, NAME, ROOT

STAMPS = BUILD / "stages"
# what every build writes anew: when it was built and from which commit, and the sums that list that file
REWRITTEN = (DIST / f"{NAME}.build.json", DIST / f"{NAME}.SHA256SUMS")
CODE = ("pipeline", "rig", "catalog", "schema", "NOTICE.md", "VERSION", "uv.lock", "pnpm-lock.yaml", "package.json")
MODELS = ("build/geometry.key", "build/model.key", "build/lite.key")
FIXTURES = ("shots", "reference", "reference-lite", "stretch", "holds", "motion", "baked")  # build/verify/*.json
VIEWER = ("viewer/src", "viewer/index.html", "viewer/vite.config.ts", "viewer/package.json", "viewer/tsconfig.json")


def files(*roots):
    """Every file under these paths (relative to the repository), sorted; Python's caches and hidden files left out."""
    out = []
    for root in map(ROOT.joinpath, roots):
        found = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []
        out += [p for p in found if "__pycache__" not in p.parts and not p.name.startswith(".")]
    return out


def _name(path):
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def hashes(paths):
    """{path relative to the repository: sha256} of the files."""
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def built():
    """What the build writes: the release files but the two it writes anew every time, and its fixtures."""
    return [p for p in files("dist") if p not in REWRITTEN] + [BUILD / "verify" / f"{n}.json" for n in FIXTURES]


def drawn():
    return files("build/renders/blender")


def outside():
    """What the checks outside Python write: the viewer's shots and skin checks, RealityKit's renders and reports."""
    verify = BUILD / "verify"
    return (
        files("build/renders/web")
        + sorted(verify.glob("web-skin-check*.json"))
        + files("build/verify/realitykit", "build/verify/realitykit-lite")
    )


def checked():
    return [BUILD / "verify" / "report.json", BUILD / "verify" / "values.json", *files("build/renders/contact")]


def _tool_versions():
    """The runtimes the checks outside Python run on: Node and the operating system (RealityKit comes with it)."""
    try:
        node = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
    except OSError:
        node = None
    return [node, platform.platform(), platform.mac_ver()[0]]


class Stage:
    """A stage's key from `inputs` (paths and values for cache.key) and the files it writes (`outputs`, a function)."""

    def __init__(self, name, inputs, outputs):
        self.name, self.outputs = name, outputs
        self.key = cache.key(*[(_name(i), i) if isinstance(i, Path) else i for i in inputs])
        self.stamp = STAMPS / f"{name}.json"

    def stored(self):
        """What `done` kept with the stamp, while key and outputs are unchanged; else None."""
        if not cache.enabled or not self.stamp.exists():
            return None
        stamp = json.loads(self.stamp.read_text())
        if stamp["key"] != self.key:
            return None
        written = self.outputs()
        if stamp["outputs"] != hashes(written):
            return None
        return stamp.get("kept", {})

    def done(self, **kept):
        STAMPS.mkdir(parents=True, exist_ok=True)
        stamp = {"key": self.key, "outputs": hashes(self.outputs()), "kept": kept}
        self.stamp.write_text(json.dumps(stamp, indent=1) + "\n")

    def forget(self):
        self.stamp.unlink(missing_ok=True)


def build():
    return Stage("build", files(*CODE, *MODELS), built)


def render(draw):
    return Stage("render", [*files(*CODE, *MODELS), *built(), draw], drawn)


def library():
    """The folders whose motion files the viewer bundles, as tools/viewer-assets.mjs reads them: those VIEWER_LIBRARY
    names (separated as PATH is, relative to the repository) when it is set, else build/library/."""
    named = os.environ.get("VIEWER_LIBRARY")
    return [f for f in (named if named is not None else "build/library").split(os.pathsep) if f]


def runtime():
    folders = library()
    tools = files("tools", "pipeline/runtime.py", *VIEWER, *folders)  # runtime.py: which tools run, and how
    return Stage("runtime", [*built(), *tools, folders, *_tool_versions()], outside)


def verify(blender):
    return Stage("verify", [*files(*CODE, *MODELS), *built(), *drawn(), *outside(), blender], checked)
