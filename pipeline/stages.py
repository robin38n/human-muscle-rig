"""Stages of `pipeline all` taken as they are while nothing they used has changed.

A stage's stamp in build/stages/ holds the record of what it used (trace.py: the pipeline's code that ran, piece by
piece without comments and formatting, and the files it read, by content, among them what the stages before it
wrote) and the hashes of the files it wrote. While the record and the files are as they were, the stage is not run
again: after an edit of comments none is, after an edit to code only one stage ran that stage is, and the stages
after it only where it wrote something else than before. `--fresh` runs every stage.

The build runs in a process of its own, so that its record holds what it used and nothing that ran before it; it
leaves the models and clips it worked out in build/release.pkl for the stages after it. The renders and the checks
run in the process of the command, in one recording: each one's record holds all that ran there up to its end. The
checks outside Python read no pipeline code: their stage is kept by the hash of the files they read.
"""

import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
from pathlib import Path

from . import kept, trace
from .paths import BODIES, BUILD, DIST, NAME, ROOT, build_of

STAMPS = BUILD / "stages"
RELEASE = BUILD / "release.pkl"  # build.Release as the build stage worked it out
# what the process of a stage runs: recorded from before it imports the work
_MAKE = """import sys
from pipeline import trace
with trace.recording() as used:
    from pipeline import stages
    stages._make(used, sys.argv[1])
"""
# what every build writes anew: when it was built and from which commit, and the sums that list that file
REWRITTEN = (DIST / f"{NAME}.build.json", DIST / f"{NAME}.SHA256SUMS")
FIXTURES = ("shots", "reference", "reference-lite", "stretch", "holds", "motion", "baked")  # build/verify/*.json
# what the viewer is built from, as tools/viewer-session.mjs keys its bundle (BUNDLE_INPUTS)
VIEWER = (
    "viewer/src",
    "viewer/index.html",
    "viewer/vite.config.ts",
    "viewer/package.json",
    "viewer/tsconfig.json",
    "pnpm-lock.yaml",
)
RKCHECK = ROOT / "tools" / "rkcheck" / "rkcheck"  # made from its sources and build.sh, which count in its place


def files(*roots):
    """Every file under these paths (relative to the repository), sorted; Python's caches and hidden files left out."""
    out = []
    for root in map(ROOT.joinpath, roots):
        found = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []
        out += [p for p in found if "__pycache__" not in p.parts and not p.name.startswith(".")]
    return out


def _name(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def hashes(paths):
    """{path relative to the repository: sha256} of the files."""
    out = {}
    for p in paths:
        with open(p, "rb") as f:
            out[p.relative_to(ROOT).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return out


def built():
    """What the build writes: the release files but the two it writes anew every time, and its fixtures."""
    return [p for p in files(DIST) if p not in REWRITTEN] + [BUILD / "verify" / f"{n}.json" for n in FIXTURES]


def drawn():
    return files(BUILD / "renders" / "blender")


def outside():
    """What the checks outside Python write: the viewer's shots and skin checks, RealityKit's renders and reports."""
    verify = BUILD / "verify"
    return (
        files(BUILD / "renders" / "web")
        + sorted(verify.glob("web-skin-check*.json"))
        + files(verify / "realitykit", verify / "realitykit-lite")
    )


def checked():
    return [BUILD / "verify" / "report.json", BUILD / "verify" / "values.json", *files(BUILD / "renders" / "contact")]


def viewer():
    """The files of VIEWER but the unit tests, which no bundle holds."""
    return [p for p in files(*VIEWER) if not p.name.endswith(".test.ts")]


def node_version():
    """The Node the checks outside Python run on, or None where there is none."""
    try:
        return subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def _tool_versions():
    """The runtimes the checks outside Python run on: Node and the operating system (RealityKit comes with it)."""
    return [node_version(), platform.platform(), platform.mac_ver()[0]]


class Stage:
    """A stage and the files it writes (`outputs`, a function), kept by the record of what it used and by `given`
    (plain values that count beside it); or, with `inputs` (paths and values for kept.key), by their hash."""

    def __init__(self, name, outputs, given=(), inputs=None):
        self.name, self.outputs, self.given = name, outputs, list(given)
        self.stamp = STAMPS / f"{name}.json"
        with trace.aside():
            named = None if inputs is None else [(_name(i), i) if isinstance(i, Path) else i for i in inputs]
            self.key = None if inputs is None else kept.key(*named)

    def stale(self):
        """Why the stage must run, or None while what it wrote stands."""
        with trace.aside():
            if not kept.enabled:
                return "--fresh"
            try:
                stamp = json.loads(self.stamp.read_text())
            except (OSError, ValueError):
                return "never kept"
            if self.key is not None:
                if stamp.get("key") != self.key:
                    return "a file it reads changed"
            elif "used" not in stamp or stamp.get("given") != self.given:
                return "kept another way"
            elif moved := trace.changed(stamp["used"]):
                return f"{moved[0]}{f' and {len(moved) - 1} more' if len(moved) > 1 else ''} changed"
            if stamp["outputs"] != hashes(self.outputs()):
                return "its files are not those it wrote"
            return None

    def stored(self):
        """What `done` kept with the stamp, while the stage stands; else None."""
        if self.stale():
            return None
        with trace.aside():
            return json.loads(self.stamp.read_text()).get("kept", {})

    def done(self, used=None, **kept):
        """Keep the stage as it just ran: `used`, the recording it ran in (none for a stage kept by its key)."""
        with trace.aside():
            STAMPS.mkdir(parents=True, exist_ok=True)
            stamp = {"key": self.key} if used is None else {"given": self.given}
            if used is not None:
                try:
                    stamp["used"] = used.record(leave=[_name(p) for p in REWRITTEN])
                except trace.Changed as why:
                    print(f"{self.name} is not kept: {why}")
                    return self.forget()
            stamp |= {"outputs": hashes(self.outputs()), "kept": kept}
            self.stamp.write_text(json.dumps(stamp, indent=1) + "\n")

    def make(self):
        """Run the stage in a process of its own, which keeps it (`_make`)."""
        self.forget()
        if subprocess.run([sys.executable, "-c", _MAKE, self.name], cwd=ROOT).returncode:
            raise SystemExit(f"{self.name} failed")

    def forget(self):
        self.stamp.unlink(missing_ok=True)


def _make(used, name):
    """In the process `Stage.make` starts: the build, its models left for the stages after it, and its stamp."""
    from . import build as building
    from . import timing

    release = timing.timed(name, building.run)
    with timing.step("build: the models for the stages after it"), open(RELEASE, "wb") as file:
        pickle.dump(release, file, protocol=pickle.HIGHEST_PROTOCOL)
    build().done(used)
    timing.write(BUILD / "timing" / f"{name}.json")
    print(*timing.table(least=1.0), sep="\n")


_release = {}


def release():
    """The models and clips of the build stage as it last ran (build.Release), read once while the file stays as it is:
    whoever takes them is recorded as reading it."""
    at = RELEASE.stat()
    if _release.get("sign") != (at.st_mtime_ns, at.st_size):
        with open(RELEASE, "rb") as file:
            _release.update(sign=(at.st_mtime_ns, at.st_size), value=pickle.load(file))
    trace.read(RELEASE)
    return _release["value"]


def build():
    return Stage("build", lambda: [*built(), RELEASE])


def render(draw):
    return Stage("render", drawn, [draw])


def library():
    """The folders whose motion files the viewer bundles, as tools/viewer-assets.mjs reads them: those VIEWER_LIBRARY
    names (separated as PATH is, relative to the repository) when it is set, else every body's library folder
    (build/library/, build/<body>/library/)."""
    named = os.environ.get("VIEWER_LIBRARY")
    each = os.pathsep.join((build_of(body) / "library").relative_to(ROOT).as_posix() for body in BODIES)
    return [f for f in (named if named is not None else each).split(os.pathsep) if f]


def runtime():
    with trace.aside():
        folders = library()
        tools = [p for p in files("tools", "pipeline/runtime.py") if p != RKCHECK]  # runtime.py: which run, and how
        inputs = [*built(), *tools, *viewer(), *files(*folders), folders, *_tool_versions()]
        return Stage("runtime", outside, inputs=inputs)


def verify(blender):
    return Stage("verify", checked, [blender])
