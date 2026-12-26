"""The stages of `pipeline all`, each a kept result (kept.py): the build, made in a process of its own (kept.apart), so
that its record holds what it used and nothing that ran before it, leaves the models and clips it worked out in
build/release.pkl for the stages after it; the renders and the checks run in the process of the command, in one
recording, so that each one's record holds all that ran there up to its end (kept.recorded). The checks outside Python
are kept one by one (runtime.py).
"""

import dataclasses
import os
import pickle

from . import kept, timing, trace
from .paths import BUILD, DIST, NAME, ROOT

# Whether a build makes the skin and the fat: not with `--no-cover`, which sets PIPELINE_COVER=0 for the processes a run
# starts as well. Only build.models and `release` ask, and each of the two builds is kept by a name of its own, as no
# record sees the environment; what comes after goes by the files they leave, alike but for what is over the figure.
COVERED = os.environ.get("PIPELINE_COVER") != "0"
BUILDS = {True: "build", False: "build-no-cover"}
RELEASE = BUILD / "release.pkl"  # build.Release as the build stage worked it out
# what every build writes anew: when it was built and from which commit, and the sums that list that file
REWRITTEN = (DIST / f"{NAME}.build.json", DIST / f"{NAME}.SHA256SUMS")
FIXTURES = ("shots", "reference", "reference-lite", "stretch", "holds", "motion", "baked")  # build/verify/*.json


def files(*roots):
    """Every file under these paths (relative to the repository), sorted; Python's caches and hidden files left out.
    Listed aside: a stamp asks about what it names, the work that lists them does not read them."""
    out = []
    with trace.aside():
        for root in map(ROOT.joinpath, roots):
            found = (
                sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root] if root.exists() else []
            )
            out += [p for p in found if "__pycache__" not in p.parts and not p.name.startswith(".")]
    return out


def built():
    """What the build writes: the release files but the two it writes anew every time, its fixtures and its models."""
    fixtures = [BUILD / "verify" / f"{n}.json" for n in FIXTURES]
    return [p for p in files(DIST) if p not in REWRITTEN] + fixtures + [RELEASE]


def build(log=print):
    """The build as it last ran while all it used stands, else anew; the build record and the sums, which name the
    commit, are written anew either way. Returns whether it ran."""
    if kept.apart(BUILDS[COVERED], "stages._build", built(), log, leave=REWRITTEN):
        return True
    from . import build as building

    with trace.aside():
        building.write_record_and_sums()
    log("build.json and the sums written anew")
    return False


def _build():
    """In the process `build` starts: the build, and its models left for the stages after it."""
    from . import build as building

    release = timing.timed("build", building.run)
    with timing.step("build: the models for the stages after it"), open(RELEASE, "wb") as file:
        pickle.dump(release, file, protocol=pickle.HIGHEST_PROTOCOL)
    timing.write(BUILD / "timing" / "build.json")
    print(*timing.table(least=1.0), sep="\n")
    return built()


def release_stands():
    """Whether the build that ran last stands, and with it the models and clips it left (`release`)."""
    return any(kept.stands(name, made=built()) for name in BUILDS.values())


_release = {}


def release():
    """The models and clips of the build as it last ran (build.Release), read once while the file stays as it is:
    whoever takes them is recorded as reading it."""
    at = RELEASE.stat()
    if _release.get("sign") != (at.st_mtime_ns, at.st_size):
        with open(RELEASE, "rb") as file:
            _release.update(sign=(at.st_mtime_ns, at.st_size), value=pickle.load(file))
    trace.read(RELEASE)
    whole = _release["value"]
    return whole if COVERED else dataclasses.replace(whole, cover=None, head=None)


MADE = {  # what the stages after the build write
    "render": lambda: files(BUILD / "renders" / "blender"),
    "verify": lambda: [
        BUILD / "verify" / "report.json",
        BUILD / "verify" / "values.json",
        *files(BUILD / "renders" / "contact"),
    ],
}


def render(log=print):
    """The renders as Blender last drew them, while all they show stands, else anew: in a process of its own, so that
    the checks can run beside it."""
    kept.apart("render", "stages._render", MADE["render"](), log, given=(True,))


def _render():
    """In the process `render` starts."""
    from . import render as rendering

    rendering.run(release=release())
    return MADE["render"]()


def why(stage, blender):
    """Why the stage `render` or `verify`, run with Blender or without, must run, or None while it stands."""
    return kept.why(stage, blender, made=MADE[stage]())


def keep(stage, used, blender, lines=None):
    """Keep the stage `render` or `verify` as it just ran in `used`, the recording of `pipeline all`, with the lines it
    printed."""
    kept.recorded(stage, used, MADE[stage](), blender, value=lines, leave=REWRITTEN)
