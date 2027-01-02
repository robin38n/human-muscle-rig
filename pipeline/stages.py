import pickle

from . import kept, timing, trace
from .paths import BUILD, DIST, NAME, ROOT

RELEASE = BUILD / "release.pkl"
REWRITTEN = tuple(DIST / f"{NAME}.{name}" for name in ("build.json", "NOTICE.md", "SHA256SUMS"))
FIXTURES = ("shots", "reference", "reference-face", "reference-complete", "stretch", "pulls", "work", "holds",
            "motion", "written", "baked")  # fmt: skip


def files(*roots):
    out = []
    with trace.aside():
        for root in map(ROOT.joinpath, roots):
            found = (
                sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root] if root.exists() else []
            )
            out += [p for p in found if "__pycache__" not in p.parts and not p.name.startswith(".")]
    return out


def models(log=print):
    def write(path):
        from . import build

        with open(path, "wb") as file:
            pickle.dump(build.models(log), file, protocol=pickle.HIGHEST_PROTOCOL)

    with trace.aside():
        kept.file("release", RELEASE, write)
    trace.took(kept.where("release"), [RELEASE])
    if not kept.ran("release"):
        log(f"models unchanged: reusing {RELEASE.relative_to(ROOT).as_posix()}")


def models_stand():
    return kept.stands("release", made=[RELEASE])


_release = {}


def release():
    at = RELEASE.stat()
    if _release.get("sign") != (at.st_mtime_ns, at.st_size):
        with open(RELEASE, "rb") as file:
            _release.update(sign=(at.st_mtime_ns, at.st_size), value=pickle.load(file))
    trace.read(RELEASE)
    return _release["value"]


def built():
    return [p for p in files(DIST) if p not in REWRITTEN] + [BUILD / "verify" / f"{name}.json" for name in FIXTURES]


def build_stands():
    return kept.stands("build", made=built())


def build(log=print):
    if kept.apart("build", "stages._build", built(), log, leave=REWRITTEN):
        return True
    from . import build as building

    with trace.aside():
        building.write_record_and_sums()
    log("build.json and the sums written anew")
    return False


def _build():
    from . import build as building

    timing.timed("build", building.run, release())
    timing.write(BUILD / "timing" / "build.json")
    print(*timing.table(least=1.0), sep="\n")
    return built()


MADE = {
    "render": lambda: files(BUILD / "renders" / "blender"),
    "verify": lambda: [
        BUILD / "verify" / "report.json",
        BUILD / "verify" / "values.json",
        *files(BUILD / "renders" / "contact"),
    ],
}


def render(log=print):
    kept.apart("render", "stages._render", MADE["render"](), log, given=(True,))


def _render():
    from . import render as rendering

    rendering.run(release=release())
    return MADE["render"]()


def why(stage, blender):
    return kept.why(stage, blender, made=MADE[stage]())


def keep(stage, used, blender, lines=None):
    kept.recorded(stage, used, MADE[stage](), blender, value=lines, leave=REWRITTEN)
