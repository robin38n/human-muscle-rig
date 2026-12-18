"""`pipeline closeups`: the closest view an app allows, reviewed (ADR 23).

Every public pose and a sample of every clip's frames (its keys, `check_at` and its deepest frame) are rendered by
RealityKit, offscreen through tools/rkcheck as the release check renders its shots, at the closest view of the camera
range: CLOSE metres of the body from top to bottom, aimed at the upper and at the lower half of the posed figure, from
AZIMUTHS at ELEVATIONS. On both models the normal view plain, In use (the metadata's `use`) and Stretched (the frame's
own stretch), and x-ray on the full model with the structures in use solid. Contact sheets per pose and clip frame go
to build/closeups/sheets/. The renders are kept while the files they show and the views are unchanged. Reads dist/ and
build/model.pkl, writes only build/closeups/ and takes no turn in the run lock.
"""

import json
import math
import pickle
import platform
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from . import anchors, build, kept, metadata, parallel, pose, stretch
from .paths import BUILD, DIST, ROOT

OUT = BUILD / "closeups"
# the camera range an app is advised (docs/INTEGRATION.md "Camera"): metres of the body in the view's height at the
# point the camera orbits, the closest about half the figure, the farthest the whole figure with its arms overhead
CLOSE, FAR = 0.9, 2.4
ELEVATION = (-15, 60)  # degrees, from below to above
FOV = {"viewer": 35.0, "realitykit": 60.0}  # vertical field of view, degrees: the web viewer's, RealityKit's default
AZIMUTHS = tuple(range(0, 360, 45))
ELEVATIONS = (-15, 45)
AIMS = ("upper", "lower")
COLOURINGS = {"full": ("plain", "use", "stretched", "xray"), "lite": ("plain", "use", "stretched")}
SHEET_SCALE = 0.5  # of a render, in the contact sheets


def distance(height, fov):
    """Metres from the point a perspective camera orbits at which `height` metres fill the view's height."""
    return height / (2 * math.tan(math.radians(fov) / 2))


def _turned(q, first):
    """Angle (radians) every joint's rotation in frames q (F, J, 4) lies from that in `first` (J, 4)."""
    dot = np.abs((q * first).sum(-1)).clip(0, 1)
    return 2 * np.arccos(dot)


def frames(m, motion, clips):
    """[(name, {pose, clip, time}, rotations, root translation)] the review shows: every public pose, and of every
    clip its keys, `check_at` and its deepest frame (the one turned furthest from its first), each frame once."""
    out = []
    for name in motion.public:
        q, root = anchors.place_pose(m, motion, name)
        out.append((name, {"pose": name, "clip": None, "time": 0.0}, q, root))
    for clip in clips:
        spec, q = motion.clips[clip["name"]], np.asarray(clip["rotations"])
        times = [key[0] for key in spec["keys"]] + list(spec.get("check_at") or ())
        picks = [min(round(t * pose.FPS), len(q) - 1) for t in times] + [int(_turned(q, q[0]).sum(1).argmax())]
        kept = []
        for f in sorted(set(picks)):
            if not any(_turned(q[f], q[k]).max() < 1e-4 for k in kept):  # a loop ends where it began
                kept.append(f)
        for f in kept:
            shot = {"pose": None, "clip": clip["name"], "time": round(f / pose.FPS, 6)}
            out.append((f"{clip['name']}@{f:03d}", shot, q[f], np.asarray(clip["root_translation"][f])))
    return out


def aims(m, q, root):
    """Points the closest views are aimed at: the centres of the boxes round the posed upper and lower half of the
    figure, its vertices split at the middle of its height at rest."""
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))
    rest = np.concatenate([layer.V[:, 1] for layer in m.layers.values()])
    P = np.concatenate(
        [pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, matrices) for layer in m.layers.values()]
    )
    upper = rest >= (rest.min() + rest.max()) / 2
    return {aim: (P[part].min(0) + P[part].max(0)) / 2 for aim, part in zip(AIMS, (upper, ~upper))}


def colourings(meta, name, shot, q, paths, sk):
    """{colouring: (mode, highlight cells, roles)} of a frame as the viewer shows it: plain, In use where the pose or
    clip has `use`, Stretched where the frame stretches a structure, and x-ray with the structures in use solid
    (else those stretched)."""
    if shot["pose"]:
        use = meta["poses"][name].get("use") or {}
    else:
        use = next(c for c in meta["clips"] if c["name"] == shot["clip"]).get("use") or {}
    ratios = stretch.ratios(sk, paths, q)
    stretched = {sid: round(stretch.intensity(r), 4) for sid, r in ratios.items() if r >= stretch.STRETCHED}
    cell_of = {s["id"]: s["cell"] for s in meta["structures"]}
    solid = sorted({cell_of[sid] for ids in (use or {"stretched": stretched}).values() for sid in ids})
    out = {"plain": ("normal", [], None), "xray": ("xray", solid, None)}
    if use:
        out["use"] = ("normal", [], use)
    if stretched:
        out["stretched"] = ("normal", [], {"stretched": stretched})
    return out


def views(m, meta, motion, clips, log=print):
    """[(frame name, colouring, aim, elevation, azimuth, shot)] of every render, shots as tools/rkcheck reads them."""
    paths = stretch.listed(m.skeleton, meta["structures"])
    out = []
    for name, shot, q, root in frames(m, motion, clips):
        centres = aims(m, q, root)
        for colouring, (mode, cells, roles) in colourings(meta, name, shot, q, paths, m.skeleton).items():
            for aim, centre in centres.items():
                for elevation in ELEVATIONS:
                    for azimuth in AZIMUTHS:
                        key = f"{name}__{colouring}__{aim}__e{elevation}__a{azimuth}"
                        spec = {"name": key, **shot, "view": {"azimuth": azimuth, "elevation": elevation},
                                "mode": mode, "highlightCells": cells,
                                "frame": {"center": np.round(centre, 5).tolist(), "height": CLOSE},
                                **({"roles": roles} if roles else {})}  # fmt: skip
                        out.append((name, colouring, aim, elevation, azimuth, spec))
    log(f"{len({v[0] for v in out})} frames, {len(out)} views in all colourings")
    return out


def rkcheck():
    """The RealityKit checker, built where it is missing or older than its sources (as `runtime.realitykit`)."""
    binary = ROOT / "tools" / "rkcheck" / "rkcheck"
    sources = list((ROOT / "tools" / "rkcheck" / "Sources").glob("*.swift"))
    if not binary.exists() or binary.stat().st_mtime < max(s.stat().st_mtime for s in sources):
        subprocess.run([str(ROOT / "tools" / "rkcheck" / "build.sh")], cwd=ROOT, check=True, capture_output=True)
    return binary


def render(listed, log=print):
    """Render every view on both models with RealityKit into build/closeups/renders/<variant>/, each model again only
    where its file, the metadata or the views changed. Returns the seconds each model took (0: kept)."""
    meta_path, lighter = DIST / f"{build.NAME}.json", metadata.lite_files(build.NAME)
    files = {"full": DIST / build.info()["files"]["usdz"], "lite": DIST / lighter["usdz"]}
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    fixtures = OUT / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    for name in ("reference.json", "reference-lite.json", "baked.json"):  # rkcheck's own checks read them
        (fixtures / name).write_bytes((BUILD / "verify" / name).read_bytes())
    shots = {variant: [v[5] for v in listed if v[1] in COLOURINGS[variant]] for variant in files}
    looks = {k: spec[k] for k in ("size", "highlightColor", "roleColors", "xrayOpacity")}
    (fixtures / "shots.json").write_text(json.dumps({**looks, "shots": shots["full"], "lite": shots["lite"]}))
    binary, seconds = rkcheck(), {}
    for variant, usdz in files.items():
        folder, start, ran = OUT / "renders" / variant, time.time(), []

        def draw(variant=variant, usdz=usdz, folder=folder, ran=ran):
            ran.append(variant)
            args = [binary, usdz, meta_path, fixtures, folder] + (["--lite"] if variant == "lite" else [])
            result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
            missing = [s["name"] for s in shots[variant] if not (folder / f"{s['name']}.png").exists()]
            if result.returncode > 1 or missing:  # 1: its own checks fail without shots of equipment, which these lack
                raise RuntimeError(f"rkcheck on the {variant} model: {result.stdout[-2000:]}{result.stderr[-2000:]}")
            list(parallel.imap(_jpeg, [folder / f"{s['name']}.png" for s in shots[variant]]))

        given = (usdz, meta_path, binary, shots[variant], spec["size"], spec["roleColors"])
        made = [folder / f"{s['name']}.jpg" for s in shots[variant]]
        kept.result(f"closeups/{variant}", draw, *given, made=made)
        seconds[variant] = time.time() - start if ran else 0.0
        if ran:
            log(f"{len(shots[variant])} renders of the {variant} model in {seconds[variant]:.0f} s")
    return seconds


def _jpeg(path):
    """The render as a JPEG beside it, in place of the PNG: a sixth of the size."""
    Image.open(path).convert("RGB").save(path.with_suffix(".jpg"), quality=92)
    path.unlink()


def sheets(listed, log=print):
    """A contact sheet per frame and model in build/closeups/sheets/<variant>/<frame>.jpg: a block per colouring, its
    rows the aims at each elevation, its columns the azimuths."""
    shown = {}
    for name, colouring, *_ in listed:
        shown.setdefault(name, set()).add(colouring)
    size = json.load(open(BUILD / "verify" / "shots.json"))["size"]
    jobs = [(variant, name, [c for c in order if c in shown[name]], size) for variant, order in COLOURINGS.items()
            for name in shown]  # fmt: skip
    for variant in COLOURINGS:
        (OUT / "sheets" / variant).mkdir(parents=True, exist_ok=True)
    list(parallel.imap(_sheet, jobs))
    log(f"{len(jobs)} contact sheets in {OUT / 'sheets'}")


def _sheet(job):
    variant, name, blocks, size = job
    w, h = (round(s * SHEET_SCALE) for s in size)
    label, rows = 18, [(a, e) for a in AIMS for e in ELEVATIONS]
    sheet = Image.new("RGB", (w * len(AZIMUTHS), len(blocks) * (label + len(rows) * h)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for b, colouring in enumerate(blocks):
        top = b * (label + len(rows) * h)
        draw.text((4, top + 3), f"{name}  {variant}  {colouring}   rows: {', '.join(f'{a} {e}°' for a, e in rows)}   "
                  f"columns: azimuth {', '.join(map(str, AZIMUTHS))}", fill=(0, 0, 0))  # fmt: skip
        for r, (aim, elevation) in enumerate(rows):
            for c, azimuth in enumerate(AZIMUTHS):
                path = OUT / "renders" / variant / f"{name}__{colouring}__{aim}__e{elevation}__a{azimuth}.jpg"
                sheet.paste(Image.open(path).convert("RGB").resize((w, h), Image.LANCZOS), (c * w, top + label + r * h))
    sheet.save(OUT / "sheets" / variant / f"{name}.jpg", quality=90)


def run(log=print):
    if platform.system() != "Darwin":
        raise SystemExit("closeups renders with RealityKit: it needs macOS")
    start = time.time()
    m = pickle.loads((BUILD / "model.pkl").read_bytes())
    motion = pose.Motion.of(m)
    meta = json.load(open(DIST / f"{build.NAME}.json"))
    listed = views(m, meta, motion, build.sample_clips(m, motion), log)
    log(f"views worked out in {time.time() - start:.0f} s")
    seconds = render(listed, log)
    start = time.time()
    sheets(listed, log)
    log(f"sheets in {time.time() - start:.0f} s; renders {', '.join(f'{v} {s:.0f} s' for v, s in seconds.items())}")
