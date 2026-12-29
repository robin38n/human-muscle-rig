import json
import math
import pickle
import platform
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from . import build, kept, metadata, parallel, placing, pose, rays, runtime, stretch
from .paths import BUILD, DIST, ROOT

OUT = BUILD / "closeups"
CLOSE, FAR = 0.9, 2.4
ELEVATION = rays.ELEVATION
FOV = {"viewer": 35.0, "realitykit": 60.0}
AZIMUTHS = tuple(range(0, 360, 45))
ELEVATIONS = (-15, 45)
AIMS = ("upper", "lower")
COLOURINGS = {"full": ("plain", "use", "stretched", "xray"), "lite": ("plain", "use", "stretched")}
SHEET_SCALE = 0.5
ITS_OWN_CHECKS_FAILED = 1


def distance(height, fov):
    return height / (2 * math.tan(math.radians(fov) / 2))


def _turned(q, first):
    dot = np.abs((q * first).sum(-1)).clip(0, 1)
    return 2 * np.arccos(dot)


def frames(m, motion, clips):
    out = []
    for name in motion.public:
        q, root = placing.place_pose(m, motion, name)
        out.append((name, {"pose": name, "clip": None, "time": 0.0}, q, root))
    for clip in clips:
        spec, q = motion.clips[clip["name"]], np.asarray(clip["rotations"])
        times = [key[0] for key in spec["keys"]] + list(spec.get("check_at") or ())
        picks = [min(round(t * pose.FPS), len(q) - 1) for t in times] + [int(_turned(q, q[0]).sum(1).argmax())]
        kept = []
        for f in sorted(set(picks)):
            if not any(_turned(q[f], q[k]).max() < 1e-4 for k in kept):
                kept.append(f)
        for f in kept:
            shot = {"pose": None, "clip": clip["name"], "time": round(f / pose.FPS, 6)}
            out.append((f"{clip['name']}@{f:03d}", shot, q[f], np.asarray(clip["root_translation"][f])))
    return out


def aims(m, q, root):
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))
    rest = np.concatenate([layer.V[:, 1] for layer in m.layers.values()])
    P = np.concatenate(
        [pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, matrices) for layer in m.layers.values()]
    )
    upper = rest >= (rest.min() + rest.max()) / 2
    return {aim: (P[part].min(0) + P[part].max(0)) / 2 for aim, part in zip(AIMS, (upper, ~upper))}


def colourings(meta, name, shot, q, paths, sk, motion):
    if shot["pose"]:
        use = meta["poses"][name].get("use") or {}
    else:
        use = next(c for c in meta["clips"] if c["name"] == shot["clip"]).get("use") or {}
    stretched = stretch.stretched(sk, paths, q, motion)
    cell_of = {s["id"]: s["cell"] for s in meta["structures"]}
    solid = sorted({cell_of[sid] for ids in (use or {"stretched": stretched}).values() for sid in ids})
    out = {"plain": ("normal", [], None), "xray": ("xray", solid, None)}
    if use:
        out["use"] = ("normal", [], use)
    if stretched:
        out["stretched"] = ("normal", [], {"stretched": stretched})
    return out


def views(m, meta, motion, clips, log=print):
    paths = stretch.listed(m.skeleton, meta["structures"])
    out = []
    for name, shot, q, root in frames(m, motion, clips):
        centres = aims(m, q, root)
        for colouring, (mode, cells, roles) in colourings(meta, name, shot, q, paths, m.skeleton, motion).items():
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


def render(listed, log=print):
    meta_path, lighter = DIST / f"{build.NAME}.json", metadata.lite_files(build.NAME)
    files = {"full": DIST / build.info()["files"]["usdz"], "lite": DIST / lighter["usdz"]}
    spec = json.load(open(BUILD / "verify" / "shots.json"))
    fixtures = OUT / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    for name in ("reference.json", "reference-lite.json", "baked.json"):
        (fixtures / name).write_bytes((BUILD / "verify" / name).read_bytes())
    shots = {variant: [v[5] for v in listed if v[1] in COLOURINGS[variant]] for variant in files}
    looks = {k: spec[k] for k in ("size", "highlightColor", "roleColors", "xrayOpacity")}
    (fixtures / "shots.json").write_text(json.dumps({**looks, "shots": shots["full"], "lite": shots["lite"]}))
    binary, seconds = runtime.built_checker(), {}
    for variant, usdz in files.items():
        folder, start, ran = OUT / "renders" / variant, time.time(), []

        def draw(variant=variant, usdz=usdz, folder=folder, ran=ran):
            ran.append(variant)
            args = [binary, usdz, meta_path, fixtures, folder] + (["--lite"] if variant == "lite" else [])
            result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
            missing = [s["name"] for s in shots[variant] if not (folder / f"{s['name']}.png").exists()]
            if result.returncode > ITS_OWN_CHECKS_FAILED or missing:
                raise RuntimeError(f"rkcheck on the {variant} model: {result.stdout[-2000:]}{result.stderr[-2000:]}")
            list(parallel.imap(_jpeg, [folder / f"{s['name']}.png" for s in shots[variant]]))

        given = (usdz, meta_path, binary, shots[variant], looks)
        made = [folder / f"{s['name']}.jpg" for s in shots[variant]]
        kept.result(f"closeups/{variant}", draw, *given, made=made)
        seconds[variant] = time.time() - start if ran else 0.0
        if ran:
            log(f"{len(shots[variant])} renders of the {variant} model in {seconds[variant]:.0f} s")
    return seconds


def _jpeg(path):
    Image.open(path).convert("RGB").save(path.with_suffix(".jpg"), quality=92)
    path.unlink()


def sheets(listed, log=print):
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
