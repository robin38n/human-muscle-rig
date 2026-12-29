import functools
import hashlib
import json
import os
import pickle
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial

import numpy as np

from . import (
    anchors,
    compact,
    effort,
    examples,
    export_glb,
    fixtures,
    kept,
    lite,
    metadata,
    model,
    motionfile,
    pack,
    parallel,
    patches,
    placing,
    plain,
    ports,
    pose,
    props,
    pulls,
    sources,
    stretch,
    timing,
    trace,
    work,
)
from .paths import BODIES, BODY, BUILD, CARRIED, DIST, NAME, RIG, ROOT, build_of

MESHOPT_OPTIONS = ["--quantize-weight", "16", "--quantize-texcoord", "16"]
SHAPED = ROOT / "tools" / "meshopt.mjs"

REPOSITORY = "https://github.com/robin38n/human-muscle-rig/blob/main"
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
            "palette": f"{NAME}.palette.png",
            "notice": f"{NAME}.NOTICE.md",
            "motion": f"{NAME}.motion.json",
            "ports": f"{NAME}.ports.json",
            "build": f"{NAME}.build.json",
        },
    }


def source_state(root=ROOT):

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout

    try:
        return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def write_record(path, meta, data, now=None):
    commit, modified = source_state()
    record = {
        "name": meta["name"],
        "version": meta["version"],
        "commit": commit,
        "modified": modified,
        "builtAt": (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "metadataSha256": hashlib.sha256((path.parent / f"{NAME}.json").read_bytes()).hexdigest(),
        "skeletonSha256": data["compatibility"]["skeletonSha256"],
    }
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return record


def sample_clips(m, motion):
    clips = []
    for name, spec in motion.clips.items():
        times, rotations, lift = motion.sample(name)
        setup, holds = anchors.clip_holds(motion, name)
        rotations, root = placing.place_clip(m, motion, name, rotations, lift)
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


def _examples():
    rigged = model.build(lambda line: None)
    return rigged, pose.Motion.of(rigged)


def _store_clips():
    clips = sample_clips(*_examples())
    (BUILD / "clips.pkl").write_bytes(pickle.dumps(clips, protocol=pickle.HIGHEST_PROTOCOL))


def example_clips(log=print):
    stored = BUILD / "clips.pkl"
    kept.apart("clips", "build._store_clips", [stored], log)
    return pickle.loads(stored.read_bytes())


def _store_ports():
    rigged, motion = _examples()
    ports.write(BUILD / "ports.json", rigged, motion, pack.figure(rigged, plain.build(lambda line: None)))


def _ported(log):
    kept.apart("ports", "build._store_ports", [BUILD / "ports.json"], log)
    return (BUILD / "ports.json").read_bytes()


def _gltf_transform():
    bin_dir = ROOT / "node_modules" / ".bin"
    candidates = (
        [bin_dir / "gltf-transform.cmd", bin_dir / "gltf-transform"]
        if os.name == "nt"
        else [bin_dir / "gltf-transform"]
    )
    for tool in candidates:
        if tool.exists():
            return tool
    raise RuntimeError("glTF-Transform is missing: run `pnpm install` first")


def compress(source, target):
    """Quantised, meshopt-compressed copy of the GLB for web and Android (glTF-Transform, pinned in package.json)."""
    with open(source, "rb") as f:
        f.seek(12)
        length = int.from_bytes(f.read(4), "little")
        f.seek(20)
        shaped = any("weights" in mesh for mesh in json.loads(f.read(length))["meshes"])
    if shaped:
        subprocess.run(["node", str(SHAPED), str(source), str(target)], check=True, capture_output=True)
        return
    tool = _gltf_transform()
    subprocess.run([str(tool), "meshopt", str(source), str(target), *MESHOPT_OPTIONS], check=True, capture_output=True)


def _meshopt_tool():
    return [
        p
        for p in (SHAPED, ROOT / "package.json", ROOT / "node_modules" / "@gltf-transform" / "cli" / "package.json")
        if p.exists()
    ]


def _cached_file(filename, writer, *given):
    cached = kept.file(f"artifacts/{filename}", BUILD / "artifacts" / filename, writer, *given)
    with trace.aside():
        made = cached.read_bytes()
    _write_if_changed(DIST / filename, made)
    return cached


def _write_if_changed(path, data):
    raw = data.encode("utf-8") if isinstance(data, str) else data
    with trace.aside():
        same = path.exists() and path.stat().st_size == len(raw) and path.read_bytes() == raw
    if not same:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def _forget_others(expected):
    _keep_only(DIST, expected)
    _keep_only(BUILD / "artifacts", expected)
    _keep_only(kept.where("artifacts").with_suffix(""), {f"{name}.json" for name in expected})


def _keep_only(folder, expected):
    with trace.aside():
        if not folder.exists():
            return
        for p in sorted(folder.rglob("*"), reverse=True):
            if p.is_file():
                rel = p.relative_to(folder).as_posix()
                if rel not in expected:
                    p.unlink()
            elif p.is_dir():
                try:
                    p.rmdir()
                except OSError:
                    pass


def _clip_carrier(m):
    first = next(iter(m.layers.values()))
    triangle_for_realitykit_to_bind = model.Layer(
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
    return model.Model(m.skeleton, {first.name: stub}, [], shapes=model.shapes_of(pack.scaled(m)))


def write_clip_files(m, clips, meta, out=DIST):
    from . import bake, export_usd

    carrier = _clip_carrier(pack.complete(m))
    out.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        files = metadata.clip_files(meta["name"], clip["name"])
        export_usd.write(str(out / files["usdz"]), carrier, [clip], meta, rest_frame=False)
        (out / files["data"]).write_bytes(compact.pack(bake.baked_clip(m.skeleton, clip)))


@dataclass
class Release:
    rigged: model.Model
    full: model.Model
    lite: model.Model
    clips: list
    patches: dict
    head: model.Model | None = None

    def model(self, variant):
        return {"full": self.full, "lite": self.lite}[variant]

    @functools.cached_property
    def figure(self):
        return pack.figure(self.full, self.head)

    @functools.cached_property
    def face(self):
        return pack.face(self.full)

    @functools.cached_property
    def complete(self):
        return pack.complete(self.full)

    def written(self, name):
        """What the files of `full`, `lite`, `face` or `complete` hold."""
        return getattr(self, {"full": "figure"}.get(name, name))


def _store_patched():
    entries, lattice = patches.load(), patches.Lattice.load()

    def lighter():
        light = lite.build(print)
        return light, patches.apply(light, "lite", entries, lattice)

    with parallel.threads(2) as pool:
        light, around, full = pool.submit(lighter), pool.submit(patches.exterior, print), model.build(print)
        with timing.step("patches"):
            around.result()
            source = (model.build(print, BODIES[0]), patches.Lattice.load(BODIES[0])) if CARRIED else None
            found = {"full": patches.apply(full, "full", entries, lattice, like=source)}
            light, found["lite"] = light.result()
    (BUILD / "patched.pkl").write_bytes(pickle.dumps((full, light, found), protocol=pickle.HIGHEST_PROTOCOL))


def patched(log=print, body=BODY):
    folder = build_of(body)
    stored = folder / "patched.pkl"
    kept.apart("patched", "build._store_patched", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def models(log=print):
    with parallel.threads(3) as pool:
        both = pool.submit(timing.timed, "patches", patched, log)
        rigged = timing.timed("model", model.build, log)
        head = pool.submit(timing.timed, "head", plain.build, log)
        if CARRIED:
            from . import carry

            carry.run(log)
        clips = pool.submit(timing.timed, "clips", example_clips, log)
        full, light, found = both.result()
        clips, head = clips.result(), head.result()
    for variant, listed in found.items():
        log(f"patches on the {variant} model: {len(listed)} cells, {sum(p['faces'] for p in listed)} faces")
    return Release(rigged, full, light, clips, found, head)


def listed_patches(found):
    shown = {}
    for variant, listed in found.items():
        for p in listed:
            if p["faces"]:
                shown.setdefault(p["cell"], []).append(variant)
    by_cell = {
        p["cell"]: {**p, "variants": [v for v in p["variants"] if v in shown[p["cell"]]]}
        for listed in found.values()
        for p in listed
        if p["cell"] in shown
    }
    order = [c.cell + side for entry in patches.load() for c in entry.covering for side in (0, 1)]
    return [by_cell[cell] for cell in order if cell in by_cell]


def write_sums():
    names = sorted(
        p.relative_to(DIST).as_posix() for p in DIST.rglob("*") if p.is_file() and p.name != f"{NAME}.SHA256SUMS"
    )
    sums = [f"{sources.sha256(DIST / n)}  {n}" for n in names]
    (DIST / f"{NAME}.SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")


def write_record_and_sums():
    meta = info()
    notice = release_notice((ROOT / "NOTICE.md").read_text(encoding="utf-8"))
    _write_if_changed(DIST / meta["files"]["notice"], notice)
    write_record(DIST / meta["files"]["build"], meta, json.loads((DIST / f"{NAME}.json").read_text(encoding="utf-8")))
    write_sums()


def release_notice(text):
    return re.sub(r"\]\((?![a-z]+:|#)([^)\s]+)\)", lambda link: f"]({REPOSITORY}/{link[1]})", text)


def run(release=None, log=print):
    from . import bake, export_usd

    release = release or timing.timed("build: models", models, log)
    m, light, clips = release.rigged, release.lite, release.clips
    motion = timing.timed("build: motion load", pose.Motion.of, m)
    meta = info()
    lighter = metadata.lite_files(NAME)
    packed = [
        (meta["files"], release.figure, True),
        (metadata.face_files(NAME), release.face, False),
        (metadata.complete_files(NAME), release.complete, True),
        (lighter, light, True),
    ]
    DIST.mkdir(parents=True, exist_ok=True)

    clip_digests = [
        kept.key(clip["name"], clip["times"], clip["rotations"], clip["root_translation"]) for clip in clips
    ]
    packed = [
        (files, own, clips if plays else [], [kept.key(own), clip_digests if plays else [], meta])
        for files, own, plays in packed
    ]
    carrier = _clip_carrier(release.figure)
    carrier_digest = kept.key(carrier)
    materials = props.materials()
    setup_meshes = {name: props.static_meshes(setup) for name, setup in motion.setups.items()}
    starts, _ = export_usd.timeline(clips, rest_frame=True)

    def _export_usd_on_one_thread():
        with timing.step("build: USDZ"):
            for files, own, played, given in packed:
                writer = partial(export_usd.write, m=own, clips=played, info=meta, animated=bool(played))
                _cached_file(files["usdz"], writer, *given)
            bare = partial(export_usd.write, m=light, clips=[], info=meta, animated=False)
            _cached_file(lighter["usdzNoClips"], bare, kept.key(light), meta)
        with timing.step("build: clip USDZ"):
            for clip, c_digest in zip(clips, clip_digests):
                fname = metadata.clip_files(meta["name"], clip["name"])["usdz"]
                _cached_file(
                    fname,
                    partial(export_usd.write, m=carrier, clips=[clip], info=meta, rest_frame=False),
                    carrier_digest,
                    c_digest,
                    meta,
                )
        with timing.step("build: setup USDZ"):
            for name, meshes in setup_meshes.items():
                fname = props.files(name)["usdz"]
                _cached_file(
                    fname,
                    partial(export_usd.write_static, name=name, meshes=meshes, materials=materials, info=meta),
                    name,
                    meshes,
                    materials,
                    meta,
                )

    with parallel.beside(1) as one_usd_thread, parallel.beside(1) as waiting:
        usd_future, ported = one_usd_thread.submit(_export_usd_on_one_thread), waiting.submit(_ported, log)
        with timing.step("build: GLB"):
            made = [
                (files, _cached_file(files["glb"], partial(export_glb.write, m=own, clips=played, info=meta), *given))
                for files, own, played, given in packed
            ]
        with timing.step("build: meshopt"):
            parallel.tmap(
                lambda job: _cached_file(job[0]["glbMeshopt"], partial(compress, job[1]), job[1], *_meshopt_tool()),
                [(files, glb) for files, glb in made if "glbMeshopt" in files],
                max_workers=2,
            )
        with timing.step("build: clip data and setup GLB"):
            for clip in clips:
                fname = metadata.clip_files(meta["name"], clip["name"])["data"]
                _write_if_changed(DIST / fname, compact.pack(bake.baked_clip(m.skeleton, clip)))
            for name, meshes in setup_meshes.items():
                fname = props.files(name)["glb"]
                _cached_file(
                    fname,
                    partial(export_glb.write_static, name=name, meshes=meshes, materials=materials, info=meta),
                    name,
                    meshes,
                    materials,
                    meta,
                )
        usd_future.result()

    expected = {
        *(f for files, *_ in packed for f in files.values()),
        *(f for c in clips for f in metadata.clip_files(meta["name"], c["name"]).values()),
        *(f for name in motion.setups for f in props.files(name).values()),
        f"{NAME}.json",
        f"{NAME}.SHA256SUMS",
    }

    _write_if_changed(DIST / meta["files"]["palette"], export_glb.palette_png(model.palette_image()))
    with timing.step("build: metadata"):
        raw_attachments = stretch.cached_attachments(m)
        attached = stretch.describe(m.skeleton, raw_attachments)
        found = listed_patches(release.patches)
        data = metadata.build(m, clips, starts, meta, motion, attached, lite=light, patches=found, release=release)
        metadata.write(DIST / f"{NAME}.json", data)
    with timing.step("build: motion and ports"):
        motionfile.load(RIG / "motion", strict=True)
        shown = examples.examples(motion)
        for clip in data["clips"]:
            shown["clips"][clip["name"]] |= effort.example(clip)
        _write_if_changed(DIST / meta["files"]["motion"], examples.dumps(shown))
        _write_if_changed(DIST / meta["files"]["ports"], ported.result())
    _forget_others(expected)
    with trace.aside():
        write_record_and_sums()
    log(f"{m.triangles} triangles, {len(m.skeleton.names)} joints, {len(m.instances)} structures, {len(clips)} clips")
    for files, own, *_ in packed:
        names = [files[kind] for kind in ("glb", "glbMeshopt", "usdz") if kind in files]
        log(f"{own.triangles} triangles: " + ", ".join(f"{n} {(DIST / n).stat().st_size / 1e6:.2f} MB" for n in names))
    out = timing.timed(
        "build: shots and references", fixtures.write, release, motion=motion, attachments=raw_attachments
    )
    listed = stretch.listed(m.skeleton, data["structures"])
    placed = {name: placing.place_pose(m, motion, name)[0] for name in motion.public}
    timing.timed("build: stretch.json", stretch.write_fixture, out / "stretch.json", m.skeleton, listed, placed)
    timing.timed("build: pulls.json", pulls.write_fixture, out / "pulls.json", m, placed)
    timing.timed("build: work.json", work.write_fixture, out / "work.json", m, motion, clips)
    timing.timed("build: holds.json", fixtures.write_holds, out / "holds.json", m, motion, clips)
    timing.timed("build: motion.json", examples.write_fixture, out / "motion.json", m, motion, shown)
    with timing.step("build: baked.json"):
        baked = bake.baked(m, motion, shown["poses"], clips, shown["setups"])
        (out / "baked.json").write_text(examples.dumps(baked), encoding="utf-8")
