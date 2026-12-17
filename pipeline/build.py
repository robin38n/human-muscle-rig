"""Build the release files into dist/."""

import copy
import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from . import (
    anchors,
    cache,
    compact,
    examples,
    export_glb,
    export_usd,
    fixtures,
    lite,
    metadata,
    model,
    parallel,
    patches,
    ports,
    pose,
    props,
    stretch,
    timing,
    trace,
)
from .paths import BODIES, BODY, BUILD, CARRIED, DIST, NAME, RIG, ROOT, build_of

MESHOPT_OPTIONS = ["--quantize-weight", "16", "--quantize-texcoord", "16"]

REPOSITORY = "https://github.com/robin38n/human-muscle-rig/blob/main"  # where the release copy of NOTICE.md links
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
    """(commit, modified) of the checkout the release is built from: its HEAD and whether `git status` shows changes
    (untracked files included, ignored ones not); (None, None) outside a git checkout."""

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout

    try:
        return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def write_record(path, meta, data, now=None):
    """The build record (`files.build`): the commit the files were built from, whether the tree had changes, when, and
    what the build is (version, hashes of the metadata and of the skeleton). The one file that differs between two
    builds of the same sources; no other file refers to it, and it is written last, so the sums list it."""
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
    tool = _gltf_transform()
    # 16-bit weights and texture coordinates: 8-bit weights alone move vertices by up to 0.4 mm in a deep bend
    subprocess.run([str(tool), "meshopt", str(source), str(target), *MESHOPT_OPTIONS], check=True, capture_output=True)


def _file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _model_digest(m):
    sk = m.skeleton
    return cache.key(
        sk.names,
        sk.parents,
        sk.positions,
        sk.offsets,
        [(name, la.V, la.N, la.UV, la.joints, la.weights, la.F) for name, la in m.layers.items()],
    )


def _clip_digest(clip):
    return cache.key(clip["name"], clip["times"], clip["rotations"], clip["root_translation"])


def _meshopt_tool_key():
    with trace.aside():
        pkg = ROOT / "package.json"
        cli_pkg = ROOT / "node_modules" / "@gltf-transform" / "cli" / "package.json"
        parts = [MESHOPT_OPTIONS]
        if pkg.exists():
            parts.append(pkg)
        if cli_pkg.exists():
            parts.append(cli_pkg)
        return cache.key(*parts)


def _cached_file(filename, key, writer, *, code_modules=(), extra_reads=(), folder=None):
    """Build or reuse a release artifact in `build/artifacts/` keyed by its exact inputs and AST code key."""
    store = folder or (BUILD / "artifacts")
    cached = store / filename
    stamp = store / f"{filename}.key"
    with trace.aside():
        hit = cache.valid(stamp, key, cached)
    if hit:
        if code_modules:
            trace.used_code(*cache.sources(*code_modules))
        if extra_reads:
            trace.read(*extra_reads)
        return cached, True
    with trace.aside():
        store.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_name(f".tmp.{os.getpid()}.{cached.name}")
    try:
        writer(tmp)
        with trace.aside():
            os.replace(tmp, cached)
            stamp.write_text(key)
    except Exception:
        with trace.aside():
            tmp.unlink(missing_ok=True)
        raise
    return cached, False


def _install(cached, target):
    """Copy `cached` to `target` only when `target` is absent or differs in content, keeping unchanged mtimes."""
    with trace.aside():
        same = (
            target.exists()
            and target.stat().st_size == cached.stat().st_size
            and _file_sha256(target) == _file_sha256(cached)
        )
    if same:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with trace.aside():
        src = open(cached, "rb")
    try:
        with open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
    finally:
        src.close()


def _write_if_changed(path, data):
    """Write bytes or text to `path` only when absent or changed."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    with trace.aside():
        same = path.exists() and path.stat().st_size == len(raw) and path.read_bytes() == raw
    if not same:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def _sync_dist(folder, expected):
    """Remove any leftover files from earlier builds in `folder` that are not in `expected`."""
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
    return model.Model(m.skeleton, {first.name: stub}, [])


def write_clip_files(m, clips, meta, out=DIST):
    """Two small files per clip in `out`: a USDZ with the skeleton, the clip from time 0 and a single triangle, and
    the compact file with its frames (compact.py).

    RealityKit plays the animation of such a USDZ on the main figure (the skeletons are identical),
    so an app can ship or download clips separately. The triangle only exists because RealityKit
    needs a mesh to bind the skeleton to. The compact file is for an app that sets every frame itself.
    """
    from . import bake  # it imports this module

    carrier = _clip_carrier(m)
    out.mkdir(parents=True, exist_ok=True)
    for clip in clips:
        files = metadata.clip_files(meta["name"], clip["name"])
        export_usd.write(str(out / files["usdz"]), carrier, [clip], meta, rest_frame=False)
        (out / files["data"]).write_bytes(compact.pack(bake.baked_clip(m.skeleton, clip)))


def write_setup_files(motion, meta):
    """A GLB and a USDZ of the props of every setup: static meshes in the figure's world, in the prop colour."""
    color = props.color()
    for name, setup in motion.setups.items():
        meshes = props.static_meshes(setup)
        files = props.files(name)
        export_glb.write_static(DIST / files["glb"], name, meshes, color, meta)
        export_usd.write_static(str(DIST / files["usdz"]), name, meshes, color, meta)


@dataclass
class Release:
    """The models of a build and what was worked out on them."""

    rigged: model.Model  # as model.build makes it: placement, stretch paths and metadata are worked out on it
    full: model.Model  # the same with the patches cut in, as written to the files
    lite: model.Model  # the lighter model with its patches
    clips: list  # sample_clips on the rigged model
    patches: dict  # per variant: [{cell, covering, deep, variants, faces}] as patches.apply returns them

    def model(self, variant):
        return self.full if variant == "full" else self.lite


def clear(folder):
    """An empty folder: files of earlier builds under other names do not stay among the release's."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()


def _store_patched():
    """Cut the patches into both models and keep them alongside the list of patches found."""
    rigged = model.build(print)
    full, light = copy.deepcopy(rigged), lite.build(print)
    with timing.step("patches"):
        entries, lattice = patches.load(), patches.Lattice.load()
        source = (model.build(print, BODIES[0]), patches.Lattice.load(build_of(BODIES[0]))) if CARRIED else None
        found = {
            "full": patches.apply(full, "full", entries, lattice, like=source),
            "lite": patches.apply(light, "lite", entries, lattice),
        }
    (BUILD / "patched.pkl").write_bytes(pickle.dumps((full, light, found), protocol=pickle.HIGHEST_PROTOCOL))


def patched(log=print, body=BODY):
    """Both models with their patches cut in, and the patches found, kept while their inputs stand (cache.kept)."""
    folder = build_of(body)
    stored = folder / "patched.pkl"
    cache.kept(folder / "patched.key", "build._store_patched", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def models(log=print, *, rigged=None, motion=None):
    """Both models with their patches cut in, and the clips, without writing files."""
    if rigged is None:
        rigged = timing.timed("model", model.build, log)
        if CARRIED:
            from . import carry  # it needs this module

            carry.run(log)  # the examples on another body than the one they are written on
    motion = pose.Motion.of(rigged) if motion is None else motion
    clips = timing.timed("sample clips", sample_clips, rigged, motion)
    # the copies at patch borders would join the every-third-vertex sample of the floor rule and the structures'
    # contacts with the bones, so placement and stretch paths stay on the rigged model
    full, light, found = timing.timed("patches", patched, log)
    for variant, listed in found.items():
        log(f"patches on the {variant} model: {len(listed)} cells, {sum(p['faces'] for p in listed)} faces")
    return Release(rigged, full, light, clips, found)


def listed_patches(found):
    """The patches of both variants for the metadata, in the order of the patch list, each with the variants that have
    faces of it: the list is the male body's, and another one may lack a patch of it on one of its models."""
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
    """The sums of every file in dist/, the build record among them."""
    names = sorted(
        p.relative_to(DIST).as_posix() for p in DIST.rglob("*") if p.is_file() and p.name != f"{NAME}.SHA256SUMS"
    )
    sums = [f"{_file_sha256(DIST / n)}  {n}" for n in names]
    (DIST / f"{NAME}.SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")


def write_record_and_sums():
    """The build record and the sums anew for the files in dist/ as they are: a build reused because nothing it reads
    has changed still names the commit it is from."""
    meta = info()
    write_record(DIST / meta["files"]["build"], meta, json.loads((DIST / f"{NAME}.json").read_text(encoding="utf-8")))
    write_sums()


def release_notice(text):
    """NOTICE.md for the release: each relative link points into the repository on GitHub (the copy lies outside it)."""
    return re.sub(r"\]\((?![a-z]+:|#)([^)\s]+)\)", lambda link: f"]({REPOSITORY}/{link[1]})", text)


def run(log=print):
    from . import bake  # it imports this module

    rigged = timing.timed("model", model.build, log)
    if CARRIED:
        from . import carry  # it needs this module

        carry.run(log)  # the examples on another body than the one they are written on
    motion = timing.timed("build: motion load", pose.Motion.of, rigged)
    release = timing.timed("build: models", models, log, rigged=rigged, motion=motion)
    m, light, clips = release.rigged, release.lite, release.clips
    meta = info()
    lighter = metadata.lite_files(NAME)
    DIST.mkdir(parents=True, exist_ok=True)
    expected = set()

    glb_code = cache.code_key("export_glb")
    usd_code = cache.code_key("export_usd")
    clip_data_code = cache.code_key("compact", "bake")
    meshopt_key = _meshopt_tool_key()
    full_digest, lite_digest = _model_digest(release.full), _model_digest(light)
    clip_digests = [_clip_digest(clip) for clip in clips]
    carrier = _clip_carrier(m)
    carrier_digest = _model_digest(carrier)
    prop_color = props.color()
    setup_meshes = {name: props.static_meshes(setup) for name, setup in motion.setups.items()}
    starts, _ = export_usd.timeline(clips, rest_frame=True)

    def _export_usd_all():
        """Run all OpenUSD exports sequentially on one worker thread (OpenUSD stage creation stays single-threaded)."""
        with timing.step("build: USDZ"):
            full_usdz_file, _ = _cached_file(
                meta["files"]["usdz"],
                cache.key("usdz", full_digest, clip_digests, meta, True, False, True, usd_code),
                lambda dst: export_usd.write(str(dst), release.full, clips, meta),
                code_modules=("export_usd",),
            )
            _install(full_usdz_file, DIST / meta["files"]["usdz"])
            lite_usdz_file, _ = _cached_file(
                lighter["usdz"],
                cache.key("usdz", lite_digest, clip_digests, meta, True, True, True, usd_code),
                lambda dst: export_usd.write(str(dst), light, clips, meta, double_sided=True),
                code_modules=("export_usd",),
            )
            _install(lite_usdz_file, DIST / lighter["usdz"])
            bare_usdz_file, _ = _cached_file(
                lighter["usdzNoClips"],
                cache.key("usdz", lite_digest, (), meta, True, True, False, usd_code),
                lambda dst: export_usd.write(str(dst), light, [], meta, double_sided=True, animated=False),
                code_modules=("export_usd",),
            )
            _install(bare_usdz_file, DIST / lighter["usdzNoClips"])
        with timing.step("build: clip USDZ"):
            for clip, c_digest in zip(clips, clip_digests):
                fname = metadata.clip_files(meta["name"], clip["name"])["usdz"]
                f_usdz, _ = _cached_file(
                    fname,
                    cache.key("clip_usdz", carrier_digest, c_digest, meta, usd_code),
                    lambda dst, c=clip: export_usd.write(str(dst), carrier, [c], meta, rest_frame=False),
                    code_modules=("export_usd",),
                )
                _install(f_usdz, DIST / fname)
        with timing.step("build: setup USDZ"):
            for name, meshes in setup_meshes.items():
                fname = props.files(name)["usdz"]
                f_usdz, _ = _cached_file(
                    fname,
                    cache.key("setup_usdz", name, meshes, prop_color, meta, usd_code),
                    lambda dst, n=name, ms=meshes: export_usd.write_static(str(dst), n, ms, prop_color, meta),
                    code_modules=("export_usd",),
                )
                _install(f_usdz, DIST / fname)
        return full_usdz_file.stat().st_size, lite_usdz_file.stat().st_size, bare_usdz_file.stat().st_size

    with ThreadPoolExecutor(max_workers=1) as usd_pool:
        usd_future = usd_pool.submit(_export_usd_all)
        with timing.step("build: GLB"):
            full_glb_file, _ = _cached_file(
                meta["files"]["glb"],
                cache.key("glb", full_digest, clip_digests, meta, False, glb_code),
                lambda dst: export_glb.write(dst, release.full, clips, meta),
                code_modules=("export_glb",),
            )
            _install(full_glb_file, DIST / meta["files"]["glb"])
            lite_glb_file, _ = _cached_file(
                lighter["glb"],
                cache.key("glb", lite_digest, clip_digests, meta, True, glb_code),
                lambda dst: export_glb.write(dst, light, clips, meta, double_sided=True),
                code_modules=("export_glb",),
            )
            _install(lite_glb_file, DIST / lighter["glb"])
            glb_bytes, lite_glb = full_glb_file.stat().st_size, lite_glb_file.stat().st_size
        with timing.step("build: meshopt"):
            meshopt_jobs = [
                (meta["files"]["glbMeshopt"], full_glb_file),
                (lighter["glbMeshopt"], lite_glb_file),
            ]

            def _do_meshopt(job):
                fname, src = job
                with trace.aside():
                    src_sha = _file_sha256(src)
                m_file, _ = _cached_file(
                    fname,
                    cache.key("meshopt", src_sha, meshopt_key),
                    lambda dst, s=src: compress(s, dst),
                    extra_reads=(ROOT / "package.json",),
                )
                _install(m_file, DIST / fname)
                return m_file.stat().st_size

            full_small, lite_small = parallel.tmap(_do_meshopt, meshopt_jobs, max_workers=2)
        with timing.step("build: clip data and setup GLB"):
            for clip, c_digest in zip(clips, clip_digests):
                fname = metadata.clip_files(meta["name"], clip["name"])["data"]
                c_key = cache.key(
                    "clip_data",
                    m.skeleton.names,
                    meta["name"],
                    c_digest,
                    clip.get("loop"),
                    clip.get("setup"),
                    clip.get("holds"),
                    clip_data_code,
                )
                f_data, _ = _cached_file(
                    fname,
                    c_key,
                    lambda dst, c=clip: dst.write_bytes(compact.pack(bake.baked_clip(m.skeleton, c))),
                    code_modules=("compact", "bake"),
                )
                _install(f_data, DIST / fname)
            for name, meshes in setup_meshes.items():
                fname = props.files(name)["glb"]
                f_glb, _ = _cached_file(
                    fname,
                    cache.key("setup_glb", name, meshes, prop_color, meta, glb_code),
                    lambda dst, n=name, ms=meshes: export_glb.write_static(dst, n, ms, prop_color, meta),
                    code_modules=("export_glb",),
                )
                _install(f_glb, DIST / fname)
        usdz_bytes, lite_usdz, bare_usdz = usd_future.result()

    expected |= {
        meta["files"]["glb"],
        meta["files"]["glbMeshopt"],
        meta["files"]["usdz"],
        lighter["glb"],
        lighter["glbMeshopt"],
        lighter["usdz"],
        lighter["usdzNoClips"],
        *(f for c in clips for f in metadata.clip_files(meta["name"], c["name"]).values()),
        *(f for name in motion.setups for f in props.files(name).values()),
        meta["files"]["palette"],
        f"{NAME}.json",
        meta["files"]["motion"],
        meta["files"]["ports"],
        meta["files"]["notice"],
        meta["files"]["build"],
        f"{NAME}.SHA256SUMS",
    }

    _write_if_changed(DIST / meta["files"]["palette"], export_glb.palette_png(model.palette_image()))
    with timing.step("build: metadata"):
        raw_attachments = stretch.cached_attachments(m)
        attached = stretch.describe(m.skeleton, raw_attachments)
        found = listed_patches(release.patches)
        data = metadata.build(m, clips, starts, meta, motion, attached, lite=light, patches=found)
        for layer in data["layers"]:  # the files hold the full model with its patches cut in, which adds triangles
            layer["triangles"] = len(release.full.layers[layer["id"]].F)
        metadata.write(DIST / f"{NAME}.json", data)
    with timing.step("build: motion, ports, notice"):
        pose.load(RIG / "motion", strict=True)  # the repo's own motion files are in the public format too
        shown = examples.examples(motion)
        _write_if_changed(DIST / meta["files"]["motion"], examples.dumps(shown))
        ports.write(DIST / meta["files"]["ports"], m, motion)
        _write_if_changed(
            DIST / meta["files"]["notice"], release_notice((ROOT / "NOTICE.md").read_text(encoding="utf-8"))
        )
    _sync_dist(DIST, expected)
    write_record(DIST / meta["files"]["build"], meta, data)
    write_sums()
    log(f"{m.triangles} triangles, {len(m.skeleton.names)} joints, {len(m.instances)} structures, {len(clips)} clips")
    log(f"glb {glb_bytes / 1e6:.2f} MB, meshopt glb {full_small / 1e6:.2f} MB, usdz {usdz_bytes / 1e6:.2f} MB")
    log(
        f"lighter model: {light.triangles} triangles; glb {lite_glb / 1e6:.2f} MB, "
        f"meshopt glb {lite_small / 1e6:.2f} MB, usdz {lite_usdz / 1e6:.2f} MB, "
        f"without the timeline {bare_usdz / 1e6:.2f} MB"
    )
    out = timing.timed(
        "build: shots and references", fixtures.write, release, motion=motion, attachments=raw_attachments
    )
    listed = stretch.listed(m.skeleton, data["structures"])
    timing.timed("build: stretch.json", stretch.write_fixture, out / "stretch.json", m.skeleton, listed, motion)
    timing.timed("build: holds.json", fixtures.write_holds, out / "holds.json", m, motion, clips)
    timing.timed("build: motion.json", examples.write_fixture, out / "motion.json", m, motion, clips, shown)
    # what `pipeline motion` bakes from the examples: the RealityKit check reads it with the Swift recipe's types
    with timing.step("build: baked.json"):
        baked = bake.baked(m, motion, shown["poses"], clips, shown["setups"])
        (out / "baked.json").write_text(examples.dumps(baked), encoding="utf-8")
    return release
