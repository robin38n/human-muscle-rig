"""Build the release files into unreleased/dist/ (paths.DIST), apart from the last release in dist/."""

import functools
import hashlib
import json
import os
import pickle
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial

import numpy as np

from . import (
    anchors,
    compact,
    cover,
    effort,
    examples,
    export_glb,
    export_usd,
    fixtures,
    kept,
    lite,
    metadata,
    model,
    parallel,
    patches,
    ports,
    pose,
    props,
    sources,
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
    what the build is (version, hashes of the metadata and of the skeleton, and that it lacks the cover, `--no-cover`,
    as no release may). The one file that differs between two builds of the same sources; no other file refers to it,
    and it is written last, so the sums list it."""
    commit, modified = source_state()
    record = {
        "name": meta["name"],
        "version": meta["version"],
        "commit": commit,
        "modified": modified,
        "builtAt": (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "metadataSha256": hashlib.sha256((path.parent / f"{NAME}.json").read_bytes()).hexdigest(),
        "skeletonSha256": data["compatibility"]["skeletonSha256"],
        **({} if any(layer.get("cover") for layer in data.get("layers", ())) else {"cover": False}),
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


@functools.cache
def _examples():
    """The model and the examples' motion, for `_store_clips` and each of its workers."""
    rigged = model.build(lambda line: None)
    return rigged, pose.Motion.of(rigged)


def _example_clip(name):
    rigged, motion = _examples()
    return sample_clips(rigged, motion.only([], [name]))[0]


def _store_clips():
    """Sample the examples' clips, each in a worker, and meanwhile work out the values that ports are held to."""
    rigged, motion = _examples()
    with parallel.threads(1) as pool:
        written = pool.submit(ports.write, BUILD / "ports.json", rigged, motion)
        clips = list(parallel.imap(_example_clip, motion.clips))
        written.result()
    # as from a worker also where one job left them to this process: what they share in memory shows in the bytes
    clips = [pickle.loads(pickle.dumps(clip, protocol=pickle.HIGHEST_PROTOCOL)) for clip in clips]
    (BUILD / "clips.pkl").write_bytes(pickle.dumps(clips, protocol=pickle.HIGHEST_PROTOCOL))


def example_clips(log=print):
    """The examples' clips as `sample_clips` gives them, kept with build/ports.json while what placing them used stands
    (kept.apart): an edit of what writes the files of the release leaves them."""
    stored = BUILD / "clips.pkl"
    kept.apart("clips", "build._store_clips", [stored, BUILD / "ports.json"], log)
    return pickle.loads(stored.read_bytes())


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


def _meshopt_tool():
    """What the compression outside Python runs on: the project's packages and the version of the tool."""
    return [
        p
        for p in (ROOT / "package.json", ROOT / "node_modules" / "@gltf-transform" / "cli" / "package.json")
        if p.exists()
    ]


def _cached_file(filename, writer, *given, out=DIST):
    """`out`/`filename` as `writer(path)` makes it from the values `given`, kept in build/artifacts/ (kept.file) and
    written to `out` only where it differs there. Returns the kept file."""
    cached = kept.file(f"artifacts/{filename}", BUILD / "artifacts" / filename, writer, *given)
    with trace.aside():
        made = cached.read_bytes()
    _write_if_changed(out / filename, made)
    return cached


def _write_if_changed(path, data):
    """Write bytes or text to `path` only when absent or changed."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    with trace.aside():
        same = path.exists() and path.stat().st_size == len(raw) and path.read_bytes() == raw
    if not same:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def _forget_others(expected):
    """Remove what earlier builds left of files that this one does not write: `expected` are the names of those it
    does in dist/. The kept ones go with their stamps, which `pipeline status` would call stale for ever."""
    _keep_only(DIST, expected)
    _keep_only(BUILD / "artifacts", expected)
    _keep_only(kept.where("artifacts").with_suffix(""), {f"{name}.json" for name in expected})


def _keep_only(folder, expected):
    """Remove the files in `folder` that are not in `expected`."""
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


@dataclass
class Release:
    """The models of a build and what was worked out on them."""

    rigged: model.Model  # as model.build makes it: placement, stretch paths and metadata are worked out on it
    full: model.Model  # the same with the patches cut in, as written to the files
    lite: model.Model  # the lighter model with its patches
    clips: list  # sample_clips on the rigged model
    patches: dict  # per variant: [{cell, covering, deep, variants, faces}] as patches.apply returns them
    cover: model.Model | None = None  # the skin and the fat beneath it (cover.py), over the full model's layers
    head: model.Model | None = None  # the head without a face (plain.py), which an app can put in the face's place

    def model(self, variant):
        return self.full if variant == "full" else self.lite

    def shipped(self):
        """The full model as its files hold it: its own layers, and the cover's after them."""
        over = self.cover or model.Model(self.full.skeleton)
        return model.Model(self.full.skeleton, {**self.full.layers, **over.layers},
                           self.full.instances + over.instances, self.full.outside)  # fmt: skip


def _store_patched():
    """Cut the patches into both models and keep them alongside the list of patches found."""
    # beside the full model: the lighter one, of which most is its surface, and the space round the lattice
    with parallel.threads(2) as pool:
        light, around, full = pool.submit(lite.build, print), pool.submit(patches.exterior, print), model.build(print)
        with timing.step("patches"):
            around.result()
            entries, lattice = patches.load(), patches.Lattice.load()
            source = (model.build(print, BODIES[0]), patches.Lattice.load(BODIES[0])) if CARRIED else None
            found = {"full": patches.apply(full, "full", entries, lattice, like=source)}
            light = light.result()
            found["lite"] = patches.apply(light, "lite", entries, lattice)
    (BUILD / "patched.pkl").write_bytes(pickle.dumps((full, light, found), protocol=pickle.HIGHEST_PROTOCOL))


def patched(log=print, body=BODY):
    """Both models with their patches cut in, and the patches found, kept while their inputs stand (kept.apart)."""
    folder = build_of(body)
    stored = folder / "patched.pkl"
    kept.apart("patched", "build._store_patched", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def models(log=print):
    """Both models with their patches cut in, and the clips, without writing files."""
    from . import stages  # it needs this module

    # the copies at patch borders would join the every-third-vertex sample of the floor rule and the structures'
    # contacts with the bones, so placement and stretch paths stay on the rigged model
    with parallel.threads(2) as pool:  # each beside what it does not need: made anew they take minutes
        both = pool.submit(timing.timed, "patches", patched, log)  # which begins with the two models
        rigged = timing.timed("model", model.build, log)
        if CARRIED:
            from . import carry  # it needs this module

            carry.run(log)  # the examples on another body than the one they are written on
        clips = pool.submit(timing.timed, "clips", example_clips, log)
        full, light, found = both.result()
        over = timing.timed("cover", cover.build, log) if stages.COVERED else None
        clips = clips.result()
    for variant, listed in found.items():
        log(f"patches on the {variant} model: {len(listed)} cells, {sum(p['faces'] for p in listed)} faces")
    return Release(rigged, full, light, clips, found, over, cover.head(log) if over else None)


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
    sums = [f"{sources.sha256(DIST / n)}  {n}" for n in names]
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

    release = timing.timed("build: models", models, log)
    m, light, clips = release.rigged, release.lite, release.clips
    motion = timing.timed("build: motion load", pose.Motion.of, m)
    meta = info()
    lighter, plain_head = metadata.lite_files(NAME), metadata.head_files(NAME) if release.head else {}
    DIST.mkdir(parents=True, exist_ok=True)

    shipped = release.shipped()
    full_digest, lite_digest, head_digest = kept.key(shipped), kept.key(light), kept.key(release.head)
    clip_digests = [
        kept.key(clip["name"], clip["times"], clip["rotations"], clip["root_translation"]) for clip in clips
    ]
    carrier = _clip_carrier(m)
    carrier_digest = kept.key(carrier)
    materials = props.materials()
    setup_meshes = {name: props.static_meshes(setup) for name, setup in motion.setups.items()}
    starts, _ = export_usd.timeline(clips, rest_frame=True)

    def _export_usd_all():
        """Run all OpenUSD exports sequentially on one worker thread (OpenUSD stage creation stays single-threaded)."""
        with timing.step("build: USDZ"):
            full_usdz_file = _cached_file(
                meta["files"]["usdz"],
                partial(export_usd.write, m=shipped, clips=clips, info=meta),
                full_digest,
                clip_digests,
                meta,
            )
            lite_usdz_file = _cached_file(
                lighter["usdz"],
                partial(export_usd.write, m=light, clips=clips, info=meta, double_sided=True),
                lite_digest,
                clip_digests,
                meta,
            )
            bare_usdz_file = _cached_file(
                lighter["usdzNoClips"],
                partial(export_usd.write, m=light, clips=[], info=meta, double_sided=True, animated=False),
                lite_digest,
                meta,
            )
            if release.head:
                _cached_file(
                    plain_head["usdz"],
                    partial(export_usd.write, m=release.head, clips=[], info=meta, animated=False),
                    head_digest,
                    meta,
                )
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
        return full_usdz_file.stat().st_size, lite_usdz_file.stat().st_size, bare_usdz_file.stat().st_size

    # each file is kept by what its own writer runs: no function written here, which would count with all of this one
    with ThreadPoolExecutor(max_workers=1, initializer=trace.heirs()) as usd_pool:
        usd_future = usd_pool.submit(_export_usd_all)
        with timing.step("build: GLB"):
            full_glb_file = _cached_file(
                meta["files"]["glb"],
                partial(export_glb.write, m=shipped, clips=clips, info=meta),
                full_digest,
                clip_digests,
                meta,
            )
            lite_glb_file = _cached_file(
                lighter["glb"],
                partial(export_glb.write, m=light, clips=clips, info=meta, double_sided=True),
                lite_digest,
                clip_digests,
                meta,
            )
            if release.head:
                _cached_file(
                    plain_head["glb"],
                    partial(export_glb.write, m=release.head, clips=[], info=meta),
                    head_digest,
                    meta,
                )
            glb_bytes, lite_glb = full_glb_file.stat().st_size, lite_glb_file.stat().st_size
        with timing.step("build: meshopt"):
            meshopt_jobs = [
                (meta["files"]["glbMeshopt"], full_glb_file),
                (lighter["glbMeshopt"], lite_glb_file),
            ]

            def _do_meshopt(job):
                fname, src = job
                m_file = _cached_file(fname, partial(compress, src), src, *_meshopt_tool())
                return m_file.stat().st_size

            full_small, lite_small = parallel.tmap(_do_meshopt, meshopt_jobs, max_workers=2)
        with timing.step("build: clip data and setup GLB"):
            for clip in clips:  # made anew each time: quick, and so recorded by the functions that make it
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
        usdz_bytes, lite_usdz, bare_usdz = usd_future.result()

    expected = {
        *meta["files"].values(),
        *lighter.values(),
        *plain_head.values(),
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
        data = metadata.build(
            m, clips, starts, meta, motion, attached, lite=light, patches=found, cover=release.cover, head=release.head
        )
        for layer in data["layers"]:  # the files hold the full model with its patches cut in, which adds triangles
            layer["triangles"] = len(shipped.layers[layer["id"]].F)
        metadata.write(DIST / f"{NAME}.json", data)
    with timing.step("build: motion, ports, notice"):
        pose.load(RIG / "motion", strict=True)  # the repo's own motion files are in the public format too
        shown = examples.examples(motion)
        for clip in data["clips"]:
            shown["clips"][clip["name"]] |= effort.example(clip)
        _write_if_changed(DIST / meta["files"]["motion"], examples.dumps(shown))
        _write_if_changed(DIST / meta["files"]["ports"], (BUILD / "ports.json").read_bytes())
        _write_if_changed(
            DIST / meta["files"]["notice"], release_notice((ROOT / "NOTICE.md").read_text(encoding="utf-8"))
        )
    _forget_others(expected)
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
