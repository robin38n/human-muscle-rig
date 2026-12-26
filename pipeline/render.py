"""Reference renders of the verification shots, straight from the pipeline's own skinning (Blender Cycles)."""

import json
import os
import sys
from contextlib import contextmanager
from functools import partial

import numpy as np

from . import anchors, build, catalog, fixtures, kept, model, parallel, pose, props
from .paths import BUILD

SOFT = ("muscles", "connective", "shell")
THREADS = 2  # of a picture on the processor: Blender takes over a gigabyte for each, however many cores draw it


def shot_layers(release, motion, shot, spec, variant="full", patches=()):
    """Posed layers with palette colours for one shot, and the equipment it stands on or hangs from.

    The figure is placed as the rigged model is; `patches` (the metadata's) take the highlight by the patch rule.
    """
    m = release.model(variant)
    q, root = fixtures.shot_pose(release.rigged, release.clips, motion, shot)
    matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q, root))
    instances = release.rigged.instances + release.lite.instances
    cell_of = {i.id: i.cell for i in instances}
    cells = set(fixtures.painted(shot["highlightCells"], patches, cell_of, shot["mode"]))
    solid_only = shot["mode"] in ("isolate", "xray")  # soft tissue: only highlighted structures are drawn solid
    colors = {}
    if shot.get("roles"):  # normal view only: the fasciae over a structure take its role too
        surfaces = catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values()))
        colors = fixtures.role_paint(shot["roles"], spec["roleColors"], patches, cell_of, surfaces)
    colors |= {c: tuple(spec["highlightColor"]) for c in cells}
    palette = model.palette_image(colors, sorted(cells) if solid_only else ())
    out = []
    for name, layer in m.layers.items():
        row = np.clip(np.round(layer.occlusion * (model.PALETTE_ROWS - 1)).astype(int), 0, model.PALETTE_ROWS - 1)
        color = palette[row, layer.cell.astype(int) * model.CELL_PX, :3] / 255.0
        V = pose.skin(layer.V.astype(np.float64), layer.joints, layer.weights, matrices)
        if solid_only and name in SOFT:
            lit = np.isin(layer.cell[layer.F[:, 0]], list(cells))
            out.append({"V": V, "F": layer.F[lit], "color": color, "alpha": 1.0})
            if shot["mode"] == "xray":  # everything else as a translucent veil
                out.append({"V": V, "F": layer.F[~lit], "color": color, "alpha": spec["xrayOpacity"]})
        else:
            out.append({"V": V, "F": layer.F, "color": color, "alpha": 1.0})
    setup = motion.setups.get(shot.get("setup"), {})
    world = pose.world_matrices(m.skeleton, q, root)
    drawn = {
        **anchors.rings(setup, shot_held(release.clips, motion, shot), world),
        **anchors.bands(setup, motion.anchors, world),
    }
    return out + prop_layers(setup, drawn)


def shot_held(clips, motion, shot):
    """The targets of the held frame a shot shows (anchors.HeldFrame): its pose's, or its clip's at its frame."""
    if shot.get("pose"):
        return anchors.pose_frame(anchors.pose_hold(motion, shot["pose"])[1], motion.anchors).targets
    if not shot.get("clip"):
        return ()
    clip = next(c for c in clips if c["name"] == shot["clip"])
    setup = motion.setups.get(clip.get("setup"), {})
    frames = anchors.clip_frames(
        motion.skeleton, clip["rotations"], clip["root_translation"], clip.get("holds") or (), motion.anchors, setup
    )
    return frames[int(round(shot.get("time", 0.0) * pose.FPS))].targets


def prop_layers(setup, drawn=None):
    """The props of a setup, {id: Prop}, as solid layers in the colours of what they are made of; its rings and bands
    where `drawn` ({id: props.RingPose or props.BandPose}) puts them, else a ring hanging and no band."""
    looks = props.materials()
    return [
        {"V": V, "F": F, "color": np.tile(np.array(looks[material]["color"]) / 255.0, (len(V), 1)), "alpha": 1.0}
        for name, prop in setup.items()
        for V, F, material in (drawn or {}).get(name, prop).drawn()
    ]


def _on(threads):
    """In each process of `drawing` first: how many cores Blender takes there."""
    os.environ["PIPELINE_JOBS"] = str(threads)
    os.environ["CYCLES_CONCURRENT_STATES_FACTOR"] = "0.25"  # of the 4 million paths kept on the card: 1 GB less


def _draw(picture):
    """A picture (its layers, its path, its view), as Blender draws it."""
    from . import blender_ops  # loaded only when something is drawn

    layers, path, view = picture
    blender_ops.render(layers, path, *view)


@contextmanager
def drawing():
    """What draws the pictures that the threads of `parallel.tmap` ask for: Blender in processes of its own, which start
    with the first picture and keep it loaded, on THREADS cores each, or in one where a Mac's graphics card draws; with
    one job in this process, where it stays loaded from one call to the next."""
    jobs = parallel.jobs()
    if jobs == 1:
        yield _draw
        return
    card = sys.platform == "darwin" and os.environ.get("PIPELINE_GPU") != "0"  # as blender_ops._on_card
    threads = jobs if card else THREADS  # on the card a process holds 2.5 GB
    with parallel.Pool(_on, (threads,), max_workers=jobs // threads) as pool:
        yield partial(pool.call, _draw)


def drawn(name, path, layers, view, draw, made):
    """The Blender render of a scene (`shot_layers` and a view) at `path`, kept by `name` while the scene and the code
    that draws it are as they were (kept.file); appended to `made` where `draw` (of `drawing`) draws it. Without `draw`
    Blender does not run: a render that no longer matches its scene is removed, and None returned."""
    if not draw and not kept.stands(name, layers, view, made=[path]):
        path.unlink(missing_ok=True)
        return None

    def draw_it(tmp):
        draw((layers, tmp, view))
        made.append(path)

    return kept.file(name, path, draw_it, layers, view)


def run(only=None, release=None, draw=True):
    """Blender reference renders of every shot (or those whose name starts with `only`) in build/renders/blender/,
    those of the lighter model (`lite` in rig/shots.yaml) beside them.

    They are a check, not an export: a shot whose scene is unchanged keeps its render. With `draw` off, Blender
    does not run at all and renders that no longer match their scene are removed, so nothing shows an old one.
    """
    out = BUILD / "renders" / "blender"
    out.mkdir(parents=True, exist_ok=True)
    # without Blender a render that is there may be outdated; where none is, no scene has to be worked out
    files, made, removed = _matching(out, only, release, draw) if draw or any(out.glob("*.png")) else ([], [], 0)
    with open(out / "index.json", "w", encoding="utf-8") as f:
        json.dump([p.name for p in files], f)
    note = "" if draw else f"; Blender skipped (--blender draws), {removed} outdated removed"
    print(f"{len(files)} renders in {out}: {len(made)} drawn, {len(files) - len(made)} unchanged{note}")
    return files


def _matching(out, only, release, draw):
    """(the renders in `out` that match their scene, those of them drawn now, how many outdated ones went) of `run`."""
    if release is None:
        from . import stages

        release = stages.release() if stages.release_stands() else build.models()
    motion = pose.Motion.of(release.rigged)
    spec = fixtures.shots(release, motion=motion)
    patches = build.listed_patches(release.patches)
    look = {k: spec[k] for k in ("size", "highlightColor", "roleColors", "xrayOpacity")} | {"props": props.materials()}
    instances = release.rigged.instances + release.lite.instances
    cell_of = {i.id: i.cell for i in instances}
    surfaces_digest = kept.key(catalog.surfaces(list({i.structure.id: i.structure for i in instances}.values())))
    anchors_digest = kept.key([(n, a.joint, a.offset, a.along, a.back) for n, a in sorted(motion.anchors.items())])
    model_digests = {v: kept.key(release.model(v)) for v in ("full", "lite")}
    setup_digests = {
        name: kept.key([(p_name, prop.describe()) for p_name, prop in sorted(setup.items())])
        for name, setup in motion.setups.items()
    }
    made = []
    shown = [(v, s, out / f"{s['name']}.png") for v, k in (("full", "shots"), ("lite", "lite")) for s in spec[k]]
    shown = [(v, s, p) for v, s, p in shown if s["name"].startswith(only or "") and (draw or p.exists())]

    def matches(one, draw):
        variant, shot, path = one
        view = (
            shot["view"]["azimuth"],
            shot["view"]["elevation"],
            shot["frame"]["center"],
            shot["frame"]["height"],
            tuple(spec["size"]),
        )
        q, root = fixtures.shot_pose(release.rigged, release.clips, motion, shot)
        setup_name = shot.get("setup")
        held_sig = [
            (a.name, t.kind, t.point, t.direction, t.tilt, prop_id)
            for a, t, prop_id in shot_held(release.clips, motion, shot)
        ]
        given = (model_digests[variant], q, root, shot, look, patches, cell_of, surfaces_digest, anchors_digest,
                 setup_digests.get(setup_name), held_sig, view)  # fmt: skip

        def scene():
            layers = shot_layers(release, motion, shot, spec, variant, patches)
            return drawn(f"renders/{shot['name']}", path, layers, view, draw, made)

        return kept.result(f"renders/{shot['name']}.scene", scene, *given, made=[path], keep=bool)

    with drawing() as engine:
        found = parallel.tmap(partial(matches, draw=draw and engine), shown)
    files = [path for (_, _, path), stands in zip(shown, found) if stands]
    return files, made, len(shown) - len(files)
