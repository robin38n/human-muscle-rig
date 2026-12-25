"""Assemble the model: both body sides, four layers, skin weights, palette coordinates."""

import pickle
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from . import catalog, drape, geometry, kept, laid, lattice, meshops, rig, shade, skin, strung
from .paths import BODY, BUILD, build_of

LAYER_ORDER = ("muscles", "bones", "connective", "shell")
# default palette colours, sRGB 0-255
LAYER_COLOR = {
    "muscles": (150, 152, 158),
    "bones": (232, 226, 205),
    "connective": (214, 219, 228),
    "shell": (150, 152, 158),  # the head: same grey as the muscles, so it does not read as a separate layer
    "fat": (226, 196, 120),
    "skin": (226, 184, 158),
    "hair": (108, 76, 56),
}
PALETTE_ROWS = 8  # shade ramp per cell: row 0 darkest
CELL_PX = 4
SHADE_MIN = 0.42  # brightness of fully occluded surface
ISOLATE_SHADE_MIN = 0.72  # shade floor for cells shown alone: their baked occlusion came from hidden neighbours
AO_GAMMA = 1.8  # contrast of the baked occlusion
WEIGHT_SMOOTHING = 3  # rounds of evening out the skin weights over the soft structures
BORDER_STRENGTH = 0.55  # how much the line between two neighbouring structures is darkened


@dataclass
class Layer:
    name: str
    V: np.ndarray  # (n, 3) float32 rest positions
    N: np.ndarray  # (n, 3) float32 normals
    UV: np.ndarray  # (n, 2) float32: u selects the palette cell, v the shade
    joints: np.ndarray  # (n, 4) uint16
    weights: np.ndarray  # (n, 4) float32
    F: np.ndarray  # (m, 3) uint32
    cell: np.ndarray  # (n,) uint16 palette cell of each vertex
    occlusion: np.ndarray  # (n,) float32
    morphs: list = field(default_factory=list)


@dataclass
class Morph:
    """How far points of a layer go at rest, before the joints turn them, times what a pose says by its `rule`: (joint,
    another, row, column), the entry of the joint's rotation against the other's, less that at rest (morphs.py)."""

    name: str
    rule: tuple
    points: np.ndarray  # (k,) uint32
    moves: np.ndarray  # (k, 3) float32 metres
    turns: np.ndarray  # (k, 3) float32, what their normals gain


@dataclass
class Instance:
    """One highlightable structure on one body side."""

    id: str
    structure: catalog.Structure
    cell: int
    side: str
    triangles: int = 0


@dataclass
class Model:
    skeleton: rig.Skeleton
    layers: dict = field(default_factory=dict)
    instances: list = field(default_factory=list)
    # {layer: which of its faces lie on the body's outside}, of a full model whose patches are cut (patches.apply): as
    # the lattice of the body they were cut on says; before, one has to ask that
    outside: dict = field(default_factory=dict)
    structure_limb: np.ndarray | None = None  # lattice label to limb, retained for fitting the cover

    @property
    def triangles(self):
        return sum(len(layer.F) for layer in self.layers.values())

    @property
    def morphs(self):
        """Those of its first layer that has any: the others have the same, in the same order, or none."""
        return next((layer.morphs for layer in self.layers.values() if layer.morphs), [])


def uv_for(cell, occlusion):
    u = (np.asarray(cell) + 0.5) / catalog.PALETTE_CELLS
    v = (0.5 + np.clip(occlusion, 0, 1) * (PALETTE_ROWS - 1)) / PALETTE_ROWS
    return np.stack([u, v], axis=1).astype(np.float32)


def palette_image(colors=None, lifted=()):
    """Default palette, (rows, cells * CELL_PX, 4) uint8.

    `colors` overrides cells: {cell: (r, g, b[, a])}, which then darken as the muscles do. Cells in `lifted` use the
    brighter isolate ramp.
    """
    cells = np.zeros((catalog.PALETTE_CELLS, 4), np.float64)
    cells[:, 3] = 255
    for layer, ranges in catalog.CELL_RANGES.items():
        for lo, hi in ranges:
            cells[lo:hi, :3] = LAYER_COLOR[layer]
    for cell, rgba in (catalog.colors() | (colors or {})).items():
        cells[cell, : len(rgba)] = rgba
    row = np.arange(PALETTE_ROWS) / (PALETTE_ROWS - 1)
    image = np.repeat(cells[None, :, :], PALETTE_ROWS, axis=0)
    image[..., :3] *= (SHADE_MIN + (1 - SHADE_MIN) * row)[:, None, None]
    for cell, (floor, into, start) in catalog.shades().items():
        if cell in (colors or {}):
            continue
        floor = np.array(floor or (SHADE_MIN,) * 3)
        image[:, cell, :3] = cells[cell, :3] * (floor + (1 - floor) * np.minimum(row / start, 1)[:, None])
        if into is not None:
            share = np.maximum(row - start, 0)[:, None] / (1 - start)
            image[:, cell, :3] += share * (cells[into, :3] - image[:, cell, :3])
    if len(lifted):
        image[:, list(lifted), :3] = (
            cells[list(lifted), :3][None] * (ISOLATE_SHADE_MIN + (1 - ISOLATE_SHADE_MIN) * row)[:, None, None]
        )
    return np.repeat(np.round(image), CELL_PX, axis=1).astype(np.uint8)


def build(log=print, body=BODY):
    """The model of a body, as build/ holds it: assembled anew when something its assembly used has changed
    (kept.apart)."""
    folder = build_of(body)
    stored = folder / "model.pkl"
    kept.apart("model", "model._store", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def _store():
    (BUILD / "model.pkl").write_bytes(pickle.dumps(_assemble(print), protocol=pickle.HIGHEST_PROTOCOL))


def _split(parts, W):
    """Weights of a muscle's parts [((id, key), V, F)], one below the other, as {(id, key): its own}."""
    return dict(zip([part for part, *_ in parts], np.split(W, np.cumsum([len(V) for _, V, _ in parts])[:-1])))


class Piece(NamedTuple):
    """One mesh of the model on one side of the body, before the meshes of a layer are joined."""

    layer: str
    part: tuple  # (structure id, part key)
    cell: int
    V: np.ndarray
    N: np.ndarray
    F: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    ao: np.ndarray  # how open it lies
    line: np.ndarray  # how near a border between two structures


def _shade_fine(pieces, fine, log):
    """The occlusion of the sheets and small parts, in place: by rays against every mesh round them, as the lattice is
    too coarse for them, and lines wherever another structure's outside lies close by (shade.NEAR_FINE)."""
    own = [p for p in pieces if p.part[0] in fine]
    if not own:
        return
    lo, hi = (f(np.stack([f(p.V, axis=0) for p in own]), axis=0) for f in (np.min, np.max))
    reach = shade.DISTANCES[-1]
    beside = [p for p in pieces if (p.V.max(axis=0) > lo - reach).all() and (p.V.min(axis=0) < hi + reach).all()]
    tree, right = meshops.triangle_tree(*meshops.merge([(p.V, p.F) for p in beside])), {}
    for p in own:
        side = p.V[:, 0] <= 1e-9
        if p.part in right:  # the left twin, vertex by vertex the mirror image
            p.ao[:] = right[p.part]
        else:
            p.ao[side] = shade.among(p.V[side], p.N[side], tree) ** AO_GAMMA
            if side.all():
                right[p.part] = p.ao.copy()
            else:  # on the midline: the left half takes the right one's
                nearest = cKDTree(p.V[side]).query(p.V[~side] * [-1.0, 1.0, 1.0])[1]
                p.ao[~side] = p.ao[side][nearest]
        p.line[:] = 1.0
    log(f"shaded by rays: {sum(len(p.V) for p in own)} vertices of {len(fine)} thin or small structures")


def _bound(skeleton, structures):
    """What `binding` of joints.yaml says of single structures: (those strung between their attachments, {structure id:
    entry}; those handed to a joint by their distance from it; those handed to a hinge's joint by their place along its
    bone, the last two as {structure id: arguments of skin.outward and skin.cut}, for right sides as the meshes are)."""
    binding = skeleton.config["binding"]
    strings = {sid: spec for name, spec in binding.get("strung", {}).items() for sid in spec.get("muscles", [name])}
    joint = lambda spec: skeleton.index(skeleton.joints(spec["joint"])[0])  # noqa: E731
    outward, cuts = binding.get("outward", {}), binding.get("cut", {})
    by_field = {s.id for s in structures if s.layer != "bones"}
    for name, given in (("strung", strings), ("outward", outward), ("cut", cuts)):
        if unknown := set(given) - by_field:
            raise ValueError(f"binding.{name} names no soft structure handed over by the field: {sorted(unknown)}")
    outward = {sid: (joint(spec), *spec["span"], spec.get("blend", 1.0)) for sid, spec in outward.items()}
    return strings, outward, {sid: (joint(spec), *spec["span"]) for sid, spec in cuts.items()}


def _weights(structures, meshes, skeleton, field_, bone_weights, number, log):
    """{(structure id, part key): (joints, weights)} of every mesh, a right side each. `number`: the lattice label of
    each structure.

    The weights of all soft tissue come first, evened out together so that neighbours agree where they touch. Hinges
    (elbow, knee) hand their tissue to the in-between joints after that: evened out in stages, a vertex at the elbow
    would follow upper arm, in-between joint and forearm at once and be drawn towards the axis in a deep bend. Other
    joints before it, where the mixed stages distort less.
    """
    binding, hinges = skeleton.config["binding"], skeleton.hinges
    others = [j for j in skeleton.eases if j not in hinges]
    holding = set(binding.get("hold", ()))  # bones that hold the tissue lying on them
    if unknown := holding - {s.id for s in structures if s.layer == "bones"}:
        raise ValueError(f"binding.hold names no bone: {sorted(unknown)}")
    strings, outward, cuts = _bound(skeleton, structures)
    spans = {**binding.get("outward", {}), **strings}
    soft, bones, keys, apart = [], [], [], {}
    for s in structures:
        for key, V, F in meshes.get(s.id, ()):
            if s.layer == "bones":
                bones.append((V, F, bone_weights[(s.id, key)], s.paired, s.id in holding))
                continue
            limb = field_.structure_limb[number[s.id]]
            W = field_.sample(V, skeleton.mirror, limb)
            if s.joints:
                W = skin.restrict(W, skin.allowed(skeleton, s), V)
            if s.id in cuts:
                W = skin.cut(W, V, skeleton, *cuts[s.id])
            if s.id in outward:
                W = skin.outward(W, V, skeleton, *outward[s.id])
            staged = skin.ease(skin.twist(W, V, skeleton), skeleton, others)
            if not spans.get(s.id, {}).get("evened", True):  # left out of the evening out
                apart[(s.id, key)] = staged
                continue
            soft.append((V, F, staged, limb, field_.joined(V), s.paired))
            keys.append((s.id, key))
    # held at its origin while the rest turns outward, a structure handed over by distance tore into spikes there
    unheld = [k for k, (sid, _) in enumerate(keys) if sid in outward]
    evened = dict(zip(keys, skin.smooth_together(soft, bones, skeleton.mirror, WEIGHT_SMOOTHING, unheld=unheld)))
    evened |= apart
    for name, spec in binding.get("strung", {}).items():
        parts = [((sid, key), V, F) for sid in spec.get("muscles", [name]) for key, V, F in meshes[sid]]
        given = np.concatenate([evened[part] for part, *_ in parts])
        W = strung.weights(skeleton, spec, [(V, F) for _, V, F in parts], given, meshes, bone_weights)
        evened |= _split(parts, W)
    flat = binding.get("laid", {})  # and the broad ones over all of those, each on the ones before

    def carried_by(part, V):
        """Weights of the points of a part as they are by now, a bone's or a soft structure's."""
        return np.tile(bone_weights[part], (len(V), 1)) if part in bone_weights else evened[part]

    for name, spec in flat.get("sheets", {}).items():
        parts = [((sid, key), V, F) for sid in spec.get("muscles", [name]) for key, V, F in meshes[sid]]
        of = lambda ids: [(V, F, carried_by((sid, key), V)) for sid in ids for key, V, F in meshes[sid]]  # noqa: E731
        under, beside = of(spec["under"]), of(spec.get("beside", ()))
        W = np.concatenate([evened[part] for part, *_ in parts])
        matrices = np.array([drape.matrices(skeleton, at) for at in ({}, *spec.get("poses", flat["poses"]))])
        W = laid.weights(skeleton, spec, [(V, F) for _, V, F in parts], W, under, meshes, matrices, beside)
        evened |= _split(parts, W)
        log(f"laid over what is beneath: {name}, {len(W)} points in {len(matrices)} poses")

    out = {}
    for s in structures:
        for key, V, _ in meshes.get(s.id, ()):
            part = s.id, key
            if s.layer == "bones":
                W = np.tile(bone_weights[part], (len(V), 1))
            else:
                W = skin.ease(evened[part], skeleton, hinges)
                if s.joints and s.id not in strings:  # the neighbours it was evened out with may follow others
                    W = skin.restrict(W, skin.allowed(skeleton, s), V)
            out[part] = skin.top_influences(W, skeleton.parents)
    return out


def _assemble(log):
    structures = catalog.load()
    meshes = lattice.load_meshes()
    skeleton = rig.build()
    bone_weights = rig.bone_weights(skeleton, meshes)
    field_ = skin.body_field(log)
    body = lattice.load()
    grid, solid = body.grid, {name: shade.density(a > 0) for name, a in (("all", body.label), ("bones", body.part))}
    border = shade.border_field(np.where(body.part > 0, 0, body.label))  # between soft-tissue structures only
    given = _weights(structures, meshes, skeleton, field_, bone_weights, body.index, log)

    model, pieces = Model(skeleton, structure_limb=field_.structure_limb), []
    for s in structures:
        if s.id not in meshes:
            continue
        for instance_id, cell, side in s.instances:
            instance = Instance(instance_id, s, cell, side)
            for key, V, F in meshes[s.id]:
                joints, weights = given[(s.id, key)]
                if side == "l":  # the exact mirror image of the right side, weights included
                    V, F = meshops.mirror_x(V, F)
                    joints = np.where(weights > 0, skeleton.mirror[joints], 0).astype(np.uint16)
                pieces.append(Piece(s.layer, (s.id, key), cell, V, meshops.vertex_normals(V, F), F, joints, weights,
                                    *np.zeros((2, len(V)))))  # fmt: skip
                instance.triangles += len(F)
            model.instances.append(instance)
    # those of the face last in each layer: the points that come before are the main files' own (pack.py, ports.py)
    pieces.sort(key=lambda p: (LAYER_ORDER.index(p.layer), p.part[0] in catalog.of_a_face()))
    for name, density in solid.items():
        own = [p for p in pieces if (p.layer == "bones") == (name == "bones")]
        V, N = (np.concatenate([np.zeros((0, 3)), *(getattr(p, a) for p in own)]) for a in ("V", "N"))
        ao = shade.occlusion(V, N, density, grid) ** AO_GAMMA
        line = np.zeros(len(V)) if name == "bones" else shade.borders(V, border, grid)
        ends = np.cumsum([len(p.V) for p in own])[:-1]
        for p, *shades in zip(own, np.split(ao, ends), np.split(line, ends)):
            p.ao[:], p.line[:] = shades
    fine = {s.id for s in structures if s.own_mesh or s.generate in geometry.MADE}
    _shade_fine(pieces, fine, log)
    # what a raised arm or a bent hip opens is no darker than it is there
    opened = [drape.matrices(skeleton, spec) for spec in drape.load()["open"]]
    for p, more in zip(pieces, shade.freed([(p.V, p.N, p.F, p.joints, p.weights) for p in pieces], opened)):
        np.minimum(p.ao + more, 1, out=p.ao)

    start = np.cumsum([0] + [len(p.V) for p in pieces])
    V, N, joints, weights, ao, line = (
        np.concatenate([getattr(p, name) for p in pieces]) for name in ("V", "N", "joints", "weights", "ao", "line")
    )
    F = np.concatenate([p.F + first for p, first in zip(pieces, start)]).astype(np.int64)

    def each(value):
        """`value` of the piece that every vertex belongs to."""
        return np.repeat([value(p) for p in pieces], np.diff(start))

    # the lines between structures, on the outside only near another structure's outside (ADR 23)
    code = {sid: k for k, sid in enumerate(dict.fromkeys(p.part[0] for p in pieces))}
    line = shade.seen_lines(
        V.astype(np.float64), N.astype(np.float64), F, each(lambda p: code[p.part[0]]), line,
        each(lambda p: p.layer != "bones"), solid["all"], grid, each(lambda p: p.part[0] in fine),
    )  # fmt: skip
    ao = (ao * (1 - BORDER_STRENGTH * line)).astype(np.float32)
    cell, layer = each(lambda p: p.cell).astype(np.uint16), each(lambda p: LAYER_ORDER.index(p.layer))
    for k, name in enumerate(LAYER_ORDER):
        own = np.flatnonzero(layer == k)
        if not len(own):
            continue
        mine = slice(own[0], own[-1] + 1)
        model.layers[name] = Layer(
            name, V[mine].astype(np.float32), N[mine].astype(np.float32), uv_for(cell[mine], ao[mine]), joints[mine],
            weights[mine], (F[layer[F[:, 0]] == k] - own[0]).astype(np.uint32), cell[mine], ao[mine],
        )  # fmt: skip
        log(f"layer {name:11s} {len(model.layers[name].V):6d} verts {len(model.layers[name].F):6d} tris")
    return model
