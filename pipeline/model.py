"""Assemble the model: both body sides, four layers, skin weights, palette coordinates."""

import functools
import pickle
import typing
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from . import catalog, drape, geometry, kept, laid, meshops, parallel, rig, shade, skin, strung
from .paths import BODY, BUILD, build_of

LAYER_ORDER = ("muscles", "bones", "connective", "shell")
# default palette colours, sRGB 0-255
LAYER_COLOR = {
    "muscles": (150, 152, 158),
    "bones": (232, 226, 205),
    "connective": (214, 219, 228),
    "shell": (150, 152, 158),  # the head: same grey as the muscles, so it does not read as a separate layer
    "fat": (226, 196, 120),
    "skin": (196, 184, 172),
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


def uv_for(cell, occlusion):
    u = (np.asarray(cell) + 0.5) / catalog.PALETTE_CELLS
    v = (0.5 + np.clip(occlusion, 0, 1) * (PALETTE_ROWS - 1)) / PALETTE_ROWS
    return np.stack([u, v], axis=1).astype(np.float32)


def palette_image(colors=None, lifted=()):
    """Default palette, (rows, cells * CELL_PX, 4) uint8.

    `colors` overrides cells: {cell: (r, g, b[, a])}. Cells in `lifted` use the brighter isolate ramp.
    """
    cells = np.zeros((catalog.PALETTE_CELLS, 4), np.float64)
    cells[:, 3] = 255
    for layer, ranges in catalog.CELL_RANGES.items():
        for lo, hi in ranges:
            cells[lo:hi, :3] = LAYER_COLOR[layer]
    for cell, rgba in (catalog.colors() | (colors or {})).items():
        cells[cell, : len(rgba)] = rgba
    ramp = SHADE_MIN + (1 - SHADE_MIN) * np.arange(PALETTE_ROWS) / (PALETTE_ROWS - 1)
    image = np.repeat(cells[None, :, :], PALETTE_ROWS, axis=0)
    image[..., :3] *= ramp[:, None, None]
    if len(lifted):
        lift = ISOLATE_SHADE_MIN + (1 - ISOLATE_SHADE_MIN) * np.arange(PALETTE_ROWS) / (PALETTE_ROWS - 1)
        image[:, list(lifted), :3] = cells[list(lifted), :3][None] * lift[:, None, None]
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


class _Piece(typing.NamedTuple):
    """A mesh of the full model, as one of its layers holds it."""

    structure: catalog.Structure
    key: str
    instance: Instance
    V: np.ndarray
    N: np.ndarray
    F: np.ndarray

    def full(self, value):
        """`value` for each of its vertices."""
        return np.full(len(self.V), value)

    @property
    def fine(self):
        """Whether the lattice is too coarse for it: a sheet, or a small part that keeps the source's surface."""
        return self.structure.own_mesh or self.structure.generate in geometry.MADE


def _pieces(structures, meshes):
    """The instances of the full model, and their meshes layer by layer as it holds them: a left one is the exact mirror
    image of the right one."""
    instances, out = [], []
    for s in structures:
        for name, cell, side in s.instances if s.id in meshes else ():
            instances.append(instance := Instance(name, s, cell, side))
            for key, V, F in meshes[s.id]:
                V, F = meshops.mirror_x(V, F) if side == "l" else (V, F)
                instance.triangles += len(F)
                out.append(_Piece(s, key, instance, V, meshops.vertex_normals(V, F), F))
    return instances, sorted(out, key=lambda piece: LAYER_ORDER.index(piece.structure.layer))


def _shaded(log):
    """What `_shade` finds, kept by itself (kept.apart): it asks nothing of the weights and is made beside them."""
    stored = BUILD / "shade.npz"
    kept.apart("shade", "model._store_shade", [stored], log, tight=True)
    with np.load(stored) as data:
        return data["ao"], data["line"]


def _store_shade():
    ao, line = _shade(_pieces(catalog.load(), geometry.load_meshes())[1], print)
    geometry.savez(BUILD / "shade.npz", {"ao": ao, "line": line})


def _shade(pieces, log):
    """How open each vertex lies at rest, 0 to 1, and how much a border between two structures darkens it."""
    V, N = (np.concatenate([piece[k] for piece in pieces]).astype(np.float64) for k in (3, 4))
    F = meshops.merge([(piece.V, piece.F) for piece in pieces])[1].astype(np.int64)
    bones = np.concatenate([piece.full(piece.structure.layer == "bones") for piece in pieces])
    fine = np.concatenate([piece.full(piece.fine) for piece in pieces])
    ao, line = np.zeros((2, len(V)))
    grid, label, _, part, *_ = geometry.load_body()  # one lattice after the other: each takes 0.4 GB
    bone, solid = part > 0, label > 0
    del part, _
    ao[bones] = shade.occlusion(V[bones], N[bones], shade.density(bone), grid)
    label[bone] = 0  # borders between soft-tissue structures only
    line[~bones] = shade.borders(V[~bones], shade.border_field(label), grid)
    del label, bone
    solid = shade.density(solid)
    ao[~bones] = shade.occlusion(V[~bones], N[~bones], solid, grid)
    ao **= AO_GAMMA
    _shade_fine(pieces, ao, line, log)
    # the lines between structures, on the outside only near another structure's outside (ADR 23)
    code = {sid: k for k, sid in enumerate(dict.fromkeys(piece.structure.id for piece in pieces))}
    code = np.concatenate([piece.full(code[piece.structure.id]) for piece in pieces])
    return ao, shade.seen_lines(V, N, F, code, line, ~bones, solid, grid, fine)


def _shade_fine(pieces, ao, line, log):
    """The occlusion of the sheets and small parts, in place: by rays against every mesh round them, as the lattice is
    too coarse for them, and lines wherever another structure's outside lies close by (shade.NEAR_FINE)."""
    ends = np.cumsum([len(piece.V) for piece in pieces])[:-1]
    own = [item for item in zip(pieces, np.split(ao, ends), np.split(line, ends)) if item[0].fine]
    if not own:
        return
    lo, hi = (f(np.stack([f(piece.V, axis=0) for piece, *_ in own]), axis=0) for f in (np.min, np.max))
    reach = shade.DISTANCES[-1]
    beside = [p for p in pieces if (p.V.max(axis=0) > lo - reach).all() and (p.V.min(axis=0) < hi + reach).all()]
    tree, right = meshops.triangle_tree(*meshops.merge([(piece.V, piece.F) for piece in beside])), {}
    for piece, ao, line in own:  # parts of the arrays given
        points, normals, sid = piece.V, piece.N, piece.structure.id
        side = points[:, 0] <= 1e-9
        if sid in right:  # the left twin, vertex by vertex the mirror image
            ao[:] = right[sid]
        else:
            ao[side] = shade.among(points[side], normals[side], tree) ** AO_GAMMA
            if side.all():
                right[sid] = ao.copy()
            else:  # on the midline: the left half takes the right one's
                nearest = cKDTree(points[side]).query(points[~side] * [-1.0, 1.0, 1.0])[1]
                ao[~side] = ao[side][nearest]
        line[:] = 1.0
    fine = {piece.structure.id for piece, *_ in own}
    log(f"shaded by rays: {sum(len(piece.V) for piece, *_ in own)} vertices of {len(fine)} thin or small structures")


def _weights(structures, meshes, skeleton, log):
    """The weights of every mesh of the right side, {(structure id, part key): (joints, weights)}, and the limb of each
    structure by its lattice label."""
    bone_weights = rig.bone_weights(skeleton, meshes)
    field_ = skin.body_field(log)
    number = {sid: i for i, sid in enumerate(geometry.load_ids(), start=1)}  # lattice label of every structure

    def handed(s, V):
        """Weights of a structure handed over along its length (`along`), through the in-between joints."""
        parent, joint = (skeleton.index(skeleton.joints(name)[0]) for name in s.joints)  # the meshes are right sides
        if skeleton.parents[joint] != parent:
            raise ValueError(f"{s.id}: along needs a joint and its parent, the parent first")
        return skin.ease(skin.along(V, skeleton, joint, *s.along), skeleton, others)

    def carried_by(part, V):
        """Weights of the points of a part as they are by now, a bone's or a soft structure's."""
        return np.tile(bone_weights[part], (len(V), 1)) if part in bone_weights else evened[part]

    # Weights of all soft tissue first, evened out together so that neighbours agree where they touch.
    # Hinges (elbow, knee) hand their tissue to the in-between joints after that: evened out in stages, a
    # vertex at the elbow would follow upper arm, in-between joint and forearm at once and be drawn towards
    # the axis in a deep bend. Other joints before it, where the mixed stages distort less.
    hinges = skeleton.hinges
    others = [j for j in skeleton.eases if j not in hinges]
    soft, bones, keys, along, apart = [], [], [], {}, {}
    holding = set(skeleton.config["binding"].get("hold", ()))  # bones that hold the tissue lying on them
    if unknown := holding - {s.id for s in structures if s.layer == "bones"}:
        raise ValueError(f"binding.hold names no bone: {sorted(unknown)}")
    strings = [
        (spec.get("muscles", [name]), spec) for name, spec in skeleton.config["binding"].get("strung", {}).items()
    ]
    strung_up = {sid: spec for muscles, spec in strings for sid in muscles}  # those strung between their attachments
    if unknown := set(strung_up) - {s.id for s in structures if s.layer != "bones" and not s.along}:
        raise ValueError(f"binding.strung names no soft structure handed over by the field: {sorted(unknown)}")
    spans = skeleton.config["binding"].get("outward", {})
    outward = {  # structures handed to a joint by their distance from it (the meshes are right sides)
        sid: (skeleton.index(skeleton.joints(spec["joint"])[0]), *spec["span"], spec.get("blend", 1.0))
        for sid, spec in spans.items()
    }
    if unknown := set(outward) - {s.id for s in structures if s.layer != "bones" and not s.along}:
        raise ValueError(f"binding.outward names no soft structure handed over by the field: {sorted(unknown)}")
    cuts = {  # structures handed to a hinge's joint by their place along its bone (the meshes are right sides)
        sid: (skeleton.index(skeleton.joints(spec["joint"])[0]), *spec["span"])
        for sid, spec in skeleton.config["binding"].get("cut", {}).items()
    }
    if unknown := set(cuts) - {s.id for s in structures if s.layer != "bones" and not s.along}:
        raise ValueError(f"binding.cut names no soft structure handed over by the field: {sorted(unknown)}")
    for s in structures:
        for key, V, F in meshes.get(s.id, ()):
            if s.layer == "bones":
                bones.append((V, F, bone_weights[(s.id, key)], s.paired, s.id in holding))
                continue
            if s.along:  # smooth by construction: not evened out, and its neighbours are evened out without it
                along[(s.id, key)] = handed(s, V)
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
            if not {**spans, **strung_up}.get(s.id, {}).get("evened", True):  # left out of the evening out, as `along`
                apart[(s.id, key)] = staged
                continue
            soft.append((V, F, staged, limb, field_.joined(V), s.paired))
            keys.append((s.id, key))
    # held at its origin while the rest turns outward, a structure handed over by distance tore into spikes there
    unheld = [k for k, (sid, _) in enumerate(keys) if sid in outward]
    evened = dict(zip(keys, skin.smooth_together(soft, bones, skeleton.mirror, WEIGHT_SMOOTHING, unheld=unheld)))
    evened |= apart
    for muscles, spec in strings:
        parts = [((sid, key), V, F) for sid in muscles for key, V, F in meshes[sid]]
        given = np.concatenate([evened[part] for part, *_ in parts])
        W = strung.weights(skeleton, spec, [(V, F) for _, V, F in parts], given, meshes, bone_weights)
        evened |= _split(parts, W)
    flat = skeleton.config["binding"].get("laid", {})  # and the broad ones over all of those, each on the ones before
    matrices = np.array([drape.matrices(skeleton, spec) for spec in ({}, *flat.get("poses", ()))])
    limbs, field_ = field_.structure_limb, None  # lets 0.7 GB go: the search takes a minute
    for name, spec in flat.get("sheets", {}).items():
        parts = [((sid, key), V, F) for sid in spec.get("muscles", [name]) for key, V, F in meshes[sid]]
        under = [(V, F, carried_by((sid, key), V)) for sid in spec["under"] for key, V, F in meshes[sid]]
        W = np.concatenate([evened[part] for part, *_ in parts])
        ends = {sid: meshes[sid] for end in spec["ends"] for sid in end["bones"]}
        given = spec, [(V, F) for _, V, F in parts], W, under, ends, matrices
        search = functools.partial(laid.weights, skeleton, *given)
        W = kept.result(f"laid/{name}", search, *given, skeleton.names, skeleton.chains)  # all it asks the skeleton
        evened |= _split(parts, W)
        log(f"laid over what is beneath: {name}, {len(W)} points in {len(matrices)} poses")

    out = {}
    for s in structures:
        for key, V, _ in meshes.get(s.id, ()):
            if s.layer == "bones":
                W = np.tile(bone_weights[(s.id, key)], (len(V), 1))
            elif s.along:
                W = along[(s.id, key)]
            else:
                W = skin.ease(evened[(s.id, key)], skeleton, hinges)
                if s.joints and s.id not in strung_up:  # the neighbours it was evened out with may follow others
                    W = skin.restrict(W, skin.allowed(skeleton, s), V)
            out[(s.id, key)] = skin.top_influences(W, skeleton.parents)
    return out, limbs


def _assemble(log):
    structures, meshes, skeleton = catalog.load(), geometry.load_meshes(), rig.build()
    with parallel.threads(1) as pool:
        shaded = pool.submit(_shaded, log)
        weights, limbs = _weights(structures, meshes, skeleton, log)
        ao, line = shaded.result()
    instances, pieces = _pieces(structures, meshes)
    moving = []
    for piece in pieces:
        joints, own = weights[(piece.structure.id, piece.key)]
        if piece.instance.side == "l":
            joints = np.where(own > 0, skeleton.mirror[joints], 0).astype(np.uint16)
        moving.append((piece.V, piece.N, piece.F, joints, own))
    # what a raised arm or a bent hip opens is no darker than it is there
    opened = [drape.matrices(skeleton, spec) for spec in drape.load()["open"]]
    ao = np.minimum(ao + np.concatenate(shade.freed(moving, opened)), 1) * (1 - BORDER_STRENGTH * line)

    model = Model(skeleton, instances=instances, structure_limb=limbs)
    ao = np.split(ao, np.cumsum([len(piece.V) for piece in pieces])[:-1])
    for name in LAYER_ORDER:
        own = [k for k, piece in enumerate(pieces) if piece.structure.layer == name]
        if not own:
            continue
        V, F = meshops.merge([(pieces[k].V, pieces[k].F) for k in own])
        N, joints, weights = (np.concatenate([moving[k][i] for k in own]) for i in (1, 3, 4))
        cell = np.concatenate([pieces[k].full(pieces[k].instance.cell) for k in own]).astype(np.uint16)
        shown = np.concatenate([ao[k] for k in own]).astype(np.float32)
        model.layers[name] = Layer(
            name,
            V.astype(np.float32),
            N.astype(np.float32),
            uv_for(cell, shown),
            joints,
            weights,
            F.astype(np.uint32),
            cell,
            shown,
        )
        log(f"layer {name:11s} {len(model.layers[name].V):6d} verts {len(model.layers[name].F):6d} tris")
    return model
