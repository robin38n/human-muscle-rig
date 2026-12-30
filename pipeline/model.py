import functools
import pickle
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from . import catalog, geometry, kept, laid, lattice, meshops, parallel, pose, rig, shade, skin, strung
from .paths import BODY, BUILD, build_of

LAYER_ORDER = ("muscles", "bones", "connective", "shell")
LAYER_COLOR = {
    "muscles": (150, 152, 158),
    "bones": (232, 226, 205),
    "connective": (214, 219, 228),
    "shell": (150, 152, 158),
}
PALETTE_ROWS = 8
CELL_PX = 4
SHADE_MIN = 0.42
ISOLATE_SHADE_MIN = 0.72
AO_GAMMA = 1.8
WEIGHT_SMOOTHING = 3
BORDER_STRENGTH = 0.55


@dataclass
class Layer:
    name: str
    V: np.ndarray
    N: np.ndarray
    UV: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    F: np.ndarray
    cell: np.ndarray
    occlusion: np.ndarray


@dataclass
class Instance:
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
    outside: dict = field(default_factory=dict)
    not_ridden: dict = field(default_factory=dict)

    @property
    def triangles(self):
        return sum(len(layer.F) for layer in self.layers.values())


def uv_for(cell, occlusion):
    u = (np.asarray(cell) + 0.5) / catalog.PALETTE_CELLS
    v = (0.5 + np.clip(occlusion, 0, 1) * (PALETTE_ROWS - 1)) / PALETTE_ROWS
    return np.stack([u, v], axis=1).astype(np.float32)


def palette_image(colors=None, lifted=()):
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
    if len(lifted):
        image[:, list(lifted), :3] = (
            cells[list(lifted), :3][None] * (ISOLATE_SHADE_MIN + (1 - ISOLATE_SHADE_MIN) * row)[:, None, None]
        )
    return np.repeat(np.round(image), CELL_PX, axis=1).astype(np.uint8)


def build(log=print, body=BODY):
    folder = build_of(body)
    stored = folder / "model.pkl"
    kept.apart("model", "model._store", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def _store():
    (BUILD / "model.pkl").write_bytes(pickle.dumps(_assemble(print), protocol=pickle.HIGHEST_PROTOCOL))


def _split(parts, W):
    return dict(zip([part for part, *_ in parts], np.split(W, np.cumsum([len(V) for _, V, _ in parts])[:-1])))


class Piece(NamedTuple):
    structure: catalog.Structure
    key: str
    instance: Instance
    V: np.ndarray
    N: np.ndarray
    F: np.ndarray

    def full(self, value):
        return np.full(len(self.V), value)

    @property
    def part(self):
        return self.structure.id, self.key

    @property
    def fine(self):
        return self.structure.own_mesh or self.structure.generate in geometry.MADE


def _pieces(structures, meshes):
    instances, out, face = [], [], catalog.of_a_face()
    for s in structures:
        for name, cell, side in s.instances if s.id in meshes else ():
            instances.append(instance := Instance(name, s, cell, side))
            for key, V, F in meshes[s.id]:
                V, F = meshops.mirror_x(V, F) if side == "l" else (V, F)
                instance.triangles += len(F)
                out.append(Piece(s, key, instance, V, meshops.vertex_normals(V, F), F))
    return instances, sorted(out, key=lambda p: (LAYER_ORDER.index(p.structure.layer), p.structure.id in face))


def _shaded(log):
    stored = BUILD / "shade.npz"
    kept.apart("shade", "model._store_shade", [stored], log, tight=True)
    with np.load(stored) as data:
        return data["ao"], data["line"]


def _store_shade():
    ao, line = _shade(_pieces(catalog.load(), lattice.load_meshes())[1], print)
    lattice.savez(BUILD / "shade.npz", {"ao": ao, "line": line})


def _shade(pieces, log):
    V, N = (np.concatenate([getattr(piece, a) for piece in pieces]).astype(np.float64) for a in ("V", "N"))
    F = meshops.merge([(piece.V, piece.F) for piece in pieces])[1].astype(np.int64)
    bones = np.concatenate([piece.full(piece.structure.layer == "bones") for piece in pieces])
    fine = np.concatenate([piece.full(piece.fine) for piece in pieces])
    ao, line = np.zeros((2, len(V)))
    body = lattice.load()
    grid, label, bone, solid = body.grid, body.label, body.part > 0, body.label > 0
    del body
    ao[bones] = shade.occlusion(V[bones], N[bones], shade.density(bone), grid)
    label[bone] = 0
    line[~bones] = shade.borders(V[~bones], shade.border_field(label), grid)
    del label, bone
    solid = shade.density(solid)
    ao[~bones] = shade.occlusion(V[~bones], N[~bones], solid, grid)
    ao **= AO_GAMMA
    _shade_fine(pieces, ao, line, log)
    code = {sid: k for k, sid in enumerate(dict.fromkeys(piece.structure.id for piece in pieces))}
    code = np.concatenate([piece.full(code[piece.structure.id]) for piece in pieces])
    return ao, shade.seen_lines(V, N, F, code, line, ~bones, solid, grid, fine)


def _shade_fine(pieces, ao, line, log):
    ends = np.cumsum([len(piece.V) for piece in pieces])[:-1]
    own = [item for item in zip(pieces, np.split(ao, ends), np.split(line, ends)) if item[0].fine]
    if not own:
        return
    lo, hi = (f(np.stack([f(piece.V, axis=0) for piece, *_ in own]), axis=0) for f in (np.min, np.max))
    reach = shade.DISTANCES[-1]
    beside = [p for p in pieces if (p.V.max(axis=0) > lo - reach).all() and (p.V.min(axis=0) < hi + reach).all()]
    tree, right = meshops.triangle_tree(*meshops.merge([(piece.V, piece.F) for piece in beside])), {}
    for piece, ao, line in own:
        side = piece.V[:, 0] <= 1e-9
        if piece.part in right:
            ao[:] = right[piece.part]
        else:
            ao[side] = shade.among(piece.V[side], piece.N[side], tree) ** AO_GAMMA
            if side.all():
                right[piece.part] = ao.copy()
            else:
                nearest = cKDTree(piece.V[side]).query(piece.V[~side] * [-1.0, 1.0, 1.0])[1]
                ao[~side] = ao[side][nearest]
        line[:] = 1.0
    fine = {piece.structure.id for piece, *_ in own}
    log(f"shaded by rays: {sum(len(piece.V) for piece, *_ in own)} vertices of {len(fine)} thin or small structures")


def _bound(skeleton, structures):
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


def _weights(structures, meshes, skeleton, log):
    bone_weights, field_ = rig.bone_weights(skeleton, meshes), skin.body_field(log)
    number = {sid: i for i, sid in enumerate(lattice.load_ids(), start=1)}
    binding, hinges = skeleton.config["binding"], skeleton.hinges
    others = [j for j in skeleton.eases if j not in hinges]
    holding = set(binding.get("hold", ()))
    if unknown := holding - {s.id for s in structures if s.layer == "bones"}:
        raise ValueError(f"binding.hold names no bone: {sorted(unknown)}")
    strings, outward, cuts = _bound(skeleton, structures)
    crooks = {skeleton.index(skeleton.joints(n)[0]): dict(at) for n, at in binding.get("crook", {}).items()}
    besides = {joint: set(at.pop("but", ())) for joint, at in crooks.items()}
    limb_of = skin._limbs(skeleton)
    soft, bones, keys, apart, limbs = [], [], [], {}, {}
    for s in structures:
        for key, V, F in meshes.get(s.id, ()):
            if s.layer == "bones":
                bones.append((V, F, bone_weights[(s.id, key)], s.paired, s.id in holding))
                continue
            limb = limbs[s.id] = field_.structure_limb[number[s.id]]
            W = field_.sample(V, skeleton.mirror, limb)
            if s.joints:
                W = skin.restrict(W, skin.allowed(skeleton, s), V)
            if s.id in cuts:
                W = skin.cut(W, V, skeleton, *cuts[s.id])
            if s.id in outward:
                W = skin.outward(W, V, skeleton, *outward[s.id])
            staged = skin.ease(skin.twist(W, V, skeleton), skeleton, others)
            if not strings.get(s.id, {}).get("evened", True):
                apart[(s.id, key)] = staged
                continue
            soft.append((V, F, staged, limb, field_.joined(V), s.paired))
            keys.append((s.id, key))
    unheld = [k for k, (sid, _) in enumerate(keys) if sid in outward]
    evened = dict(zip(keys, skin.smooth_together(soft, bones, skeleton.mirror, WEIGHT_SMOOTHING, unheld=unheld)))
    evened |= apart
    for name, spec in binding.get("strung", {}).items():
        parts = [((sid, key), V, F) for sid in spec.get("muscles", [name]) for key, V, F in meshes[sid]]
        given = np.concatenate([evened[part] for part, *_ in parts])
        W = strung.weights(skeleton, spec, [(V, F) for _, V, F in parts], given, meshes, bone_weights)
        evened |= _split(parts, W)
    flat = binding.get("laid", {})

    def carried_by(part, V):
        return np.tile(bone_weights[part], (len(V), 1)) if part in bone_weights else evened[part]

    del field_
    asked_of_skeleton = skeleton.names, skeleton.chains
    for name, spec in flat.get("sheets", {}).items():
        parts = [((sid, key), V, F) for sid in spec.get("muscles", [name]) for key, V, F in meshes[sid]]
        of = lambda ids: [(V, F, carried_by((sid, key), V)) for sid in ids for key, V, F in meshes[sid]]  # noqa: E731
        under, beside, over, follows = (of(spec.get(key, ())) for key in ("under", "beside", "over", "follows"))
        W = np.concatenate([evened[part] for part, *_ in parts])
        over_all = {}, *spec.get("poses", flat["poses"]), *spec.get("also", ())
        matrices = np.array([pose.matrices(skeleton, at) for at in over_all])
        bones_of = [*spec.get("begins", {}).get("from", ()), *(sid for end in spec["ends"] for sid in end["bones"])]
        ends = {sid: meshes[sid] for sid in bones_of}
        found = spec, [(V, F) for _, V, F in parts], W, under, ends, matrices, beside, over, follows
        search = functools.partial(laid.weights, skeleton, *found)
        W = kept.result(f"laid/{name}", search, *found, *asked_of_skeleton)
        evened |= _split(parts, W)
        log(f"laid over what is beneath: {name}, {len(W)} points in {len(matrices)} poses")
    rides = [_riding(name, flat, meshes, evened, carried_by, skeleton, log)
             for name, spec in flat.get("sheets", {}).items() if "rides" in spec]  # fmt: skip

    def finished(s, part, V, W):
        if s.layer == "bones":
            return skin.top_influences(np.tile(bone_weights[part], (len(V), 1)), skeleton.parents)
        for joint, at in crooks.items():
            if limbs[s.id] == limb_of[joint] and s.id not in besides[joint]:
                W = skin.folded(W, V, skeleton, joint, **at)
        W = skin.ease(W, skeleton, hinges)
        if s.joints and s.id not in strings:
            W = skin.restrict(W, skin.allowed(skeleton, s), V)
        return skin.top_influences(W, skeleton.parents)

    parts = [(s, (s.id, key), V) for s in structures for key, V, _ in meshes.get(s.id, ())]
    ridden = {part: W for ride in rides for part, W in ride.items()}
    now = evened | ridden
    return {part: finished(s, part, V, now.get(part)) for s, part, V in parts}, {
        part: finished(s, part, V, evened[part]) for s, part, V in parts if part in ridden
    }


def _riding(name, flat, meshes, evened, carried_by, skeleton, log):
    spec = flat["sheets"][name]
    rides, covers = spec["rides"], flat["sheets"][spec["rides"]["beneath"]]
    drawn_up = {}, *flat["poses"], *spec.get("also", ()), *rides["poses"]
    alone = [{j: {"elevation": at[j]["elevation"]} for j in ("shoulder", "scapula") if "elevation" in at.get(j, {})}
             for at in drawn_up]  # fmt: skip
    lifted = np.array([sum(at["elevation"] for at in only.values()) for only in alone], float)
    matrices, lifts = (np.array([pose.matrices(skeleton, at) for at in every]) for every in (drawn_up, alone))
    pieces = lambda ids: [((sid, key), V, F) for sid in ids for key, V, F in meshes[sid]]  # noqa: E731
    parts, cover = pieces([name]), pieces(covers["muscles"])
    beneath = lambda sheet: [(V, F, carried_by(part, V)) for part, V, F in pieces(sheet["under"])]  # noqa: E731
    given, upon = np.concatenate([evened[part] for part, *_ in parts]), [(V, F, evened[part]) for part, V, F in cover]
    asked = spec, [(V, F) for _, V, F in parts], given, beneath(spec), upon, matrices, lifts, lifted
    names = skeleton.names, skeleton.chains
    W = kept.result(f"laid/{name} riding", functools.partial(laid.riding, skeleton, *asked), *asked, *names)
    now = _split(parts, W)
    under = [*beneath(covers), *((V, F, now[part]) for part, V, F in parts)]
    ends = {sid: meshes[sid] for end in covers["ends"] for sid in end["bones"]}
    given = np.concatenate([evened[part] for part, *_ in cover])
    carried = [skeleton.names[j].removesuffix("_r") for j in np.flatnonzero(given.max(axis=0) > 1e-3)]
    over = covers | rides["settles"] | {"joints": list(dict.fromkeys([*covers["joints"], *carried]))}
    asked = over, [(V, F) for _, V, F in cover], given, under, ends, matrices
    settle = functools.partial(laid.weights, skeleton, *asked)
    W = kept.result(f"laid/{rides['beneath']} settled", settle, *asked, *names)
    log(f"the edge of {name} rides on {rides['bone']}, {len(matrices)} poses; {rides['beneath']} settled over it")
    return now | _split(cover, W)


def _assemble(log):
    structures, meshes, skeleton = catalog.load(), lattice.load_meshes(), rig.build()
    with parallel.threads(1) as pool:
        shaded = pool.submit(_shaded, log)
        weights, not_ridden = _weights(structures, meshes, skeleton, log)
        ao, line = shaded.result()
    instances, pieces = _pieces(structures, meshes)
    moving = []
    for piece in pieces:
        joints, own = weights[piece.part]
        if piece.instance.side == "l":
            joints = np.where(own > 0, skeleton.mirror[joints], 0).astype(np.uint16)
        moving.append((piece.V, piece.N, piece.F, joints, own))
    opened = [pose.matrices(skeleton, spec) for spec in skeleton.config["opened"]]
    ao = np.minimum(ao + np.concatenate(shade.freed(moving, opened)), 1) * (1 - BORDER_STRENGTH * line)

    model = Model(skeleton, instances=instances)
    for piece in pieces:
        if piece.instance.side == "r" and piece.part in not_ridden:
            assert piece.structure.id not in model.not_ridden, "one mesh a muscle"
            model.not_ridden[piece.structure.id] = piece.V, *not_ridden[piece.part]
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
