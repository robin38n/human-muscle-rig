"""The cover of the full model: the skin over it, the subcutaneous fat beneath, the hair, layers of their own (ADR 44).

Skin and fat come out of the steps of cover_steps.py: the surface of the skin (cover_skin.py), its weights
(cover_weights.py), both layers fitted over the model (cover_fat.py), their light and morphs (cover_light.py). Here the
faces of the skin are cut along the borders of eyes, lips, brows, nails and scalp, which have cells of their own, and
the layers are made of all that. The fat is a closed shell for each of its depots (subcutis.depots), cut along smooth
borders between segments; eyes, lips, ears, nails and the tip of the nose have none beneath. The hair is a third layer
that stands on the skin (hair.py).

They take no part in the motion: placing the figure, its holds, balance, the carried motion and the checks of the four
layers do not see them.
"""

import dataclasses
import pickle
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix, diags, identity, vstack

from . import (
    catalog,
    closed,
    cover_steps,
    detail,
    hair,
    lite,
    meshops,
    model,
    morphs,
    parallel,
    plain,
    shade,
    skin,
    subcutis,
)
from .cover_fat import _cut_faces
from .cover_light import FAR_SHADE, LIGHT
from .cover_skin import _diffuse, _edges, _lattice, _right, _symmetric, _unit
from .cover_weights import _beneath
from .paths import BODY

FAIR = {"eyebrows": 20, "lips": 8}  # rounds of evening out a border's points along it, 6 for the others
FADES = (0.0, 0.5, 1.0)  # shares of the way over which the hair thins out at which lines run round it
HAIR_EDGE = 0.006  # metres: longer edges are halved there
EVEN = {"eyebrows": 0.0025, "lips": 0.0012}  # metres over which they are evened out before, with their single hairs


@dataclasses.dataclass
class Cover(model.Model):
    covered: dict = dataclasses.field(default_factory=dict)  # {structure the fat hides at rest: the depots over it}


def build(log=print, body=BODY):
    """The cover of a body as build/ holds it: a `Cover` with the layers `fat` and `skin` and their structures,
    made anew from the step on that used something that has changed (cover_steps.py)."""
    stored, *_ = cover_steps.run(log, body)
    return pickle.loads(stored.read_bytes())


def head(log=print, body=BODY):
    """The head without a face of a body (plain.py), made and kept with the cover."""
    _, stored, _ = cover_steps.run(log, body)
    return pickle.loads(stored.read_bytes())


def _store():
    cover, quiet = _assemble(cover_steps.taken("fat"), cover_steps.taken("light"), print)
    skin = cover.layers["skin"]
    for path, made in zip(cover_steps.files(), (cover, quiet, (skin.V, skin.F))):
        path.write_bytes(pickle.dumps(made, protocol=pickle.HIGHEST_PROTOCOL))


# ------------------------------------------------------------------------------------------------- the layers


def _influences(V, W, skeleton):
    """Keep the same four influences on mirrored points even when several joints have equal weights."""
    mirror = closed.mirror_map(V)
    midline = mirror == np.arange(len(V))
    return skin.mirrored_influences(W, mirror, (V[:, 0] > 0) & ~midline, midline, skeleton)


def _shell(outer, inner, F, outside, inside):
    """Join the two fitted surfaces along the depot rim. Returns vertices, normals, faces and source indices."""
    used, faces = meshops.shell_faces(F)
    Vs = np.concatenate([outer[used], inner[used]])
    Ns = np.concatenate([outside[used], -inside[used]])
    return Vs, Ns, faces, np.concatenate([used, used])


def _marked(V, F, by_id):
    """The skin cut along the borders of what has a colour of its own (detail.marks), and along lines within the hair's
    edge so that it passes evenly into its colour: (B, faces, the cell of each, how far the points have that
    colour (hair.share))."""
    grown = hair.share(_right(V))
    fades = np.unique(F[(grown[F].max(axis=1) > 0) & (grown[F].min(axis=1) < 1)])
    _, F, pairs = meshops.refine(V, F, np.isin(np.arange(len(V)), fades), HAIR_EDGE, pairs=True)
    halves = np.full(pairs.size, 0.5), (np.arange(len(pairs)).repeat(2), pairs.ravel())
    B = vstack([identity(len(V)), coo_matrix(halves, (len(pairs), len(V)))]).tocsr()
    cell = np.full(len(F), by_id["skin"].cell)
    for name, on in (("skin_head", "skin"), ("lips", "skin_head"), ("eyebrows", "skin_head"), ("nails", "skin"),
                     ("eye_front", "skin_head"), ("iris_front", "eye_front"),
                     ("pupil_front", "iris_front")):  # fmt: skip
        P = B @ V
        inside = P[:, 1] - plain.seam() if name == "skin_head" else detail.marks(_right(P))[name]
        if name in EVEN:  # hairs and creases of the source's meshes
            inside = _diffuse(P, F, inside, EVEN[name])
            inside = (inside + inside[closed.mirror_map(P)]) / 2
        inside = np.round(inside, 8)  # so that twins on a border fall on the same side of it
        more, F, owner, source = _cut_faces(P, F, np.column_stack([np.zeros(len(inside)), inside]))
        own = (owner == 1) & (cell[source] == by_id[on].cell)
        B, cell = more @ B, np.where(own, by_id[name].cell, cell[source])
        if name != "skin_head":  # its border is level as it is
            B = _faired(B @ V, F, own, len(P), FAIR.get(name, 6)) @ B
    head, grown = by_id["skin_head"].cell, hair.share(_right(B @ V))
    grown[np.setdiff1d(np.arange(len(grown)), F[cell == head])] = -1
    for level in FADES:
        P, before = B @ V, len(grown)
        more, F, owner, source = _cut_faces(P, F, np.column_stack([np.zeros(before), np.round(grown - level, 8)]))
        grown, cell = more @ grown, cell[source]
        grown[before:] = level
        if level == 0:
            cell = np.where((owner == 1) & (cell == head), by_id["scalp"].cell, cell)
        B = _faired(more @ P, F, owner == 1, before, FAIR["lips"]) @ more @ B
    return B, F, cell, np.clip(grown, 0, 1)


def _faired(P, F, own, before, rounds):
    """Points by points: the points of a new border, those of `P` from `before` on, evened out along it as far as no
    face turns over. `own`: the faces on its inner side."""
    count = len(P)
    E, face = _edges(F)
    inner = np.unique(np.sort(E[own[face]], axis=1) @ [count, 1])
    outer = np.unique(np.sort(E[~own[face]], axis=1) @ [count, 1])
    i, j = divmod(np.intersect1d(inner, outer), count)
    new = (i >= before) & (j >= before)
    i, j = np.r_[i[new], j[new]], np.r_[j[new], i[new]]
    beside = coo_matrix((np.ones(len(i)), (i, j)), shape=(count, count)).tocsr()
    degree = np.asarray(beside.sum(axis=1)).ravel()
    line = degree == 2  # not where borders meet or end
    step = diags(np.where(line, 0.5, 1.0)) + diags(np.where(line, 0.25, 0.0)) @ beside
    even = identity(count, format="csr")
    for _ in range(rounds):
        even = step @ even
    share, Q = np.ones(count), even @ P
    normal = lambda A: _unit(np.cross(A[F[:, 1]] - A[F[:, 0]], A[F[:, 2]] - A[F[:, 0]]))  # noqa: E731
    was = normal(P)
    for _ in range(12):
        moved = P + share[:, None] * (Q - P)
        bad = np.einsum("ij,ij->i", normal(moved), was) < 0.6
        if not bad.any():
            break
        share[np.unique(F[bad])] *= 0.5
    else:
        share[np.unique(F[bad])] = 0
    return diags(share) @ even + diags(1 - share)


def _assemble(done, shown, log):
    """The cover and the head without a face, from the finished skin and fat (cover_fat.py) and their light and morphs
    (cover_light.py)."""
    body, m = lite.Body(), model.build(log)
    skeleton, V, F, W, n, (B, Fc, depot), gland = m.skeleton, done.V, done.F, done.W, done.n, done.depots, done.gland
    lit, shading, moves, light, inward = shown.lit, shown.shading, shown.moves, shown.light, shown.inward
    _, N = _symmetric(V, F)
    by_id = {s.id: s for s in catalog.load() if s.layer in catalog.COVER}

    def layer(name, V, N, F, joints, weights, cells, occlusion):
        log(f"{name}: {len(F)} triangles, {len(V)} vertices")
        return model.Layer(name, V.astype(np.float32), N.astype(np.float32), model.uv_for(cells, occlusion),
                           joints, weights, F.astype(np.uint32), cells, occlusion)  # fmt: skip

    out = Cover(skeleton)
    turned = (lit != N).any(axis=1)
    parts = _fat_shells(F, B, Fc, depot, done.outer, done.inner, by_id, gland, log, (B @ lit, B @ turned > 0))
    fat = np.concatenate([p[3] + off for p, off in zip(parts, np.cumsum([0] + [len(p[1]) for p in parts[:-1]]))])
    source = np.concatenate([p[4] for p in parts])  # points of the cut skin; the gland's are its first, the vertices
    joints, weights = _influences(B @ V, B @ W, skeleton)
    out.layers["fat"] = layer("fat", np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
                              fat, joints[source], weights[source],
                              np.concatenate([np.full(len(p[1]), p[0].cell, np.uint16) for p in parts]),
                              (B @ shading)[source].astype(np.float32))  # fmt: skip
    under = out.layers["fat"]  # its points stay as deep under the skin, along the way in that the morphs turn
    deep = np.einsum("ij,ij->i", (B @ V)[source] - under.V, _unit(B @ n)[source])[:, None, None]
    faces_out = np.sign(np.einsum("ij,ij->i", under.N, (B @ lit)[source]))[:, None, None]
    under.morphs = morphs.of_layer(skeleton, _at(B, moves)[source] - deep * _at(B, inward)[source],
                                   faces_out * _at(B, light)[source])  # fmt: skip
    marks, faces, cell, grown = _marked(V, F, by_id)
    cut = marks @ V, faces, cell, marks @ W, marks @ shading
    morphed = _at(marks, moves), _at(marks, light)
    out.layers["skin"] = _skin_layer(*cut, by_id, skeleton, layer, (marks @ lit, marks @ turned > 0), grown, morphed)
    log(f"fat: {sum(meshops.volume(p[1], p[3]) for p in parts) * 1e3:.1f} litres in all")
    out.instances = [model.Instance(s.id, s, s.cell, "m", len(Fs)) for s, _, _, Fs, _ in parts]
    out.covered = coverage(m, out)
    log(f"the fat hides {len(out.covered)} of the full model's {len(m.instances)} structures at rest")
    if gland is not None:  # inside the breast: the chest's fat hides it
        out.covered["mammary_gland"] = ["subcutaneous_fat_chest"]

    def beneath_(V, F, N):
        return _beneath(V, F, N, closed.mirror_map(V), m, np.zeros(len(V), bool))

    def light(P, n, V, F):
        return LIGHT + (1 - LIGHT) * shade.among(P, n, meshops.triangle_tree(V, F), FAR_SHADE, 96)

    def influences(V, W):
        return _influences(V, W, skeleton)

    tools = SimpleNamespace(layer=layer, beneath=beneath_, influences=influences, light=light)
    quiet = plain.build(body, _lattice(body), m, *cut, morphed, by_id, tools)
    out.layers["hair"] = _hair_layer(*cut[:4], quiet.layers["head_skin"], by_id, skeleton, layer)
    cells = np.concatenate([la.cell[la.F[:, 0]] for la in (out.layers["skin"], out.layers["hair"])])
    out.instances += [model.Instance(s.id, s, s.cell, "m", int((cells == s.cell).sum())) for s in by_id.values()
                      if s.layer != "fat"]  # fmt: skip
    return out, quiet


def _at(cut, values):
    """Values (n, ...) of a mesh's points at those of the mesh cut from it."""
    return (cut @ values.reshape(len(values), -1)).reshape(-1, *values.shape[1:])


def _fat_shells(F, B, Fc, depot, outer, inner, by_id, gland, log, lit):
    """[(structure, vertices, normals, faces, the points of the cut skin they lie under)] of the fat's structures.
    `lit`: normals of the cut skin's points, and which of them take these (unfold.lit)."""
    # Cut the fitted triangles themselves. Offsetting a new point along an interpolated normal can turn a
    # narrow triangle inside out. Compute normals before the cut so they match across depot boundaries.
    outside, inside = (_relit(_unit(B @ meshops.vertex_normals(surface, F)), *lit) for surface in (outer, inner))
    outer, inner = B @ outer, B @ inner
    parts = []
    for k, (sid, _) in enumerate(subcutis.depots()):
        if not (depot == k).any():
            raise RuntimeError(f"{sid}: no face of the skin lies over it")
        Vs, Ns, Fs, source = _shell(outer, inner, Fc[depot == k], outside, inside)
        assert meshops.edge_stats(Fs) == (0, 0), sid
        parts.append((by_id[sid], Vs, Ns, Fs, source))
        log(f"{sid}: {meshops.volume(Vs, Fs) * 1e3:.2f} litres, {(depot == k).sum()} faces under the skin")
    if gland is not None:
        top, bottom, faces = gland
        Vs, Ns, Fs, source = _shell(top, bottom, faces, _unit(meshops.vertex_normals(top, F)),
                                    _unit(meshops.vertex_normals(bottom, F)))  # fmt: skip
        assert meshops.edge_stats(Fs) == (0, 0), "mammary_gland"
        parts.append((by_id["mammary_gland"], Vs, Ns, Fs, source))
    return parts


def _relit(normals, lit, turned):
    """Normals of which those of the points `turned` are `lit`'s."""
    return np.where(turned[:, None], _unit(lit), normals)


def _skin_layer(P, faces, cell, W, shading, by_id, skeleton, layer, lit, grown, morphed):
    """The skin's layer from its faces as cut by colour (_marked). Along a border of two colours the points are there
    twice; the eye's face meets the lids at an edge, so that each side keeps its own normals. `lit` as `_fat_shells`
    takes it, `grown` as _marked gives it; `morphed`: what the morphs add to the points and to their normals."""
    joints, weights = _influences(P, W, skeleton)
    normals = np.zeros((2, len(P), 3))
    eye = np.isin(cell, [by_id[sid].cell for sid in ("eye_front", "iris_front", "pupil_front")])
    for side, mine in enumerate((~eye, eye)):
        n = np.cross(P[faces[mine, 1]] - P[faces[mine, 0]], P[faces[mine, 2]] - P[faces[mine, 0]])
        for corner in range(3):
            np.add.at(normals[side], faces[mine, corner], n)
    key, corners = np.unique(faces.ravel() * 1000 + np.repeat(cell, 3), return_inverse=True)
    point, cells = key // 1000, (key % 1000).astype(np.uint16)
    on_eye = np.isin(cells, cell[eye])
    N = _unit(np.where(on_eye[:, None], normals[1][point], normals[0][point]))
    N = _relit(N, lit[0][point], lit[1][point])
    sid = _names(cells, by_id)
    tone = detail.tones(P, faces, point, sid, N, shading[point], grown, skeleton)
    made = layer("skin", P[point], N, corners.reshape(-1, 3), joints[point], weights[point], cells,
                 tone.astype(np.float32))  # fmt: skip
    made.morphs = morphs.of_layer(skeleton, *(values[point] for values in morphed))
    return made


def _names(cells, by_id):
    """The structure of each palette cell of an array."""
    names = {s.cell: sid for sid, s in by_id.items()}
    found, which = np.unique(cells, return_inverse=True)
    return np.array([names[int(c)] for c in found])[which.reshape(-1)]


def _hair_layer(P, faces, cell, W, head, by_id, skeleton, layer):
    """The hair on the skin as cut by colour (hair.py); `head`: the layer of the head's skin without a face."""
    smooth = head.V.astype(np.float64), head.F.astype(np.int64)
    V, N, F, weights, sid, tone = hair.grown(P, faces, _names(cell, by_id), W, smooth, skeleton)
    cells = np.array([by_id[s].cell for s in sid], np.uint16)
    return layer("hair", V, N, F, *skin.top_influences(weights, skeleton.parents), cells, tone.astype(np.float32))


def _depots(cover):
    """The fat drawn in solid view. The gland stays inside the chest depot."""
    fat = cover.layers["fat"]
    ids = {sid for sid, _ in subcutis.depots()}
    cells = [s.cell for s in cover.instances if s.id in ids]
    return dataclasses.replace(fat, F=fat.F[np.isin(fat.cell[fat.F[:, 0]], cells)])


def coverage(m, cover):
    """{structure of the full model: [the fat's structures over it]} for those the fat hides at rest: rays from every
    direction (rays.DIRECTIONS) meet none of their faces before the fat, and every vertex has fat between it and
    the nearest skin. In solid view omit a structure while all its depots are shown (INTEGRATION "Skin and fat")."""
    inner = list(m.layers.values())
    fat = _depots(cover)
    seen = bare(fat, inner, m.skeleton)
    order = [sid for sid, _ in subcutis.depots()]
    depot_of_cell = {s.cell: s.id for s in cover.instances if s.id in order}
    skin = cover.layers["skin"]
    surface, depots = meshops.triangle_tree(skin.V, skin.F), meshops.triangle_tree(fat.V, fat.F)
    instance_of_cell = {inst.cell: inst.id for inst in m.instances}
    out, start = {}, 0
    for layer in inner:
        F = layer.F.astype(np.int64)
        cells, shown = layer.cell[F[:, 0]], seen[start : start + len(F)]
        start += len(F)
        for cell in np.unique(cells):
            mine = cells == cell
            if int(cell) not in instance_of_cell or shown[mine].any():  # a patch's cell, or seen past the fat
                continue
            # A different layer can hide a bare structure, e.g. the head hides the skull. Trace only the
            # local path out to the skin so a depot across a gap cannot take credit for covering it.
            over = set()
            for v in layer.V[np.unique(F[mine])]:
                point, _, _, distance = surface.find_nearest(v)
                face = depots.ray_cast(v, np.asarray(point) - v, distance)[2]
                if face is None:
                    break
                over.add(depot_of_cell[fat.cell[fat.F[face, 0]]])
            else:
                out[instance_of_cell[int(cell)]] = sorted(over, key=order.index)
    return out


# ------------------------------------------------------------------------------------------------- measures


def _posed(layers, matrices):
    """One mesh of the layers posed by skin matrices: (vertices, faces, the layer of each face)."""
    from . import pose

    V = np.concatenate([pose.skinned(la, matrices) for la in layers])
    offsets = np.cumsum([0] + [len(la.V) for la in layers][:-1])
    F = np.concatenate([la.F.astype(np.int64) + off for la, off in zip(layers, offsets)])
    return V, F, np.concatenate([np.full(len(la.F), k) for k, la in enumerate(layers)])


def through(over, beneath, matrices, bare=None, step=None):
    """(rays whose first face is one of the layers `beneath` or one of `over`'s from behind, rays that meet the figure)
    over the directions an app views from (rays.VIEWED), posed by skin matrices: what shows through or past the layer
    `over`, and where it is folded through itself. Faces of `beneath` in `bare` (a mask over all of theirs) do not
    count: what `over` leaves bare at rest."""
    from . import rays

    V, F, layer = _posed([over, *beneath], matrices)
    counted = layer > 0
    if bare is not None:
        counted[layer > 0] &= ~bare
    shown = hit = 0
    for d in rays.DIRECTIONS[rays.VIEWED]:
        face, behind = rays.first_hits(V, F, d, step or rays.STEP)
        shown += int((counted[face] | (behind & (layer[face] == 0))).sum())
        hit += len(face)
    return shown, hit


def bare(over, beneath, skeleton):
    """Mask of the faces of `beneath` that rays meet before `over` at rest, from every direction (rays.DIRECTIONS):
    what the layer leaves bare, as the fat leaves hands, feet and head."""
    from . import rays

    identity = np.tile(np.eye(4), (len(skeleton.names), 1, 1))
    V, F, layer = _posed([over, *beneath], identity)
    met = np.zeros(len(F), bool)
    for d in rays.DIRECTIONS:
        face, _ = rays.first_hits(V, F, d, rays.SEEN_STEP)
        met[face] = True
    return met[layer > 0]


def drawn_under_fat(m, cover, patches=(), shown=None):
    """The full model's layers as an app draws them with the fat's structures `shown` (default all): without those
    of its structures that the shown ones hide (cover.covered) and the patches cut into them (`patches`: dicts with
    cell and covering)."""
    shown = set(shown if shown is not None else (s for s, _ in subcutis.depots()))
    owner = {inst.cell: inst.id for inst in m.instances} | {p["cell"]: p["covering"] for p in patches}
    hidden = [cell for cell, sid in owner.items() if sid in cover.covered and set(cover.covered[sid]) <= shown]
    out = []
    for layer in m.layers.values():
        F = layer.F[~np.isin(layer.cell[layer.F[:, 0]], hidden)]
        out.append(dataclasses.replace(layer, F=F))
    return out


def measure(m, cover, frames, patches=()):
    """{frame: (share of the rays that meet the skin from behind first, folded through itself, as nothing else is
    drawn under it; the same for the fat, or a structure of the full model it does not hide where it covers it at
    rest)} in frames {name: local rotations}. `patches`: those cut into `m` (drawn_under_fat)."""
    from . import pose

    inner = drawn_under_fat(m, cover, patches)
    fat = _depots(cover)
    left = bare(fat, inner, m.skeleton)

    def one(q):
        matrices = pose.skin_matrices(m.skeleton, pose.world_matrices(m.skeleton, q))
        skin_ = through(cover.layers["skin"], [], matrices)
        fat_ = through(fat, inner, matrices, left)
        return tuple(a / max(b, 1) for a, b in (skin_, fat_))

    return dict(zip(frames, parallel.tmap(one, list(frames.values()))))


def drawn_out(skin, matrices):
    """What a pose, given by skin matrices, does to the skin: the shares of its area at rest that it draws out to over
    twice and to over three times their length, and of what is seen of it from the directions an app views from
    (rays.VIEWED) the shares lit as if it looked over 60 degrees elsewhere than it does, and met from its inside."""
    from . import pose, rays

    V, F = skin.V.astype(np.float64), skin.F.astype(np.int64)
    P, N = pose.skinned(skin, matrices), pose.morphed(skin, matrices)[1]
    area, most = meshops.face_areas(V, F), meshops.stretches(V, P, F)[:, 0]
    turns = np.einsum("nk,nkij->nij", skin.weights, matrices[skin.joints][:, :, :3, :3])  # as a viewer turns a normal
    lit = _unit(_unit(np.einsum("nij,nj->ni", turns, N))[F].sum(axis=1))
    looks = _unit(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]))
    askew = (lit * looks).sum(axis=1) < 0.5
    seen, inside = (
        np.concatenate(a) for a in zip(*(rays.first_hits(P, F, d, rays.STEP) for d in rays.DIRECTIONS[rays.VIEWED]))
    )
    stretched = (float(area[most > times].sum() / area.sum()) for times in (2, 3))
    return *stretched, float(askew[seen].mean()), float(inside.mean())
