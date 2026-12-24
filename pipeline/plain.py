"""The head without a face, for apps that want a quiet figure (ADR 45): a lay figure's head on the same skeleton, in a
file of its own, that takes the place of what makes the face.

Two layers: `head`, the smooth form of the lighter model's head (generate.head), closed, for the figure of muscles and
for the fat; and `head_skin`, the same form as skin, which runs on into the skin of the neck along the border of the
structure `skin_head`. catalog/skin.yaml says under `plain` what they stand for; an app hides that while it shows one
of the two.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import catalog, closed, detail, generate, graft, lite, meshops, model, morphs, rays, voxel

LAYERS = ("head", "head_skin")
HOLD = 0.3  # how firmly the plain form stays as it is where it passes into the neck, beside what bending it costs


def replaced(instances):
    """The ids of the structures the plain head stands for, among `instances`."""
    spec = detail.spec()["plain"]["replaces"]
    if unknown := set(spec["structures"]) - {s.id for s in catalog.load()}:
        raise ValueError(f"plain: no structure {sorted(unknown)[0]!r}")
    return [i.id for i in instances if i.structure.group in spec["groups"] or i.structure.id in spec["structures"]]


def seam():
    """The height at which the skin of the head begins: a little under the jaw's lowest point."""
    return detail.cuts()["head"][0] + detail.spec()["plain"]["seam"] / 1000 * detail.scale("tibia")


def _form(grid, mask, triangles):
    """The surface of a solid on the right half of the lattice, both sides, smoothed as the head is and decimated."""
    room = 8  # voxels round it, but at the midline, for the smoothing and so that the surface closes
    mask = np.pad(mask, ((room, 0), (room, room), (room, room)))
    grid = voxel.Grid(tuple(int(lo) - room for lo in grid.lo), mask.shape, grid.h)
    everywhere = (tuple(slice(0, n) for n in mask.shape), np.ones(mask.shape, np.float32), lite.SMOOTH_HEAD)
    V, F = closed.surface(grid, mask, [everywhere], lambda *_: None)
    every = np.ones(len(V), bool)
    V, F = closed.repaired(*closed.collapse(V, F, triangles / len(F), every))
    return closed.relaxed(V, F, closed.mirror_map(V), every[: len(V)]), F


def _line(V, F):
    """The open border of a right half's faces off the midline, in order along them."""
    edges = meshops.rim(F, len(V))
    after = dict(edges[(V[edges, 0] < 0).any(axis=1)].tolist())
    line = [min(set(after) - set(after.values()))]
    while line[-1] in after:
        line.append(after[line[-1]])
    if len(line) != len(after) + 1:
        raise RuntimeError("The border of the skin of the head does not run once round")
    return np.array(line)


def _both_sides(V, F):
    """A right half and its mirror image: (vertices, the half's first and in its order, faces, likewise, the vertex of
    the half that each mirrors)."""
    off = np.flatnonzero(V[:, 0] != 0)
    twin = np.arange(len(V))
    twin[off] = len(V) + np.arange(len(off))
    of = np.r_[np.arange(len(V)), off]
    return np.concatenate([V, V[off] * [-1, 1, 1]]), np.concatenate([F, twin[F][:, ::-1]]), of


def _laplacian(F, n):
    """The mean of every vertex's neighbours less its own value, as a matrix."""
    i, j = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0).T
    A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    return diags(1 / np.maximum(np.bincount(np.r_[i, j], minlength=n), 1)) @ A - identity(n, format="csr")


def _eased(L, P, free, hold):
    """The points `P` with those of `free` moved so that the surface bends least for `L`, each held where it is as
    firmly as `hold` says."""
    out = P.copy()
    A = L.T @ L
    b = hold[free][:, None] * P[free] - A[free][:, ~free] @ P[~free]
    out[free] = spsolve((A[free][:, free] + diags(hold[free])).tocsc(), b)
    return out


def _settled(L, values, free):
    """`values` with those at the vertices `free` solved for `L` to give none there."""
    out = np.array(values, float)
    out[free] = spsolve(L[free][:, free].tocsc(), -(L[free][:, ~free] @ out[~free])).reshape(out[free].shape)
    return out


def _off(P, line):
    """Metres from the points of a line."""
    dense = np.concatenate([line[:-1] + t * np.diff(line, axis=0) for t in np.arange(0, 1, 0.1)] + [line[-1:]])
    return cKDTree(dense).query(P)[0]


def _plain_skin(body, lat, line):
    """The right half of the plain head's surface from a little off the `line` up where the skin of the neck ends, and
    its border in order: the source's skin under the chin, the smooth form above."""
    size, y, g = detail.spec()["plain"], seam(), body.grid
    above, _ = generate.above_chin(lat)
    grid, mask = body.solids["head"]
    occ = body.inside & ~above
    occ[tuple(np.argwhere(mask).T + np.subtract(grid.lo, g.lo)[:, None])] = True
    low = int(np.searchsorted(g.centers(1), y - 0.02))
    neck = np.hypot(g.centers(0)[:, None], g.centers(2)[None] - detail.cuts()["head"][2][2]) < 0.13
    occ = occ[:, low:] & neck[:, None]
    occ[:, :2] = False
    window = voxel.Grid((int(g.lo[0]), int(g.lo[1]) + low, int(g.lo[2])), occ.shape, g.h)
    V, F = meshops.weld(*meshops.clip_halfspace_x(*_form(window, occ, size["triangles"])), tol=1e-6)
    V[np.abs(V[:, 0]) < 1e-6, 0] = 0.0
    # cut as far off the line all round, under the chin too, where it runs far behind the front: at the height's place
    off = np.where(V[:, 1] > y, 1, -1) * _off(V, line)
    V, F, border, _ = graft.cut(np.column_stack([V[:, 0], off, V[:, 2], V[:, 1]]), F, size["gap"] / 1000, True,
                                lambda P: np.ones(len(P), bool))  # fmt: skip
    return V[:, [0, 3, 2]], F, border


def _head_skin(body, lat, V, F, head, W, shading, morphed, skeleton, light):
    """The skin of the plain head as (V, normals, F, weights, shading, what its morphs add). `V, F, W, shading`: the
    skin as cut by colour, of whose faces `head` are those it stands for; `morphed`: what the morphs add to its points
    and to their normals; `light` turns what stands open into shading."""
    y, size = seam(), detail.spec()["plain"]
    right = V[F].mean(axis=1)[:, 0] < 0
    line = _line(V, F[right & ~head])
    Vp, Fp, other = _plain_skin(body, lat, V[line])
    # the skin of the neck goes on under it, so that form, normals and weights run on over the seam
    along, centre = V[line], V[line].mean(axis=0)
    neck = right & ~head & (V[F][:, :, 1] > y - 0.04).all(axis=1)
    neck &= (np.hypot(V[F][:, :, 0], V[F][:, :, 2] - centre[2]) < 0.12).all(axis=1)
    used, below = np.unique(F[neck], return_inverse=True)
    below = below.reshape(-1, 3)
    P = np.concatenate([V[used], Vp])
    line, other = np.searchsorted(used, line), other + len(used)
    strip = graft._strip(P, line, other[::-1], False)
    T = np.concatenate([below, Fp + len(used), strip])
    P[np.abs(P[:, 0]) < 1e-9, 0] = 0.0
    P, T, of = _both_sides(P, T)
    patch = np.tile(np.arange(len(T) // 2) >= len(below), 2)
    given = of < len(used)
    near = _off(np.c_[-np.abs(P[:, 0]), P[:, 1:]], along) / (size["blend"] / 1000)
    free = ~given & (near < 1)
    L = _laplacian(T, len(P))
    P = _eased(L, P, free, HOLD * near**2)  # neither a step nor a fold where the two forms meet
    twins = np.flatnonzero(of != np.arange(len(P)))  # the left half, the right one's mirror image to the last bit
    P[np.setdiff1d(np.arange(twins[0]), of[twins]), 0] = 0.0
    P[twins] = P[of[twins]] * [-1, 1, 1]
    weights = np.zeros((len(P), W.shape[1]))
    weights[:, skeleton.index("head")] = 1
    weights[given] = W[used[of[given]]]
    left = given & (P[:, 0] > 0)
    weights[left] = weights[left][:, skeleton.mirror]
    weights = _settled(L, weights, free)
    weights[twins] = weights[of[twins]][:, skeleton.mirror]
    N = meshops.vertex_normals(P, T)
    turn = np.where(given[:, None], meshops.vertex_normals(V, F)[used[np.minimum(of, len(used) - 1)]], 0.0)
    turn[left, 0] *= -1
    N = N + _settled(L, np.where(given[:, None], turn - N, 0.0), free)  # at the border the neck's own
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    there = cKDTree(V).query(P[given])[1]  # what the morphs of raised arms do to the neck runs out over it
    gains = [np.zeros((len(P), *values.shape[1:])) for values in morphed]
    for gain, values in zip(gains, morphed):
        gain[given] = values[there]
        gain[:] = _settled(L, gain.reshape(len(P), -1), free).reshape(gain.shape)
    own, faces = np.unique(T[patch], return_inverse=True)
    shade_ = np.zeros(len(P))
    shade_[own] = light(P[own], N[own], P, T)
    step = np.where(given, shading[used[np.minimum(of, len(used) - 1)]] - shade_, 0.0)
    shade_ = shade_ + _settled(L, step, free)
    return P[own], N[own], faces.reshape(-1, 3), weights[own], shade_[own], [gain[own] for gain in gains]


def build(body, lat, m, V, F, cell, W, shading, morphed, by_id, tools):
    """The plain head as a model.Model with the layers LAYERS on the skeleton of `m`. `V, F, cell, W, shading`: the
    skin as cover.py cuts it by colour, `morphed` what its morphs add (morphs.fitted); `by_id` its structures;
    `tools` what cover.py gives its own layers: `layer` makes one, `beneath` weights from what lies under it,
    `influences` keeps four of them, `light` shades."""
    skeleton = m.skeleton
    out = model.Model(skeleton)
    head = next(s for s in catalog.load() if s.id == "head")
    size = detail.spec()["plain"]
    Vh, Fh = _form(*body.solids["head"], size["triangles"])
    Nh = meshops.vertex_normals(Vh, Fh)
    weights = tools.beneath(Vh, Fh, Nh)
    gone = set(replaced(m.instances))
    gone = {i.cell for i in m.instances if i.id in gone}
    points, *_, faces = rays.joined(m)
    cells = np.concatenate([la.cell for la in m.layers.values()])
    faces = faces[~np.isin(cells[faces[:, 0]], list(gone))]  # the neck shades it, not the face it stands for
    open_ = tools.light(Vh, Nh, np.concatenate([Vh, points]), np.concatenate([Fh, faces + len(Vh)]))
    out.layers["head"] = tools.layer("head", Vh, Nh, Fh, *tools.influences(Vh, weights),
                                     np.full(len(Vh), head.cell, np.uint16), open_.astype(np.float32))  # fmt: skip
    over = [s.cell for s in by_id.values() if s.layer == "skin" and s.id in size["replaces"]["structures"]]
    Vs, Ns, Fs, weights, open_, gains = _head_skin(
        body, lat, V, F, np.isin(cell, over), W, shading, morphed, skeleton, tools.light
    )
    skin = by_id["skin"]
    out.layers["head_skin"] = tools.layer("head_skin", Vs, Ns, Fs, *tools.influences(Vs, weights),
                                          np.full(len(Vs), skin.cell, np.uint16), open_.astype(np.float32))  # fmt: skip
    out.layers["head_skin"].morphs = morphs.of_layer(skeleton, *gains)
    out.instances = [model.Instance(head.id, head, head.cell, "m", len(Fh)),
                     model.Instance(skin.id, skin, skin.cell, "m", len(Fs))]  # fmt: skip
    return out