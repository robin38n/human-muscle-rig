"""The third step of the cover (cover_steps.py): skin and fat fitted over the model (ADR 44).

The skin takes its relief, the fat is divided into its depots (subcutis.depots) along smooth borders, both layers are
fitted into the room there is, her breasts rise, and the finished skin gets its weights.

The targets for the skin and fat come from measurements at some eighty points (rig/subcutis.yaml). The outline rounds
out where the layers need more space, on head, hands and feet only as far as the skin itself needs. In tight folds the
fat thins to what fits over the underlying structures.
"""

import functools
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import (
    breast,
    cover_steps,
    detail,
    drape,
    form,
    generate,
    lite,
    meshops,
    model,
    morphs,
    relief,
    skin,
    subcutis,
    unfold,
)
from .cover_skin import (
    FINE_BLEND,
    FINE_MARGIN,
    MARGIN,
    MIN_FAT,
    SLIM,
    UNCROSS,
    WIDE,
    _apart,
    _Beneath,
    _diffuse,
    _edges,
    _lattice,
    _neighbour_mean,
    _right,
    _symmetric,
    _under,
    _unit,
    _wanted,
)
from .cover_weights import THIN_SKIN, raised

FURROWS = 0.006  # metres over which it is evened out how deep a furrow may go
# metres along the skin over which the relief of one segment passes into the next one's, and over which the chest's ends
# below its lower border: that lies where the abdomen begins
PASSES, CHEST = 0.02, 0.03
FACE_CLEAR = 0.0003  # leave room for both surfaces to round to the compressed GLB's position grid
THIN_BODY = 0.0012  # and the skin of the body where two folds of it lie close together
RISE = 0.002  # metres by which the finer skin rises at most over a muscle that its fat's faces would cut
FEATHER = 0.5  # the fat's thickness over the distance from its edge
BARE_ROUND = 0.012  # metres round eyes, lips and nose where the fat ends rather than that the skin rises over it
OWN = 0.93  # share of its depth that a point of a layer keeps from the nearest place of the skin
# share of her fat that her outline makes room for wherever it goes by her measures: with none, a trace of it lay over
# the hip bones and beside the sacrum, where it is to be 6 to 8 mm thick; for all of it her waist would grow by 3 cm
OWN_ROOM = 0.64
# radii of a breast up to which the fat is the chest's, before the border is evened out, which brings it 0.15 nearer:
# the gland reaches to its edge and crossed the wall between chest and abdomen
OWNS = 1.3
# metres that a point goes at most so that the faces themselves lie in that light: creases stay; and what going there
# costs beside a face that lies off it: a metre as much as one in so many metres
BUMP, STAYS = 0.001, 0.04
PIECE = 40  # faces: a piece of a depot smaller than this goes to the depot round it
BORDER = 0.015  # metres of the skin over which the depots' shares are evened out: how round their borders run


def _store():
    cover_steps.leave("fat", _made(cover_steps.taken("skin"), cover_steps.taken("weights"), print))


# ------------------------------------------------------------------------------------------------- faces and relief


def _wide(V, F, fine):
    """How far a point of the skin lies among wide faces, 0 to 1; what is `fine` does not."""
    i, j = _edges(F)[0].T
    longest = np.zeros(len(V))
    np.maximum.at(longest, i, np.linalg.norm(V[i] - V[j], axis=1))
    wide = np.clip((longest - WIDE[0]) / (WIDE[1] - WIDE[0]), 0, 1) * ~fine
    return _diffuse(V, F, wide, WIDE[1]) * ~fine


def _calmed(V, F, N, fine, width):
    """The normals N evened over `width` metres of the surface where its faces are wide, or the light shows them and not
    the body's form: more and smaller faces only show more of its small bumps."""
    return _unit(_diffuse(V, F, N, np.sqrt(2) * width * _wide(V, F, fine)))


def _calm(V, F, N, mirror, fine, width):
    """The skin with its points moved along their normals N, by up to BUMP, so that its faces lie as `_calmed` lights
    them: RealityKit takes no normals for a mesh on joints but works them out from the posed surface."""
    across = np.tile(_unit(_calmed(V, F, N, fine, width)[F].sum(axis=1)), (3, 1))
    i, j = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).T
    row, span, area = np.arange(len(i)), V[i] - V[j], meshops.face_areas(V, F)
    counts = np.sqrt(np.tile(area, 3)) / np.maximum(np.linalg.norm(span, axis=1), 1e-5)
    rises = [np.einsum("ij,ij->i", across, a) * counts for a in (N[i], N[j], span)]
    asked = coo_matrix((np.r_[rises[0], -rises[1]], (np.r_[row, row], np.r_[i, j])), shape=(len(i), len(V))).tocsr()
    size = np.bincount(F.ravel(), np.repeat(area / 3, 3), len(V))
    out = spsolve((asked.T @ asked + diags(size / STAYS**2)).tocsc(), -asked.T @ rises[2])
    out = BUMP * np.tanh((out + out[mirror]) / 2 / BUMP) * _wide(V, F, fine)
    return V + _apart(V, F, N, out, mirror)[:, None] * N


def _ahead(V, F, N, far=0.02):
    """Metres from the points of a skin along their ways out N to the skin before them, in the armpit the other side of
    its fold; endless where there is none within `far`."""
    tree = meshops.triangle_tree(V, F)
    off = [tree.ray_cast(v + 1e-6 * n, n, far)[3] for v, n in zip(V, N)]
    return np.array([np.inf if d is None else d for d in off])


def _by_segment(V, F, segment, shown, key):
    """What `shown` (`relief` in rig/subcutis.yaml) says of the segments, passing evenly from one into the next."""
    said = [shown.get(name, shown["others"]).get(key, 0) for name in subcutis.SEGMENTS]
    chest, abdomen = (subcutis.SEGMENTS.index(name) for name in ("chest", "abdomen"))
    front = segment == chest
    value = _diffuse(V, F, np.array(said, float)[np.where(front, abdomen, segment)], PASSES)
    reach = np.clip(_diffuse(V, F, front.astype(float), CHEST) / 0.2, 0, 1)
    return value + reach**2 * (3 - 2 * reach) * (said[chest] - value)


def _relief(V, F, N, segment, forms, source, shown, own):
    """The relief that a skin (V, F) with the ways out N is to take: metres that its points rise, those of the short
    forms among them, and what the normals lose by these. `forms`: the short ones of the source's skin and of the muscle
    beneath, as strong as there; `source`: that skin (relief.Source); `own`: her breasts, which have none."""
    (rise, tilt), (muscle, slope) = forms
    many, much, whole = (_by_segment(V, F, segment, shown, key) for key in ("short", "beneath", "whole"))
    asked = short = many * rise + much * muscle
    tilt = many[:, None] * tilt + much[:, None] * slope
    if whole.any():
        off, alike = source.over(V, N)
        trunk = np.isin(segment, [subcutis.SEGMENTS.index(name) for name in subcutis.TRUNK])
        sure = trunk * alike * np.clip((relief.SURE[1] - np.abs(off)) / (relief.SURE[1] - relief.SURE[0]), 0, 1)
        off = off - relief.level(functools.partial(_diffuse, V, F), sure, off)
        asked = short + whole * (alike * off - rise)
    if own:
        foot = breast.footprint(V, own, np.ones(len(V), bool))
        beside = np.where(foot["front"], np.clip((foot["s"] - 1) / 0.3, 0, 1), 1.0)
        asked, short, tilt = asked * beside, short * beside, tilt * beside[:, None]
    return asked, short, tilt


# ------------------------------------------------------------------------------------------------- room of the layers


def _clear_faces(V, n, dermis, thick, thinnest, fine, still, F, covered, mirror, beneath, mean):
    """A triangle can cut across a muscle even if all three vertices clear it. For each crossing, shift its
    corners by the height of the protruding tissue above the triangle's plane. Take small steps as the plane
    itself turns. Compress the fat first, then the skin down to its `thinnest`, then move both layers together where
    they are already very thin, but not the vertices `still`. Returns (the skin, the vertices of faces that still
    cross)."""
    faces, was = F[covered[F].any(axis=1)], V
    i, j = _edges(F)[0].T
    # near the features the finer skin gives way less and less
    most = np.where(fine, RISE * np.clip(cKDTree(V[still]).query(V)[0] / 0.012, 0, 1), np.inf)
    moved = np.zeros(len(V))
    for _ in range(9):
        inner = V - n * (dermis + thick + FACE_CLEAR)[:, None]
        pairs = np.asarray(meshops.triangle_tree(inner, faces).overlap(beneath.tree), dtype=np.int64).reshape(-1, 2)
        over, under = faces[pairs[:, 0]], beneath.faces[pairs[:, 1]]
        if not len(pairs):
            break
        a, b, c = inner[over].transpose(1, 0, 2)
        normal = _unit(np.cross(b - a, c - a))
        height = np.einsum("ijk,ik->ij", beneath.points[under] - a[:, None], normal).max(axis=1)
        shift = np.zeros(len(V))
        np.maximum.at(shift, over, (height + 0.0002)[:, None])
        shift = np.minimum(np.maximum(shift, shift[mirror]), 0.0012)
        for layer, least in ((thick, MIN_FAT), (dermis, np.minimum(thinnest, dermis))):
            taken = np.minimum(shift, layer - least)
            layer -= taken
            shift -= taken
        for _ in range(4):  # a rise of the finer skin runs out over a centimetre or two
            round_ = np.zeros(len(V))
            np.maximum.at(round_, i, shift[j])
            shift = np.where(fine, np.maximum(shift, 0.7 * round_), shift)
        moved = moved + np.where(fine, (shift + mean @ shift) / 2, shift)
        moved = np.minimum(np.maximum(moved, moved[mirror]), most)
        V = was + n * moved[:, None]
    stuck = np.zeros(len(V), bool)
    stuck[over] = True
    if (~(still | fine)[over]).all(axis=1).any():
        raise RuntimeError("Insufficient clearance beneath the fat after fitting")
    for _ in range(UNCROSS):  # and where the skin has now grown into itself it goes back
        crossing = meshops.crossing(V, F)
        if not len(crossing):
            break
        stuck[crossing] = stuck[mirror[crossing]] = True
        V = np.where(stuck[:, None], was, V)
    return (V + V[mirror] * [-1, 1, 1]) / 2, stuck | stuck[mirror]


def _keep_apart(V, F, n, dermis, thick, fine, covered, mirror):
    """Thin both layers, in place, where a finger or a toe is too slim for them, so that what is laid in from its sides
    and its tip does not meet: no point of a layer may lie nearer to any other place of the skin than to its own."""
    skin = meshops.triangle_tree(V, F)
    for k in np.flatnonzero(fine & covered & (V[:, 0] <= 0)):
        for least, layer, over in ((THIN_SKIN, dermis, 0.0), (MIN_FAT, thick, None)):
            above = dermis[k] if over is None else over
            for _ in range(16):
                depth = above + layer[k]
                near = skin.find_nearest(V[k] - n[k] * depth)[3]
                if near > OWN * depth or layer[k] <= least:
                    break
                layer[k] = max((near + depth) / 2 - above - 1e-5, least)
    left = V[:, 0] > 0
    for layer in (dermis, thick):
        layer[left] = layer[mirror[left]]
    faces = F[covered[F].all(axis=1)]
    a, b, c = V[faces].transpose(1, 0, 2)
    out = _unit(np.cross(b - a, c - a))
    for _ in range(40):  # and no face may turn over where the skin bends more sharply than a layer is thick
        turned = np.zeros(0, int)
        for layer, least, depth in ((dermis, THIN_SKIN, dermis), (thick, MIN_FAT, dermis + thick)):
            a, b, c = (V - n * depth[:, None])[faces].transpose(1, 0, 2)
            bent = np.unique(faces[np.einsum("ij,ij->i", _unit(np.cross(b - a, c - a)), out) < 0.35])
            bent = bent[fine[bent] & (layer[bent] > least)]
            layer[bent] = np.maximum(layer[bent] * 0.85, least)
            turned = np.r_[turned, bent]
        if not len(turned):
            break


def _raised(V, F, N, lift, mean, mirror):
    """The skin raised by `lift` along its smoothed normals, nowhere by more than a fifth of the way to the skin across
    a gap, and not so far that two toes grow into each other."""
    surface = meshops.triangle_tree(V, F)
    directions = _unit(N + mean @ N)
    for k in np.flatnonzero(lift > 0):
        n = directions[k]
        gap = surface.ray_cast(V[k] + 1e-5 * n, n, 5 * lift[k])[3]
        if gap is not None:
            lift[k] = min(lift[k], 0.20 * gap)
    lift = np.minimum(lift, mean @ lift)
    lift = np.minimum(lift, lift[mirror])
    for _ in range(UNCROSS):
        raised = V + directions * lift[:, None]
        raised = (raised + raised[mirror] * [-1, 1, 1]) / 2
        crossing = meshops.crossing(raised, F)
        if not len(crossing):
            return raised
        lift[crossing] = np.where(lift[crossing] > 1e-4, 0.4 * lift[crossing], 0)
        lift = np.minimum(lift, lift[mirror])
    raise RuntimeError(f"The skin crosses itself at {(raised[crossing[:5]] * 1000).round(1).tolist()} mm")


def _fit(V, F, wanted, covered, fine, still, slim, beneath):
    """Fit the two layers over the actual triangles of the model, before cutting the depots. `slim`: 0 to 1, how far the
    skin of the body may give way to what is beneath, as it does at the end of the armpit's fold, where the source's
    muscles leave little between them. Returns the skin, the way in from every vertex, the thickness there of the skin
    and of the fat under it, and where there is no room for it."""
    mean = _neighbour_mean(V, F)
    mirror, N = _symmetric(V, F)
    dermis, fat = wanted
    thinnest = np.where(fine, THIN_SKIN, dermis - slim * np.maximum(dermis - THIN_SKIN, 0))
    gives = fine | (slim > 0)
    if not covered.all():  # it runs out thin towards its edges
        fat = np.minimum(fat, MIN_FAT + FEATHER * cKDTree(V[~covered]).query(V)[0])
    margin = np.where(fine, FINE_MARGIN, MARGIN - slim * (MARGIN - FINE_MARGIN))

    # Share a local shortage across the neighbouring skin. Two facing surfaces can each take less than half
    # the gap, so growing the fat cannot seal a fold or weld the thighs together. The form of head, hands and feet is
    # the source's own: there the skin rises only as far as the thinnest layers need, until they have it.
    # That of a body with an outline of its own keeps its measures but where they leave less than OWN_ROOM of its fat.
    asked = np.maximum((OWN_ROOM if form.spec() else 1) * (fat - slim * (fat - MIN_FAT)), MIN_FAT)
    least = thinnest + np.where(fine, MIN_FAT, asked) + margin
    room = beneath.room(V)
    for turn in range(5):
        shortage = np.maximum(0, least - np.minimum(room, room[mirror]))
        shortage[~covered] = 0
        if turn:
            shortage[~fine] = 0
        if shortage.max() < 5e-5:
            break
        V = _raised(V, F, N, _diffuse(V, F, shortage, np.where(fine, 0.008, 0.02)), mean, mirror)
        room = beneath.room(V)
    room = np.minimum(room, room[mirror])
    thinned = np.clip(room - MIN_FAT - margin, thinnest, dermis)
    dermis = np.where(gives, np.minimum(thinned, _diffuse(V, F, thinned, FINE_BLEND)), dermis)
    thick = np.clip(room - dermis - margin, MIN_FAT, np.maximum(fat, MIN_FAT))
    _, N = _symmetric(V, F)
    # Smooth the inset directions over sharp changes of curvature so the inner surface does not turn over.
    n = N
    for _ in range(3):
        n = _unit(n + mean @ n)
    _keep_apart(V, F, n, dermis, thick, fine, covered, mirror)
    V, stuck = _clear_faces(V, n, dermis, thick, thinnest, fine, still, F, covered, mirror, beneath, mean)
    return V, n, dermis, thick, stuck


def _log_room(depth, dermis, fat, segment, covered, log):
    """Compare fitted thickness with the target and the clearance to the nearest model triangle."""
    for _, segments in subcutis.depots():
        for k in segments:
            sel = (segment == k) & covered
            name = subcutis.SEGMENTS[k]
            free = depth[sel] - dermis[sel] - fat[sel]
            wanted = subcutis.literature_fat(name)
            log(
                f"{name:9s} skin {np.median(dermis[sel]) * 1e3:.2f} mm, fat {np.mean(fat[sel]) * 1e3:5.2f} "
                f"({np.percentile(fat[sel], 5) * 1e3:.1f} to {np.percentile(fat[sel], 95) * 1e3:.1f}"
                f"{f', target {wanted:.2f}' if wanted else ''}), negative clearance at {(free < 0).mean():.2%}"
            )


def _breasts(V, F, N, W, outer, inner, mirror, m, own, log):
    """Raise her skin and the fat's outer face into breasts as deep as `own` asks, give what lies over the ribs their
    weights and find the gland inside. Returns (skin, the fat's outer face, weights, (gland's outer face, its inner
    face, its faces), how much of its weights every point has from the ribs so)."""
    skeleton = m.skeleton
    arm = np.flatnonzero(skin._limbs(skeleton) == 1 + list(skeleton.config["limbs"]).index("upper_arm"))
    left = np.flatnonzero(V[:, 0] > 0)
    trunk = W[:, arm].sum(axis=1) < 0.5
    trunk[left] = trunk[mirror[left]]  # alike on both sides, where the weights of a vertex at the armpit differ
    d = breast.directions(V, F, N, own)
    target, before = breast.depth_target(own), breast.bust(V, F, trunk, own)
    room = np.linalg.norm(outer - inner, axis=1) - MIN_FAT
    place, breadth = own, own["breadth"] * np.ptp(V[:, 1])
    for _ in range(8):  # it rises outwards: its foot goes so far in that the bust points come to stand at their breadth
        foot = breast.footprint(V, place, trunk)
        chest = np.maximum(breast.filled(V, F, d, foot), -np.maximum(room, 0))  # taken off no further than fat allows
        projection = breast.calibrate(V + d * chest[:, None], F, d, foot, trunk, own, target)
        raised = V + d * (chest + breast.heights(foot, projection))[:, None]
        off = breast.apart(raised, foot) - breadth
        if abs(off) < 0.0005:
            break
        place = place | {"breadth": place["breadth"] - off / np.ptp(V[:, 1])}
    share = breast.weight_share(foot)
    raised[left] = raised[mirror[left]] * [-1, 1, 1]  # alike on both sides, to the last bit
    outer = outer + (raised - V)  # the fat's face rises with the skin; its inner face stays at the muscles
    W = W * (1 - share)[:, None] + breast.carried(V, m, foot, own) * share[:, None]
    after = breast.bust(raised, F, trunk, own)
    top, bottom, faces, volume, whole = breast.gland(raised, inner, F, foot, own)
    for face in (top, bottom):
        face[left] = face[mirror[left]] * [-1, 1, 1]
    feet = place["breadth"] * np.ptp(V[:, 1])
    log(f"breasts: bust points {(breadth + off) * 1000:.1f} mm apart, risen from places {feet * 1000:.1f} mm apart")
    log(f"breasts: projection {projection * 1000:.1f} mm for a bust {target * 1000:.1f} mm deep; bust depth "
        f"{before[0] * 1000:.1f} -> {after[0] * 1000:.1f} mm, tape {before[1] * 1000:.1f} -> {after[1] * 1000:.1f} mm; "
        f"each {whole / 2e-6:.0f} cm3 over the muscles, {(meshops.volume(raised, F) - meshops.volume(V, F)) / 2e-6:.0f}"
        f" raised; each gland {volume / 2e-6:.0f} cm3 ({volume / whole:.0%})")  # fmt: skip
    return raised, outer, W, (top, bottom, faces), share, breast.held(foot)


# ------------------------------------------------------------------------------------------------- the depots


def _neighbours(F, n):
    """The three faces across the edges of every face of a closed mesh with `n` vertices: (faces, 3)."""
    E, face = _edges(F)
    key = E[:, 0] * n + E[:, 1]
    order = np.argsort(key)
    across = order[np.searchsorted(key[order], E[:, 1] * n + E[:, 0])]
    return face[across].reshape(-1, 3)


def _face_mirror(F, mirror, n):
    """Index of every face's mirror image."""
    key = lambda faces: (lambda s: (s[:, 0] * n + s[:, 1]) * n + s[:, 2])(np.sort(faces, axis=1))  # noqa: E731
    own = key(F)
    order = np.argsort(own)
    return order[np.searchsorted(own[order], key(mirror[F]))]


def _depot_faces(body, V, F, mirror, seg, tight, bare):
    """The depot (index into subcutis.depots(), -1 none) of every face of the skin's mesh by the segment beneath it,
    with stray faces and pieces smaller than PIECE given to the depot round them, alike on both sides. No fat lies under
    the vertices `bare` nor, where that is more than a small piece, under the `tight` ones, which leave it no room."""
    of_segment = np.full(len(subcutis.SEGMENTS), -1)
    for k, (_, segs) in enumerate(subcutis.depots()):
        of_segment[segs] = k
    centre = V[F].mean(axis=1)
    normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    depot = of_segment[_under(body, centre, normal, seg)]
    depot[tight[F].any(axis=1)] = -1
    near = _neighbours(F, len(V))
    for _ in range(3):  # a face whose neighbours agree on another depot takes theirs
        a, b, c = depot[near].T
        depot = np.where(a == b, a, np.where(b == c, b, np.where(a == c, a, depot)))
    for _ in range(4):  # pieces too small to stand alone
        changed = False
        for k in np.unique(depot):
            mine = depot == k
            rows = np.repeat(np.flatnonzero(mine), 3)
            cols = near[mine].ravel()
            inside = depot[cols] == k
            graph = coo_matrix((np.ones(inside.sum()), (rows[inside], cols[inside])), shape=(len(F), len(F)))
            _, piece = connected_components(graph, directed=False)
            sizes = np.bincount(piece[mine], minlength=piece.max() + 1)
            for p in np.flatnonzero((sizes > 0) & (sizes < PIECE)):
                faces = np.flatnonzero(mine & (piece == p))
                around = depot[near[faces].ravel()]
                around = around[around != k]
                if len(around):
                    depot[faces] = np.bincount(around + 1).argmax() - 1
                    changed = True
        if not changed:
            break
    depot[bare[F].any(axis=1)] = -1
    twin = _face_mirror(F, mirror, len(V))
    left = V[F].mean(axis=1)[:, 0] > 0
    depot[left] = depot[twin[left]]
    return depot


def _cut_faces(V, F, share):
    """Faces cut where the largest shares of their corners are equal: (B, faces, the owner of each, the face it comes
    from). `share` (vertices by owners): a vertex belongs to the owner of its largest share, and a face whose corners
    belong to two or three is cut between them, so that a border runs across the faces and not along their edges; an
    owner so meets itself nowhere at a point. B (sparse, points by vertices) gives the cut's points from the vertices,
    the vertices first. Mirror images are cut alike, so that a further cut finds them alike too."""
    n = len(share)
    E = np.sort(_edges(F)[0], axis=1)
    E = E[meshops.unique_rows(E)[0]]
    owner = share.argmax(axis=1)
    cross = E[owner[E[:, 0]] != owner[E[:, 1]]]  # edges between two owners: cut where their shares are equal
    i, j = cross.T
    gap = lambda v: share[v, owner[i]] - share[v, owner[j]]  # noqa: E731
    t = np.clip(gap(i) / np.maximum(gap(i) - gap(j), 1e-12), 0.05, 0.95)
    key = i * n + j
    order = np.argsort(key)

    def point(a, b):
        """The cut's point on the edge (a, b)."""
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        return n + order[np.searchsorted(key[order], lo * n + hi)]

    m = n + len(cross)
    rows = np.r_[np.arange(n), np.arange(n, m), np.arange(n, m)]
    B = coo_matrix((np.r_[np.ones(n), 1 - t, t], (rows, np.r_[np.arange(n), i, j])), shape=(m, n)).tocsr()
    a, b, c = owner[F].T
    number = np.arange(len(F))
    one = (a == b) & (b == c)
    faces, labels, source = [F[one]], [a[one]], [number[one]]
    # two owners: the odd corner with its two points, and what is left of the face divided along the shorter diagonal
    two = ~one & ((a == b) | (b == c) | (a == c))
    rotated = np.where((a == b)[:, None], F[:, [2, 0, 1]], np.where((a == c)[:, None], F[:, [1, 2, 0]], F))[two]
    o, p, q = rotated.T
    op, oq = point(o, p), point(o, q)
    P = B @ V
    to_q, to_p = np.linalg.norm(P[op] - V[q], axis=1), np.linalg.norm(P[oq] - V[p], axis=1)
    right = V[o, 0] + V[p, 0] + V[q, 0] <= 0  # a mirror image runs the other way round: so does the choice in a tie
    first = np.where(np.abs(to_q - to_p) < 1e-9, right, to_q < to_p)[:, None]
    faces += [np.stack([o, op, oq], 1), np.where(first, np.stack([op, p, q], 1), np.stack([op, p, oq], 1)),
              np.where(first, np.stack([op, q, oq], 1), np.stack([p, q, oq], 1))]  # fmt: skip
    labels += [owner[o], owner[p], owner[p]]
    source += [number[two]] * 3
    # three owners: each corner's two halves of the triangle up to its middle
    three = ~one & ~two
    a3, b3, c3 = F[three].T
    ab, bc, ca = point(a3, b3), point(b3, c3), point(c3, a3)
    g = m + np.arange(len(a3))  # the middle of the three points
    for corner, first, second in ((a3, ab, ca), (b3, bc, ab), (c3, ca, bc)):
        faces += [np.stack([corner, first, g], 1), np.stack([corner, g, second], 1)]
        labels += [owner[corner], owner[corner]]
        source += [number[three]] * 2
    B = vstack([B, (B[ab] + B[bc] + B[ca]) / 3]).tocsr()
    return B, np.concatenate(faces), np.concatenate(labels), np.concatenate(source)


def _smooth_borders(V, F, depot, mirror, never=None):
    """The skin's faces cut along smooth borders between the depots: (B, faces, the depot of each face, -1 none), as
    `_cut_faces`. Each depot's share of the faces round a vertex is evened out over BORDER metres of the skin; no depot
    reaches the vertices `never`."""
    n = len(V)
    share = np.zeros((n, len(subcutis.depots()) + 1))
    np.add.at(share, (F.ravel(), np.repeat(depot + 1, 3)), 1.0)
    share = _diffuse(V, F, share / share.sum(axis=1, keepdims=True), BORDER)
    left = np.flatnonzero(V[:, 0] > 0)
    share[left] = share[mirror[left]]  # alike on both sides
    if never is not None:
        share[never] = np.eye(share.shape[1])[0]
    B, faces, labels, _ = _cut_faces(V, F, share)
    return B, faces, labels - 1


def _uncrossed(V, F, n, dermis, thick, fine, depot, stuck, mirror, log):
    """Thin both layers, in place, wherever the shells of the depots cross each other, themselves or the skin; under
    vertices where they do so at their thinnest there is no fat, as under those `stuck` before. Returns the skin cut
    between depots (`_smooth_borders`)."""
    count, least = len(V), np.where(fine, THIN_SKIN, THIN_BODY)

    def between():
        return _smooth_borders(V, F, np.where(stuck[F].any(axis=1), -1, depot), mirror, stuck)

    cut = between()
    for _ in range(UNCROSS):
        B, faces, owner = cut
        outer, inner = B @ (V - n * dermis[:, None]), B @ (V - n * (dermis + thick)[:, None])
        points, shells, source = [V], [F], [np.arange(count)]
        for k in np.unique(owner[owner >= 0]):
            used, walls = meshops.shell_faces(faces[owner == k])
            shells.append(walls + sum(map(len, points)))
            points.append(np.concatenate([outer[used], inner[used]]))
            source.append(np.r_[used, used])
        points, shells, source = np.concatenate(points), np.concatenate(shells), np.concatenate(source)
        _, first, same = np.unique(points, axis=0, return_index=True, return_inverse=True)  # depots share their walls
        crossing = meshops.crossing(points[first], same.reshape(-1)[shells], np.arange(len(shells)) >= len(F))
        if not len(crossing):
            if stuck.any():
                log(f"no fat under {stuck.sum()} vertices more, where it has no place")
            return cut
        near = np.unique(B[source[np.isin(same.reshape(-1), crossing)]].indices)
        near = np.unique(np.r_[near, mirror[near]])
        lost = near[(thick[near] <= MIN_FAT) & (dermis[near] <= least[near]) & ~stuck[near]]
        thick[near] = np.maximum(thick[near] * 0.6, MIN_FAT)
        dermis[near] = np.maximum(dermis[near] * 0.85, least[near])
        if len(lost):
            stuck[lost] = True
            cut = between()
    raise RuntimeError(f"The fat still crosses at {(points[first][crossing[:5]] * 1000).round(1).tolist()} mm")


def _made(cut, weights, log):
    """The finished skin (V, F) and by its points: its weights W, the ways in `n`, what the short forms `rise` and
    `tilt` it by, how far it is `held` (_breasts), and the faces `outer` and `inner` of the fat under it; also the skin
    cut between the `depots` (_cut_faces), and the `gland`. `cut`, `weights`: what the steps before left."""
    body = lite.Body()
    m = model.build(log)
    skeleton, own, beneath = m.skeleton, breast.spec(), _Beneath(m)
    seg = subcutis.segments(body.grid, body.part, body.parts, body.label, m.structure_limb, skeleton)
    F, fine, free, segment, forms = cut.F, cut.fine, cut.free, cut.segment, cut.forms
    V, W, laid = weights.V, weights.W, weights.laid
    shown = subcutis.load()["relief"][skeleton.body]
    mirror, N = _symmetric(V, F)
    V = _calm(V, F, N, mirror, fine, subcutis.load()["light"][skeleton.body] / 1000)
    mirror, N = _symmetric(V, F)
    rise, tilt = np.zeros(V.shape), np.zeros(V.shape)
    if forms.source:
        dermis, fat = _wanted(V, F, segment, fine, skeleton)
        asked, short, tilt = _relief(V, F, N, segment, forms(V, N), forms.source, shown, own)
        asked = (asked + asked[mirror]) / 2
        down = beneath.room(V) - dermis - _by_segment(V, F, segment, shown, "leaves") * fat
        down = _diffuse(V, F, np.maximum(np.minimum(down, down[mirror]), 0), FURROWS)
        # the fold of the armpit stays open, by a limit that does not jump from point to point
        up = np.clip((_ahead(V, F, N) - unfold.APART) / 2, 0, dermis + fat)
        up, (i, j) = np.minimum(up, up[mirror]), _edges(F)[0].T
        least = up.copy()
        np.minimum.at(least, i, up[j])
        up = np.minimum(up, np.maximum(_diffuse(V, F, least, FURROWS), 0))
        taken = _apart(V, F, N, asked * relief.within(asked, down, up), mirror)
        share = taken / np.where(asked == 0, 1, asked)
        V, rise, tilt = V + taken[:, None] * N, (share * short)[:, None] * N, share[:, None] * tilt
        mirror, N = _symmetric(V, F)
    bare, round_ = detail.bare(_right(V)), detail.bare(_right(V), BARE_ROUND)
    wanted = _wanted(V, F, segment, fine, skeleton)
    room = beneath.room(V)
    tight = round_ & (np.minimum(room, room[mirror]) < THIN_SKIN + MIN_FAT + FINE_MARGIN)
    faces = _depot_faces(body, V, F, mirror, seg, tight, bare)
    # the head's fat ends where the head without a face does, which can take its place (plain.py)
    head, neck = ([sid for sid, _ in subcutis.depots()].index(f"subcutaneous_fat_{part}") for part in ("head", "neck"))
    either = np.isin(faces, (head, neck))
    faces[either] = np.where(generate.over_chin(_lattice(body), V[F[either]].mean(axis=1)), head, neck)
    if own:  # the breast's fat is the chest's, also below the sternum
        foot = breast.footprint(V, own, np.ones(len(V), bool))
        inside = (foot["s"][F] < OWNS).all(axis=1) & foot["front"][F].all(axis=1)
        faces[inside] = [sid for sid, _ in subcutis.depots()].index("subcutaneous_fat_chest")
    B, Fc, depot = _smooth_borders(V, F, faces, mirror)
    del body, seg
    covered = np.isin(np.arange(len(V)), Fc[depot >= 0])
    fold = cKDTree(np.concatenate([cut.apex, cut.narrow]))
    slim = np.where(fine, 0, np.clip(1 - fold.query(_right(V))[0] / SLIM, 0, 1))
    V, n, dermis, thick, stuck = _fit(V, F, wanted, covered, fine, round_ | (cut.part == 5), slim, beneath)
    B, Fc, depot = _uncrossed(V, F, n, dermis, thick, fine, faces, stuck, mirror, log)
    covered = np.isin(np.arange(len(V)), Fc[depot >= 0])
    sunk = np.maximum(-(rise * n).sum(axis=1), 0)  # the furrow of the belly's middle deepens the navel by as much
    into = covered * np.clip(detail.navel(V, n)[0] - sunk, 0, np.maximum(thick - MIN_FAT, 0))
    V, thick = V - n * into[:, None], thick - into  # the fat behind the navel gives way
    outer = V - n * dermis[:, None]
    inner = outer - n * thick[:, None]
    _log_room(beneath.room(V), dermis, thick, segment, covered, log)
    mirror, N = _symmetric(V, F)
    gland, held = None, np.zeros(len(V))
    if own:
        flat = V
        V, outer, W, gland, ribs, held = _breasts(V, F, N, W, outer, inner, mirror, m, own, log)
        mirror, N = _symmetric(V, F)
        free = free & (ribs < 1)  # what goes wholly with the ribs; at its border the skin gives way evenly
        over = F[(np.linalg.norm(V - flat, axis=1) > breast.STANDS)[F].all(axis=1)]
        laid = raised(m, V, F, W, weights.thick, over)  # over them as well
    W = morphs.remixed(V, F, W, free, held, mirror, skeleton, functools.partial(_diffuse, V, F), log)
    W = drape.fitted(V, F, W, _diffuse(V, F, W, drape.REACH), mirror, m, free, log, drape.AGAIN, laid, weights.thick)
    return SimpleNamespace(V=V, F=F, W=W, fine=fine, n=n, rise=rise, tilt=tilt, held=held, outer=outer, inner=inner,
                           depots=(B, Fc, depot), gland=gland)  # fmt: skip
