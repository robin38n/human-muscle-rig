"""A region of the figure made ready to be moved: whole muscles in cages, fixed, joined and beside each other (ADR 46).

The tissue is told by four numbers, of which only the ratios shape it: nothing but the bones drives it, so the shear
stiffness MU sets the size of the forces and not the form. Forces are therefore no estimate of what a muscle pulls.
"""

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .. import meshops, pose, stretch
from . import anatomy, apart, cage, cells, equilibrium, fibres, law, measure, touch

SIDE = 0.008  # metres, cubes of the cages
# Pa and ratios to it; technical choices, none of them measured on this figure
MU = 1000.0  # shear stiffness of the muscle's matrix
FIBRE = 5.0  # pull of the muscle's passive fibres
TENDON_MATRIX, TENDON_FIBRE = 5.0, 200.0  # a tendon beside the muscle: far stiffer, yet not by the thousand of a body
BULK = 60.0  # against a change of volume; 1 % of it costs what a shear of some 80 % does
LOOSE = 0.05  # share of that which each tetrahedron keeps by itself
REACH = 0.0003  # metres from which on surfaces are pressed apart, less where they lie closer at rest
CLEAR = 0.012  # metres of a muscle that stay free between points fixed to bones that move against each other
BRIDGE = 0.03  # metres between two parts of a muscle up to which a tendon is taken to have been lost there


@dataclass
class Region:
    system: equilibrium.System
    names: list  # the soft structures, in the order of the system's bodies
    bones: list
    half: anatomy.Half
    cages: dict
    fibres: dict
    apart: apart.Apart
    unclear: dict = field(default_factory=dict)  # {(body, body): points whose contact is left out, as they still cross}
    bridges: dict = field(default_factory=dict)  # {structure: [metres of each gap a tendon was put into]}

    def matrices(self, spec):
        """What takes the region's bones from rest to a pose given as in rig/motion/."""
        return self.half.bone_matrices(self.bones, pose.matrices(self.half.skeleton, spec))

    def shapes(self, r):
        """(S, a) of the elements with the muscles shortened to the shares `r` {structure: 0 to 1} of their length."""
        made = [_material(self.cages[n], self.fibres[n], r.get(n, 1.0))[:2] for n in self.names]
        return tuple(np.ascontiguousarray(np.concatenate(parts)) for parts in zip(*made))


def _material(own, way, r=1.0):
    """(S, a, k, bulk, loose) of the elements of a cage. Only the muscle's share is shortened, and only where the
    direction is clear."""
    w, m = way.tendon, way.direction
    m = np.where(way.clear[..., None], m, [1.0, 0.0, 0.0])
    active = np.where(way.clear, r, 1.0)
    S = law.matrix((1 - w) * MU, m, active) + (w * TENDON_MATRIX * MU)[..., None, None] * np.eye(3)
    a = np.stack([m / active[..., None], m], axis=2)
    k = np.stack([(1 - w) * FIBRE * MU, w * TENDON_FIBRE * MU], axis=2) * way.clear[..., None]
    volume = np.maximum(own.filled.sum(1), 1e-300)
    mu = ((1 - w) + w * TENDON_MATRIX) * MU
    bulk = BULK * (own.filled * mu).sum(1) / volume
    return S, a, k, bulk, LOOSE * bulk


def _closest(on, V, reach):
    """Of every point half its distance from what it may touch, at most `reach`: at rest nothing presses."""
    out = np.full(len(V), reach)
    for kind, pairs in zip((touch.FACE, touch.EDGE), touch.near(on, V, 2.5 * reach)[:2]):
        d = touch.distances(kind, V, pairs) * 0.45
        for k in range(4):
            np.minimum.at(out, pairs[:, k], d)
    return out


def _cleared(half, V, ends):
    """The ends without the points that lie nearer than CLEAR to one fixed to another bone that moves by itself: a broad
    origin does not go on up to the joint, as what lies between the two would have no length to give. The side with more
    points gives way, and never all of them."""
    joint = lambda name: int(half.weights[name].argmax()) if name in half.weights else name  # noqa: E731
    owned = {}
    for end, own in ends.items():
        for name, points in own.items():
            owned.setdefault(joint(name), []).append((end, name, points))
    whole = {j: np.unique(np.concatenate([p for *_, p in parts])) for j, parts in owned.items()}
    kept = dict(whole)
    for one, other in itertools.combinations(sorted(whole, key=lambda j: (-len(whole[j]), str(j))), 2):
        if isinstance(one, str) or isinstance(other, str):  # joined to another muscle or a tendon: they go along
            continue
        far = cKDTree(V[kept[other]]).query(V[kept[one]])[0]
        clear = far >= CLEAR
        if clear.sum() < stretch.MIN_CONTACTS:  # both ends are narrow and close: keep what lies furthest off
            clear = far >= np.sort(far)[-min(stretch.MIN_CONTACTS, len(far))]
        kept[one] = kept[one][clear]
    out = {end: {} for end in ends}
    for j, parts in owned.items():
        for end, name, points in parts:
            if len(points := np.intersect1d(points, kept[j])):
                out[end][name] = points
    return out


def _bridged(V, F, ends, step):
    """(places, gaps) of the strands that join what of a surface has no way from one end to the other: the source's thin
    tendons were lost on the lattice in places, and the parts they leave are one muscle. Each strand is the shortest way
    from such a part to the rest; one longer than BRIDGE is not guessed."""
    part = np.zeros(len(V), int)
    part[F.ravel()] = np.repeat(meshops.components(F, len(V)), 3)
    held = {end: set(part[np.concatenate(list(own.values()))].tolist()) for end, own in ends.items()}
    places, gaps = [], []
    for _ in range(int(part.max()) + 1):
        lacking = [p for p in np.unique(part) if not all(p in own for own in held.values())]
        if not lacking or len(np.unique(part)) == 1:
            break
        own = min(lacking, key=lambda p: (part == p).sum())  # the smallest first
        ours, theirs = np.flatnonzero(part == own), np.flatnonzero(part != own)
        far, near = cKDTree(V[theirs]).query(V[ours])
        a, b, gap = V[ours[far.argmin()]], V[theirs[near[far.argmin()]]], float(far.min())
        if gap > BRIDGE:
            raise ValueError(f"a part of it lies {gap * 1e3:.0f} mm from the rest and lacks an end")
        places.append(a + np.linspace(0, 1, int(gap / step) + 2)[:, None] * (b - a))
        gaps.append(gap)
        to = part[theirs[near[far.argmin()]]]
        part[ours] = to
        for own_ends in held.values():
            if own in own_ends:
                own_ends.add(to)
    return np.concatenate(places) if places else np.empty((0, 3)), gaps


def _loose(system, names):
    """The bodies of which a part hangs on nothing: neither on a bone nor on another body."""
    corners = system.cells.corners
    a, b = np.repeat(corners, 8, 1).ravel(), np.tile(corners, (1, 8)).ravel()
    on = (a >= 0) & (b >= 0)
    graph = coo_matrix((np.ones(on.sum()), (a[on], b[on])), shape=(system.n, system.n))
    piece = connected_components(graph, directed=False)[1]
    fixed = np.concatenate([np.flatnonzero(~system.free), system.nodes[system.bonds[:, 0]].ravel()])
    free = np.setdiff1d(piece, piece[fixed])
    return [name for name, own in zip(names, system.of_soft) if np.isin(piece[own], free).any()]


def build(half, names, frame, side=SIDE, log=print):
    """The Region of these soft structures round the bones `frame` (structure ids)."""
    table = anatomy.table()["ends"]
    bones = [part for name in frame for part in half.parts(name)]
    number = {name: k for k, name in enumerate([*names, *bones])}
    meshes = [*(half.soft[n] for n in names), *(half.bones[n] for n in bones)]
    starts = np.cumsum([0, *(len(V) for V, _ in meshes)])
    V, body = np.concatenate([V for V, _ in meshes]), np.repeat(np.arange(len(meshes)), np.diff(starts))
    F = np.concatenate([F + s for (_, F), s in zip(meshes, starts)])

    ends, tied = {}, [set() for _ in V]
    for name in names:
        ends[name] = _cleared(half, half.soft[name][0], anatomy.ends(half, name, table[name]))
        for partner, at in (item for own in ends[name].values() for item in own.items() if item[0] in number):
            for p in at:
                tied[starts[number[name]] + p].add(number[partner])
            if partner in half.soft:  # and what of the partner lies on it
                its = half.soft[partner][0]
                near = anatomy.away(its, *half.soft[name]) < stretch.CONTACT
                near &= cKDTree(half.soft[name][0][at]).query(its)[0] < CLEAR
                for p in np.flatnonzero(near):
                    tied[starts[number[partner]] + p].add(number[name])

    def surfaces(X, reach):
        bond = np.full((len(V), touch.TIES), -1)
        for p, own in enumerate(tied):
            own = sorted(own)[: touch.TIES]
            bond[p, : len(own)] = own
        return touch.Surfaces.of(X, F, body, body >= len(names), bond, np.broadcast_to(reach, len(V)))

    on = surfaces(V, REACH)
    made = apart.separate(V, on)
    left, unclear, every = measure.crossings(on, made.V), {}, [*names, *bones]
    for edge, face in left:  # what does not come apart is not asked for contact, and is named
        ours, theirs = on.edges[edge], on.faces[face]
        a, b = int(body[ours[0]]), int(body[theirs[0]])
        key = tuple(sorted((every[a], every[b])))
        unclear.setdefault(key, set()).update([*ours.tolist(), *theirs.tolist()])
        for p in ours:
            tied[p].add(b)
        for p in theirs:
            tied[p].add(a)
    on = surfaces(made.V, REACH)
    own = [p for p in range(len(V)) if body[p] < len(names)]
    log(f"{len(names)} soft bodies, {len(bones)} bones: {made.before} crossings at rest, {len(left)} left; "
        f"moved by {np.linalg.norm(made.V - V, axis=1)[own].mean() * 1e3:.2f} mm in the mean")  # fmt: skip
    reach = _closest(on, made.V, REACH)

    softs, cages, ways, bridges = [], {}, {}, {}
    for name in names:
        k = number[name]
        at = slice(starts[k], starts[k + 1])
        X = made.V[at]
        try:
            also, gaps = _bridged(X, half.soft[name][1], ends[name], side / (2 * cage.FINE))
        except ValueError as problem:
            raise ValueError(f"{name}: {problem}") from None
        if gaps:
            bridges[name] = gaps
        box = cage.around(X, half.soft[name][1], side, also=also)
        carried = {end: np.unique(np.concatenate([box.nodes[p].ravel() for p in own.values()]))
                   for end, own in ends[name].items()}  # fmt: skip
        stop = np.setdiff1d(carried["to"], carried["from"])
        way = fibres.of(box, carried["from"], stop, tendon=1.0 if name.endswith("tendon") else None)
        bound = np.full(len(X), -1)
        for partner, points in (item for own in ends[name].values() for item in own.items()):
            if partner in half.bones:
                bound[points] = number[partner] - len(names)
        S, a, stiff, bulk, loose = _material(box, way)
        body_ = cells.Cells(box.X, box.corners, box.filled, S, a, stiff, bulk, loose)
        softs.append(equilibrium.Soft(name, X, half.soft[name][1], body_, box.nodes, box.share, box.cell,
                                      np.full(len(box.X), -1), bound, on.tied[at]))  # fmt: skip
        cages[name], ways[name] = box, way
    glue, first = [], np.cumsum([0, *(len(s.cells.X) for s in softs)])
    for name in names:
        for partner, points in (item for own in ends[name].values() for item in own.items()):
            if partner not in cages:
                continue
            a, b = number[name], number[partner]
            back = np.flatnonzero((on.tied[starts[b] : starts[b + 1]] == a).any(1))
            ours, theirs = np.unique(cages[name].nodes[points]), np.unique(cages[partner].nodes[back])
            where = {tuple(q): n for n, q in enumerate(cages[partner].place)}
            both = [(n, where.get(tuple(q))) for n, q in enumerate(cages[name].place)]
            ours, theirs = set(ours.tolist()), set(theirs.tolist())
            glue += [(first[a] + n, first[b] + m) for n, m in both if m is not None and (n in ours or m in theirs)]
    bodies = [equilibrium.Bone(n, *half.bones[n]) for n in bones]
    system = equilibrium.System(softs, bodies, MU, reach, glue)
    log(f"{system.n} nodes, {int((system.cells.volume > 0).sum())} tetrahedra, {len(glue)} nodes joined, "
        f"{len(system.bonds)} points bound to bones, {system.start[-1]} points on the surfaces")  # fmt: skip
    if hanging := _loose(system, names):
        raise ValueError(f"a part of {', '.join(hanging)} is fixed to nothing")
    unclear = {k: sorted(v) for k, v in unclear.items()}
    return Region(system, names, bones, half, cages, ways, made, unclear, bridges)
