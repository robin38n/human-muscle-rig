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
from . import anatomy, cage, cells, equilibrium, fibres, law, measure, touch, wrap

SIDE = 0.008  # metres, cubes of the cages
# Pa and ratios to it; technical choices, none of them measured on this figure
MU = 1000.0  # shear stiffness of the muscle's matrix
FIBRE = 5.0  # pull of the muscle's passive fibres
TENDON_MATRIX, TENDON_FIBRE = 5.0, 200.0  # a tendon beside the muscle: far stiffer, yet not by the thousand of a body
FASCIA, THICK = 300.0, 0.001  # shear stiffness beside the muscle's, and metres: a sleeve that hardly gives
BULK = 900.0  # against a change of volume; 1 % of it costs what a shear of three times the length does
# share of that which each tetrahedron keeps by itself. With 60 and 0.05 single ones lost 17 % of their volume with the
# elbow at 60 degrees (99th percentile) while every cube kept its own to 2 %; the limit is 8
LOOSE = 0.4
REACH = 0.0003  # metres from which on surfaces are pressed apart, less where they lie closer at rest
CLEFT = 0.005  # metres to a second bone that moves by itself below which a point lies in the joint between them
# metres to which such a bone may come to a point fixed to another in some pose. Less than CLEFT: the tip of the elbow
# lies that close to the humerus at rest, and the triceps is fixed to it
CRUSH = 0.002
CLEAR = 0.012  # metres of a muscle that stay free between points fixed to bones that move against each other
# What a fibre between two fixed points is taken to be able to do over a region's poses: it shortens to this share of
# its length at rest and lengthens to that many times it. A technical bound; beyond it the point is taken to slide
SHORTEST, LONGEST = 0.5, 1.6
# what the reference load shortens a muscle by beyond what its path does, as a share of that: so it pulls a little. One
# that is just as long as its path has no tension that keeps it straight, and slid about for want of any
TONE = 0.25
LEAST = 0.5  # share of its length to which a muscle shortens by itself at most, r_min of specification 3.2
# metres below which two surfaces count as not come apart at rest: the contact would begin at less than half of that,
# and nothing but steps of its size would bring the bones on
TOUCHING = 0.00005
BRIDGE = 0.03  # metres between two parts of a muscle up to which a tendon is taken to have been lost there


def spec_of(turns, angles):
    """A pose as in rig/motion/, on the right side: `turns` (joint.rotation) of a region by these angles."""
    out = {}
    for turn, angle in zip(turns, angles):
        joint, rotation = turn.split(".")
        out.setdefault(f"{joint}_r", {})[rotation] = angle
    return out


def poses_of(spec, *kinds):
    """The poses of a region of rig/tissue.yaml."""
    return [spec_of(spec["turns"], angles) for kind in kinds for angles in spec[kind]]


@dataclass
class Region:
    system: equilibrium.System
    names: list  # the soft structures, in the order of the system's bodies
    bones: list
    half: anatomy.Half
    cages: dict
    fibres: dict
    unclear: dict = field(default_factory=dict)  # {(body, body): points whose contact is left out, as they still cross}
    bridges: dict = field(default_factory=dict)  # {structure: [metres of each gap a tendon was put into]}
    paths: dict = field(default_factory=dict)  # {structure: its path through its attachments (stretch.py)}
    wraps: list = field(default_factory=list)  # the sleeves of fascia, soft bodies after the muscles
    turns: list = field(default_factory=list)  # joint.rotation of the angles its poses are told by
    # {structure: the one whose path tells how far it shortens}: itself, or where it ends in another muscle's tendon and
    # has no path of its own in the rig, that one
    along: dict = field(default_factory=dict)

    def matrices(self, spec):
        """What takes the region's bones from rest to a pose given as in rig/motion/."""
        return self.half.bone_matrices(self.bones, pose.matrices(self.half.skeleton, spec))

    def reference(self, spec):
        """{structure: r} of the declared reference load: each muscle whose path is shorter in a pose than at rest
        shortens by itself by as much, its flesh for the tendon too, and one whose path is longer does nothing. It is an
        assumption for the form, that a muscle stays taut and does not crumple: no activation is measured or meant."""
        skeleton = self.half.skeleton
        q = pose.Motion(skeleton, []).solve(spec)
        ratio = stretch.ratios(skeleton, self.paths, q)
        fleshy = {name: max(self.fibres[name].fleshy, 1e-3) for name in self.along}
        short = {n: max(1 - ratio[of], 0.0) * (1 + TONE) for n, of in self.along.items()}
        return {n: float(max(1 - short[n] / fleshy[n], LEAST)) for n in short}

    def shortened(self, spec, load):
        """{structure: the share of its length its flesh is shortened to} in a pose. `load`: "passive", nothing shortens
        by itself; "reference" (`reference`); or an activation from 0 to 1, by which all of it shortens towards
        LEAST."""
        if load == "passive":
            return dict.fromkeys(self.names, 1.0)
        return self.reference(spec) if load == "reference" else dict.fromkeys(self.names, 1 - load * (1 - LEAST))

    def way(self, here, there):
        """The path (`System.follow`) from one place (angles by `turns`, load) to another: straight between the
        angles, and between what either load shortens the muscles to."""

        def at(q):
            spec = spec_of(self.turns, [(1 - q) * a + q * b for a, b in zip(here[0], there[0])])
            r, r1 = self.shortened(spec, here[1]), self.shortened(spec, there[1])
            return self.matrices(spec), self.shapes({n: (1 - q) * r.get(n, 1.0) + q * r1.get(n, 1.0) for n in r | r1})

        return at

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


def _nearest_bone(half, points, own, others, placed):
    """How near (n,) any of the bones `others` comes to points that the bone `own` carries, over the poses; 0 inside."""
    out = np.full(len(points), np.inf)
    for name in others:
        W, F = half.bones[name]
        low, high, back = W.min(0) - CLEFT, W.max(0) + CLEFT, np.linalg.inv(placed[name])
        for T in back @ placed[own]:
            at = points @ T[:3, :3].T + T[:3, 3]  # as the other bone sees them
            close = np.flatnonzero(((at > low) & (at < high)).all(1))
            if len(close):
                far = anatomy.away(at[close], W, F)
                far[measure.winding(at[close], W, F) > 0.5] = 0.0
                out[close] = np.minimum(out[close], far)
    return out


def _cleared(half, V, ends, bones, placed):
    """The ends without the points that a second of the `bones`, one that moves by itself, comes nearer to than CRUSH in
    one of the poses (`placed`), each point carried by the bone it is fixed to: in the joint, or where the joint closes,
    what is fixed to the one is crushed by the other. And without those nearer than CLEAR to a point fixed to such a
    bone, as what lies between the two would have no length to give: a broad origin does not go on up to the joint. Of
    two sides the one with more points gives way, and never all of them."""
    joint = lambda name: int(half.weights[name].argmax()) if name in half.weights else name  # noqa: E731
    owned = {}
    for end, own in ends.items():
        for name, points in own.items():
            owned.setdefault(joint(name), []).append((end, name, points))
    whole = {j: np.unique(np.concatenate([p for *_, p in parts])) for j, parts in owned.items()}
    kept = dict(whole)
    for j, points in whole.items():
        others = [name for name in bones if joint(name) != j] if not isinstance(j, str) else []
        if others:
            far = _nearest_bone(half, V[points], owned[j][0][1], others, placed)
            kept[j] = points[(far >= CRUSH) | (far > np.sort(far)[-min(stretch.MIN_CONTACTS + 1, len(far))])]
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


def _lasting(half, V, ends, placed):
    """The ends without the points that no fibre could be fixed at: whose distance from the middle of the other end
    leaves SHORTEST to LONGEST of that at rest in one of the poses (`placed`: {bone: its matrices (q, 4, 4)}). A muscle
    that lies on its bone down to the joint is fixed to it only further up, and slides below (specification 2.3)."""
    out = {end: dict(own) for end, own in ends.items()}
    for end, other in (("from", "to"), ("to", "from")):
        far = [(name, points) for name, points in out[other].items() if name in placed]
        if not far:
            continue  # joined to another muscle there, which goes along
        anchor = np.concatenate([V[points] for _, points in far])
        carried = [np.einsum("qij,nj->qni", placed[name][:, :3, :3], V[points]) + placed[name][:, None, :3, 3]
                   for name, points in far]  # fmt: skip
        moved = np.concatenate(carried, axis=1).mean(1)
        for name, points in list(out[end].items()):
            if name not in placed:
                continue
            T = placed[name]
            way = np.einsum("qij,nj->qni", T[:, :3, :3], V[points]) + T[:, None, :3, 3] - moved[:, None]
            share = np.linalg.norm(way, axis=2) / np.linalg.norm(V[points] - anchor.mean(0), axis=1)
            over = np.maximum(share.max(0) / LONGEST, SHORTEST / share.min(0))
            enough = np.sort(over)[min(stretch.MIN_CONTACTS, len(over)) - 1]  # never all of them
            out[end][name] = points[over <= max(1.0, enough)]
    return out


def _in_joints(half, V, bones):
    """{point: bones} of the points that lie nearer than CLEFT to two bones that move by themselves. The lattice gave
    the space of a joint to a muscle beside it; a body has cartilage and capsule there, and as the joint turns nothing
    could lie between its bones."""
    joints, far = np.array([half.weights[name].argmax() for name in bones]), []
    for name in bones:
        W, _ = half.bones[name]
        near = ((V > W.min(0) - CLEFT) & (V < W.max(0) + CLEFT)).all(1)
        d = np.full(len(V), np.inf)
        if near.any():
            d[near] = anatomy.away(V[near], *half.bones[name])
        far.append(d)
    close = np.array(far) < CLEFT
    return {int(p): [bones[b] for b in np.flatnonzero(close[:, p])] for p in np.flatnonzero(close.any(0))
            if len(set(joints[close[:, p]].tolist())) > 1}  # fmt: skip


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


def fixed(half, names, bones, poses=()):
    """What a region's muscles are joined to, for its poses (as in rig/motion/): ({structure: its ends}, {(structure,
    point): the bodies it is joined to or lies with in a joint}, {(structure, point): the bones of that joint})."""
    table = anatomy.table()["ends"]
    matrices = [half.bone_matrices(bones, pose.matrices(half.skeleton, spec)) for spec in ({}, *poses)]
    placed = {name: np.array([T[b] for T in matrices]) for b, name in enumerate(bones)}
    ends, joined, between = {}, {}, {}
    for name in names:
        V = half.soft[name][0]
        lasting = _lasting(half, V, anatomy.ends(half, name, table[name]), placed)
        ends[name] = _cleared(half, V, lasting, bones, placed)
        for partner, at in (item for own in ends[name].values() for item in own.items()):
            if partner not in bones and partner not in names:
                continue
            for p in at:
                joined.setdefault((name, int(p)), set()).add(partner)
            if partner in half.soft:  # and what of the partner lies on it
                its = half.soft[partner][0]
                near = anatomy.away(its, *half.soft[name]) < stretch.CONTACT
                near &= cKDTree(V[at]).query(its)[0] < CLEAR
                for p in np.flatnonzero(near):
                    joined.setdefault((partner, int(p)), set()).add(name)
        for p, own in _in_joints(half, V, bones).items():
            joined.setdefault((name, p), set()).update(own)
            between[name, p] = own
    return ends, joined, between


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


def build(half, names, frame, poses=(), paths=None, wraps=(), turns=(), side=SIDE, log=print, before=None):
    """The Region of these soft structures round the bones `frame` (structure ids), to be moved through `poses` (as in
    rig/motion/), which say how far a muscle has to give between its ends. `paths`: {structure id with its side: path}
    of the model (stretch.py), for the reference load. `wraps`: names of the sleeves in rig/tissue.yaml; `turns`: what
    its poses will be told by; `before`: the half before its muscles were moved apart (rest.py), which says where they
    lie on what."""
    table = anatomy.table()["ends"]
    bones = [part for name in frame for part in half.parts(name)]
    sleeves = {}
    for name in wraps:
        spec = anatomy.table()["wraps"][name]
        a, b = (half.skeleton.positions[half.skeleton.index(f"{joint}_r")] for joint in spec["along"])
        inside = np.concatenate([half.soft[n][0] for n in names] + [half.bones[p][0] for p in half.parts(spec["bone"])])
        sleeves[name] = wrap.sleeve(inside, a + spec["from"] * (b - a), a + spec["to"] * (b - a))
    softs_ = [*names, *sleeves]
    number = {name: k for k, name in enumerate([*softs_, *bones])}
    meshes = [*(half.soft[n] for n in names), *(s[:2] for s in sleeves.values()), *(half.bones[n] for n in bones)]
    starts = np.cumsum([0, *(len(V) for V, _ in meshes)])
    V, body = np.concatenate([V for V, _ in meshes]), np.repeat(np.arange(len(meshes)), np.diff(starts))
    F = np.concatenate([F + s for (_, F), s in zip(meshes, starts)])
    ends, joined, between = fixed(before or half, names, bones, poses)
    tied, unclear, every = [set() for _ in V], {}, [*softs_, *bones]
    for (name, p), others in joined.items():
        tied[starts[number[name]] + p].update(number[other] for other in others)
    for (name, p), own in between.items():
        for bone in own:
            unclear.setdefault(tuple(sorted((name, bone))), set()).add(int(starts[number[name]] + p))

    def surfaces(X, reach):
        bond = np.full((len(V), touch.TIES), -1)
        for p, own in enumerate(tied):
            own = sorted(own)[: touch.TIES]
            bond[p, : len(own)] = own
        return touch.Surfaces.of(X, F, body, body >= len(softs_), bond, np.broadcast_to(reach, len(V)))

    on = surfaces(V, REACH)
    left = measure.crossings(on, V)
    for edge, face in left:  # what does not come apart is not asked for contact, and is named
        ours, theirs = on.edges[edge], on.faces[face]
        a, b = int(body[ours[0]]), int(body[theirs[0]])
        key = tuple(sorted((every[a], every[b])))
        unclear.setdefault(key, set()).update([*ours.tolist(), *theirs.tolist()])
        for p in ours:
            tied[p].add(b)
        for p in theirs:
            tied[p].add(a)
    for kind, pairs in zip((touch.FACE, touch.EDGE), touch.near(on, V, TOUCHING)[:2]):
        for pair in pairs[touch.distances(kind, V, pairs) < TOUCHING]:
            ours, theirs = (pair[:1], pair[1:]) if kind == touch.FACE else (pair[:2], pair[2:])
            a, b = int(body[ours[0]]), int(body[theirs[0]])
            unclear.setdefault(tuple(sorted((every[a], every[b]))), set()).update(pair.tolist())
            for p in ours:
                tied[p].add(b)
            for p in theirs:
                tied[p].add(a)
    on = surfaces(V, REACH)
    own = [p for p in range(len(V)) if body[p] < len(softs_)]
    log(f"{len(names)} soft bodies, {len(bones)} bones, {len(left)} crossings at rest")
    reach = _closest(on, V, REACH)
    wide = np.percentile(reach[own] * 1e3, [5, 25, 50])
    log(f"contact begins at {wide[0]:.2f}, {wide[1]:.2f} and {wide[2]:.2f} mm (5, 25, 50 % of the points)")

    softs, cages, ways, bridges = [], {}, {}, {}
    for name in names:
        k = number[name]
        at = slice(starts[k], starts[k + 1])
        X = V[at]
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
                bound[points] = number[partner] - len(softs_)
        S, a, stiff, bulk, loose = _material(box, way)
        body_ = cells.Cells(box.X, box.corners, box.filled, S, a, stiff, bulk, loose)
        softs.append(equilibrium.Soft(name, X, half.soft[name][1], body_, box.nodes, box.share, box.cell,
                                      np.full(len(box.X), -1), bound, tied=on.tied[at]))  # fmt: skip
        cages[name], ways[name] = box, way
    for name, (_, F_, rim) in sleeves.items():
        at = slice(starts[number[name]], starts[number[name] + 1])
        bone = number[half.parts(anatomy.table()["wraps"][name]["bone"])[0]] - len(softs_)
        softs.append(equilibrium.thin(name, V[at], F_, THICK, FASCIA * MU, np.where(rim, bone, -1), on.tied[at]))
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
    bodies = [equilibrium.Bone(n, *half.bones[n], on.tied[starts[number[n]] : starts[number[n] + 1]]) for n in bones]
    system = equilibrium.System(softs, bodies, MU, reach, glue)
    log(f"{system.n} nodes, {int((system.cells.volume > 0).sum())} tetrahedra, {len(glue)} nodes joined, "
        f"{len(system.bonds)} points bound to bones, {system.start[-1]} points on the surfaces")  # fmt: skip
    still = system.state(system.X, system.points(system.X, np.tile(np.eye(4), (len(bones), 1, 1))), stiffness=False)
    if still.count:
        raise AssertionError(f"{still.count} contacts press at rest")
    if hanging := _loose(system, names):
        raise ValueError(f"a part of {', '.join(hanging)} is fixed to nothing")
    unclear = {k: sorted(v) for k, v in unclear.items()}
    paths = {name: paths[f"{name}_r"] for name in names if f"{name}_r" in (paths or {})}
    along = {n: next((q for q in (n, *table[n]["to"], *table[n]["from"]) if q in paths), None) for n in names}
    along = {n: of for n, of in along.items() if of}
    return Region(system, names, bones, half, cages, ways, unclear, bridges, paths, list(sleeves),
                  list(turns), along)  # fmt: skip
