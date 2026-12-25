"""What joints alone cannot give the skin of a raised arm: morphs that move it beside them (ADR 44).

A point has four joints, and between those of the trunk and those of the arm the skin of a raised arm comes to lie in
creases, in the armpit and from there up to the top of the shoulder, where chest and arm passed through each other in a
line like a cut. A morph says how far points go at rest, before the joints turn them, and its rule how much of it a pose
takes: an entry of one joint's rotation against another's, less the entry at rest. The rules serve every arm, those the
search never saw as well, and as they are plain functions of the pose nothing jumps where one key pose would give way to
the next.

All of them are found at once, over arms all round the shoulder (`shaped` in rig/drape.yaml), half of them with the
blade moved on its own, as a push forwards or a shrug does: found over arms that set their blade themselves, the morphs
grew without bounds wherever a pose moved it. With them the skin of every raised arm is an elastic sheet (elastic.py)
that lies on what a ball sees of the skin as its joints have it (outline.Filled): what lay deep in a fold comes to lie
on the ball's surface, and what the fold lacks in skin comes from all round it, down to the waist and the elbow. An arm
that hangs, or is held forward or behind the body, keeps the surface that its joints give it, as there arm and chest
press the armpit closed: its skin may slide along that.
"""

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import coo_matrix, diags, identity

from . import drape, elastic, meshops, model, outline, parallel, pose, unfold

ARM, CHEST, BLADE = "upper_arm", "spine_05", "scapula"
# (joint, the one that sees it, row, column) of the entries that they go by: of all those of the arm, of the joints on
# the way there, which turn by a third and by two thirds of it, and of the blade the ones that best serve an arm that
# the search has not seen (ADR 44)
RULES = (("upper_arm", CHEST, 1, 0), ("upper_arm", CHEST, 1, 2), ("upper_arm", BLADE, 0, 1), ("upper_arm", BLADE, 2, 1),
         ("upper_arm", BLADE, 2, 2), ("upper_arm_ease1", CHEST, 1, 1), ("upper_arm_ease1", CHEST, 2, 2),
         ("upper_arm_ease1", BLADE, 0, 1), ("upper_arm_ease1", BLADE, 2, 1), ("upper_arm_ease1", BLADE, 2, 2),
         ("upper_arm_ease2", CHEST, 0, 1), ("upper_arm_ease2", CHEST, 2, 2), ("scapula", CHEST, 0, 0))  # fmt: skip
# metres from the shoulder, of which those up and down count less, and from the midline, over which it runs out
REACHES, RUNS, FLAT, MIDDLE = 0.34, 0.10, 0.75, 0.02
BENT = {"forearm_r": (0.0, 0.3), "head": (0.1, 0.5)}  # and with a point's weight on what turns by itself, that
EVEN = 0.012  # evened out over so many metres of the skin: from point to point it goes up and down
# an arm keeps its surface while its bone points up by less than the first, or if it points out to the side by the
# second, than the last
UP, ASIDE, LOW = 0.0, 0.7, -0.4
# per square metre: what it costs beside a stretch that the skin lies off the surface it is to lie on, that it slides
# where an arm keeps its surface, that a morph is large, and that a blade turned on its own changes what they do
LAID, KEPT, SMALL, MOVED = 3e5, 3e3, 0.02, 2e4
ROUGH = 2e6  # and that it lies off it otherwise than the skin round it does, which showed as steps in the outline
POINT = 3e-5  # square metres of skin that a point stands for there at least: some at the end of the closed fold have
# next to none, and where a raised arm draws them out they lay in a dent
FARTHEST = 0.012  # metres off that surface from which on it draws no harder, and up to which a hollow at rest stays
FACE = (0.2, 0.6)  # a point's weight on the head between which that surface comes to count no more
ROUNDS, STEPS, WAY = 15, 30, 0.8  # rounds of the search, steps to solve each, and the share of its way that it goes
# metres over which the normals are evened out that the morphs give, or a crease a millimetre deep shows as a line, and
# how small they are
LIGHT, SOFT = 0.018, 0.004
# where arm and trunk part, from the shoulder's centre, and the metres round it within which a point's joints are mixed
# anew (`remixed`), and from which on not
CROTCH, ROUND = (0.0, -0.085, 0.008), (0.05, 0.11)
ALONG, HELD = 0.35, 0.5  # what a metre along the skin counts there beside one across it, and an arm that keeps its skin
MIXED = 0.012  # metres of the skin over which the mixes are evened out
# the joints that they are mixed of: trunk and shoulder, and of the ends of the muscles round the armpit those that ride
# on arm and blade without turning by as much as these do
MIXING = ("spine_04", CHEST, "clavicle_r", "scapula_r", "upper_arm_r", "upper_arm_ease1_r", "upper_arm_ease2_r",
          "deltoid_arm_r", "pectoral_upper_r", "pectoral_middle_r", "pectoral_lower_r", "latissimus_arm_r",
          "teres_major_arm_r", "coracobrachialis_arm_r", "biceps_arm_r", "triceps_blade_r", "triceps_arm_r",
          "blade_angle_r")  # fmt: skip


def _step(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def rules(skeleton, side):
    """The rules (model.Morph) of the morphs of one side, "_r" or "_l"."""
    return [(skeleton.index(joint + side), skeleton.index(other if other == CHEST else other + side), row, column)
            for joint, other, row, column in RULES]  # fmt: skip


def arms():
    """The arms of `shaped` in rig/drape.yaml, as rig/motion/ writes them."""
    names, out = ("flexion", "abduction", "horizontal", "rotation"), []
    for *place, raised, turns in drape.load()["shaped"]:
        for turn, *blade in (turn if isinstance(turn, list) else [turn] for turn in turns):
            out.append({"upper_arm": dict(zip(names, (*place, turn))), "shoulder": {"elevation": raised},
                        "scapula": dict(zip(("protraction", "elevation", "upward"), blade))})  # fmt: skip
    return out


def _blades(skeleton):
    """What a blade that a pose turns on its own (`blades`) changes in what the arms take of the morphs, a row for each
    arm and turn."""
    names, own = ("protraction", "elevation", "upward"), []
    for turn in (None, *drape.load()["blades"]):
        blade = {} if turn is None else {"scapula": dict(zip(names, turn))}
        own.append(np.array([drape.matrices(skeleton, {**arm, "scapula": {}} | blade) for arm in arms()]))
    still, *moved = (pose.morph_weights(rules(skeleton, "_r"), M) for M in own)
    return np.concatenate([m - still for m in moved])


def _raised(skeleton, matrices):
    """Which of the arms of skin matrices (P, J, 4, 4) are raised, so that their skin is laid anew."""
    chest, arm = skeleton.index(CHEST), skeleton.index(ARM + "_r")
    x, y, _ = np.array([M[chest, :3, :3].T @ M[arm, :3, :3] @ skeleton.bone(arm) for M in matrices]).T
    return (y > UP) | (y > LOW) & (-x > ASIDE)


def _patch(V, F, W, skeleton, still):
    """The part of the skin that takes morphs on the right, round the shoulder, with a ring round it that stays;
    `still`: how far each point goes with what lies beneath it, 1 wholly. With `face`, the weight they have on the
    head."""
    far = np.linalg.norm((V - skeleton.positions[skeleton.index(ARM + "_r")]) * [1, FLAT, 1], axis=1)
    near = _step((REACHES - far) / RUNS) * _step(-V[:, 0] / MIDDLE) * (1 - still)
    patch = unfold._Patch(V, F, near)
    even = patch.evening(V[patch.at], EVEN)
    held = {name: even(_held(W[patch.at], skeleton, name)) for name in BENT}
    for name, (low, high) in BENT.items():
        near[patch.at] *= _step((high - held[name]) / (high - low))
    face = np.zeros(len(V))
    face[patch.at] = held["head"]
    patch = unfold._Patch(V, F, near)
    patch.face = face[patch.at]
    return patch


def _held(W, skeleton, name):
    """The weight that points have on a joint and those that hang on it."""
    return W[:, skeleton.below(skeleton.index(name))].sum(axis=1)


class _Arms:
    """What each of the arms asks of the points of the patch: `matrices` their skin matrices."""

    def __init__(self, patch, V, F, W, skeleton, matrices, moved=None):
        """`moved`: what a blade turned on its own changes in what arms take of the morphs (_blades)."""
        M = np.asarray(matrices)
        self.up, count = _raised(skeleton, M), len(M)
        w, rest = W[patch.at], V[patch.at]
        self.much = pose.morph_weights(rules(skeleton, "_r"), M)
        self.scale = np.sqrt((self.much**2).mean(axis=0))  # found in units of what the arms take of them
        self.much /= self.scale
        self.turns = np.einsum("nj,pjab->pnab", w, M[:, :, :3, :3])
        self.placed = np.einsum("pnab,nb->pna", self.turns, rest) + np.einsum("nj,pja->pna", w, M[:, :, :3, 3])
        self.free = _step(patch.near / 0.4)
        self.sheet, self.F = elastic.Sheet(rest, patch.F), patch.F
        self.slopes, self.back = self.sheet.slopes, self.sheet.slopes.T.tocsr()
        i, j = patch.edges.T
        beside = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(rest), len(rest))).tocsr()
        self.beside = (identity(len(rest)) - diags(1 / np.asarray(beside.sum(axis=1)).ravel()) @ beside).tocsr()
        area = np.bincount(patch.F.ravel(), np.repeat(meshops.face_areas(rest, patch.F) / 3, 3), len(rest))
        self.firm = LAID * np.maximum(area, POINT) * np.clip(2 * patch.near, 0, 1)
        self.firm *= _step((FACE[1] - patch.face) / (FACE[1] - FACE[0]))
        self.stay = area * (KEPT * np.where(self.up, 0, 1)[:, None] * patch.near + KEPT * (1 - patch.near) ** 4) + 1e-9
        self.small = SMALL * np.eye(len(self.scale))
        if moved is not None:
            moved = moved / self.scale
            self.small += MOVED * moved.T @ moved / len(moved)
        self.small *= area[patch.near > 0].mean() * count
        rough = ROUGH / LAID * self.firm
        self.rough = (self.beside.T @ diags(rough) @ self.beside).tocsr()  # what differs from the mean round it
        # towards the head, where that surface does not count, points go as those round them do
        along = ROUGH * np.maximum(area, POINT) * _step((patch.face - FACE[0]) / (FACE[1] - FACE[0]))
        self.along = (self.beside.T @ diags(along) @ self.beside).tocsr()
        near = patch.at[patch.near > 0]

        def filled(m):
            P = np.einsum("nj,jab,nb->na", W, m[:, :3], np.c_[V, np.ones(len(V))])
            places = [_place(skeleton, m, name) for name in (ARM + "_r", "neck_01")]
            return outline.Filled(_headless(P, W, skeleton, m), F, P[near], *places)

        self.outs = {p: patch.normals(self.placed[p]) for p in np.flatnonzero(~self.up)}
        self.skins = [None] * count
        for p, skin in zip(np.flatnonzero(self.up), parallel.tmap(filled, M[self.up])):
            self.skins[p] = skin
        self.hollow = self._hollow(patch, V, F, skeleton)
        self.parts = parallel.runs(count, -(-count // (3 * parallel.jobs())))

    @staticmethod
    def _hollow(patch, V, F, skeleton):
        """Metres that points lie under what a ball sees of the skin at rest, not positive: so deep they stay, but for
        those in the fold between arm and flank, which come out as it opens."""
        fold = unfold._fold(V, F, meshops.vertex_normals(V, F), skeleton)[patch.at]
        under = outline.Filled(V, F, V[patch.at[patch.near > 0]])(V[patch.at])[0]
        return np.clip(under, -FARTHEST, 0) * (1 - np.clip(4 * fold, 0, 1))

    def moved(self, D, part=slice(None)):
        """How far the morphs D (n, morphs, 3) take the points in every arm, (p, n, 3)."""
        much = self.much[part]
        gone = much @ (D * self.free[:, None, None]).transpose(1, 0, 2).reshape(D.shape[1], -1)
        return (self.turns[part] @ gone.reshape(len(much), len(D), 3, 1))[..., 0]

    def asks(self, force, part=slice(None)):
        """What a force on the points in every arm asks of the morphs."""
        force = (self.turns[part].transpose(0, 1, 3, 2) @ force[..., None])[..., 0]
        out = (self.much[part].T @ force.reshape(len(force), -1)).reshape(self.much.shape[1], -1, 3)
        return out.transpose(1, 0, 2) * self.free[:, None, None]


def _place(skeleton, matrices, name):
    """Where a joint lies in a pose of skin matrices (J, 4, 4)."""
    joint = skeleton.index(name)
    return matrices[joint, :3] @ np.append(skeleton.positions[joint], 1)


def _headless(P, W, skeleton, matrices):
    """The skin posed at P with its head drawn into the neck: beside a raised arm it is no other side of a fold."""
    share = 0.75 * _step(10 * _held(W, skeleton, "head") - 9)[:, None]
    return P + share * (_place(skeleton, matrices, "head") - P)


def _each(op, x):
    """A sparse matrix times the points of every arm: (p, n, 3) to (p, rows, 3)."""
    count, n, _ = x.shape
    return (op @ x.transpose(1, 0, 2).reshape(n, -1)).reshape(-1, count, 3).transpose(1, 0, 2)


class _Search:
    """The morphs of a patch, found round by round: the whole problem made linear where the skin then lies, and solved
    by conjugate gradients, with a block a point to go by. An arm's share of the work is a thread's."""

    def __init__(self, arms, alone=False):
        """`alone`: each arm moves its points as it likes."""
        self.arms = arms
        if alone:
            count, n = len(arms.placed), arms.placed.shape[1]
            arms.much, arms.scale, arms.turns = np.eye(count), np.ones(count), np.tile(np.eye(3), (count, n, 1, 1))
            arms.small = arms.small[0, 0] * np.eye(count)

    def pulled(self, x):
        """At the points x (p, n, 3): how firm every face is and the slopes it would have (elastic.Sheet.asked), and how
        firmly the points are held on what they lie on, the way out of it, and how far off they are."""
        arms, (count, n, _) = self.arms, x.shape
        firm, slopes = np.zeros((count, 2 * len(arms.F))), np.zeros((count, 2 * len(arms.F), 3))
        hold, way, off = np.zeros((count, n)), np.zeros(x.shape), np.zeros((count, n))

        def one(p):
            if arms.skins[p] is None:  # the skin may slide along the one that the joints give it
                hold[p], way[p] = arms.firm, arms.outs[p]
                off[p] = ((x[p] - arms.placed[p]) * way[p]).sum(axis=1)
            else:
                metres, way[p], here = arms.skins[p](x[p])
                off[p] = np.clip(metres - arms.hollow, -FARTHEST, FARTHEST)
                hold[p] = arms.firm * here
            stiff, slopes[p] = arms.sheet.asked(arms.slopes @ x[p], way[p][arms.F].sum(axis=1))
            firm[p] = np.repeat(stiff * arms.sheet.area, 2)

        self.each(lambda part: [one(p) for p in range(part.start, part.stop)])
        return firm, slopes, hold, way, off

    def solved(self, D):
        """The morphs that would be best if every surface ran on as it does where the morphs D take the points, and how
        far off they lie there, metres."""
        arms = self.arms
        go = np.concatenate(self.each(lambda part: arms.moved(D, part)))
        firm, slopes, hold, way, off = self.pulled(arms.placed + go)
        there = np.sign(hold)

        def held(part, out):
            """The force on points that lie so far `out` of what holds them."""
            out = there[part] * out
            return (hold[part] * out + there[part] * (arms.rough @ out.T).T)[..., None] * way[part]

        def wanted(part):
            force = _each(arms.back, firm[part][..., None] * (slopes[part] - _each(arms.slopes, arms.placed[part])))
            force += held(part, (way[part] * go[part]).sum(axis=2) - off[part])
            return arms.asks(force, part)

        def asked(D):
            def some(part):
                x = arms.moved(D, part)
                force = _each(arms.back, firm[part][..., None] * _each(arms.slopes, x)) + arms.stay[part][..., None] * x
                force += _each(arms.along, x)
                return arms.asks(force + held(part, (way[part] * x).sum(axis=2)), part)

            return sum(self.each(some)) + np.einsum("kl,nla->nka", arms.small, D)

        block = self.blocks(firm, hold + there * arms.rough.diagonal(), way)
        near = lambda r: (block @ r.reshape(len(r), -1, 1)).reshape(r.shape)  # noqa: E731
        r = sum(self.each(wanted)) - asked(D)
        ahead = z = near(r)
        size = (r * z).sum()
        for _ in range(STEPS):
            q = asked(ahead)
            length = size / (ahead * q).sum()
            D, r = D + length * ahead, r - length * q
            z = near(r)
            size, last = (r * z).sum(), size
            ahead = z + size / last * ahead
        return D, np.sqrt(np.average(off[arms.up] ** 2, axis=1, weights=arms.firm).mean())

    def blocks(self, firm, hold, way):
        """The inverse of what a point's own morphs ask, without those round it."""
        arms, squares = self.arms, self.arms.back.multiply(self.arms.back).tocsr()
        n, count = arms.placed.shape[1], arms.much.shape[1]
        own = (squares @ firm.T).T + arms.stay + arms.along.diagonal()

        def some(part):
            block = own[part][..., None, None] * np.eye(3)
            block += hold[part][..., None, None] * way[part][..., :, None] * way[part][..., None, :]
            block = arms.turns[part].transpose(0, 1, 3, 2) @ block @ arms.turns[part]
            pairs = (arms.much[part][:, :, None] * arms.much[part][:, None]).reshape(len(block), -1)
            return (pairs.T @ block.reshape(len(block), -1)).reshape(count, count, n, 3, 3)

        block = sum(self.each(some)).transpose(2, 0, 3, 1, 4).reshape(n, 3 * count, -1)
        return np.linalg.inv(block * arms.free[:, None, None] ** 2 + np.kron(arms.small, np.eye(3)))

    def run(self):
        """The morphs (n, morphs, 3), and how far off the surfaces that the arms ask for the skin lies without and with
        them, metres."""
        D, off = np.zeros((self.arms.placed.shape[1], self.arms.much.shape[1], 3)), []
        with parallel.threads() as pool:
            self.each = lambda fn: list(pool.map(fn, self.arms.parts))
            for _ in range(ROUNDS):
                best, metres = self.solved(D)
                D = D + WAY * (best - D)
                off.append(metres)
        return D * self.arms.free[:, None, None] / self.arms.scale[:, None], off[0], off[-1]


def remixed(V, F, W, free, still, mirror, skeleton, even, log=print):
    """The weights W with a new start for their last search (drape.fitted) where arm and trunk part. Held by both in
    equal parts, the points there meet in one place as an arm goes straight up in front: it turns by half a circle, and
    the skin was pinched to a point with creases like rays, out of which that search found no way. So each point takes
    the mix of joints that brings it nearest to where the skin would lie if every raised arm moved its points by itself,
    and an arm that hangs or is held forward leaves them; evened out over the skin by `even(values, metres)`. `free`:
    the points whose weights may change, `still` as for `fitted`."""
    patch = _patch(V, F, W, skeleton, still)
    raised, others = (np.array([drape.matrices(skeleton, spec) for spec in specs])
                      for specs in (unfold.poses(), drape.arms()))  # fmt: skip
    others = others[~_raised(skeleton, others)]
    alone = _Search(_Arms(patch, V, F, W, skeleton, raised), alone=True)
    moved, before, after = alone.run()
    M, H = np.concatenate([raised, others]), np.c_[V[patch.at], np.ones(len(patch.at))]
    wanted = np.einsum("nj,pjab,nb->pna", W[patch.at], M[:, :, :3], H, optimize=True)
    wanted[: len(raised)] += np.moveaxis(moved, 1, 0)
    ways = np.stack([unfold._unit(patch.evening(P, LIGHT)(patch.normals(P))) for P in wanted])
    across = np.einsum("pna,pnb->npab", ways, ways) * (1 - ALONG) + np.eye(3) * ALONG
    across *= np.where(np.arange(len(wanted)) < len(raised), 1, HELD)[None, :, None, None]
    centre = skeleton.positions[skeleton.index(ARM + "_r")] + CROTCH
    near = _step((ROUND[1] - np.linalg.norm(V - centre, axis=1)) / (ROUND[1] - ROUND[0])) * (V[:, 0] < 0) * free
    joints = [skeleton.index(name) for name in MIXING]
    M = M[:, joints, :3]
    some = np.flatnonzero(near[patch.at] > 0)
    new = W.copy()
    for k in some:
        places = np.einsum("pab,pjb->paj", across[k], M @ H[k]).reshape(-1, len(joints))
        aim = np.einsum("pab,pb->pa", across[k], wanted[:, k]).ravel()
        # they sum to one, and of joints that the arms hardly tell apart none takes all
        rows = np.vstack([places, 3 * np.ones(len(joints)), 0.004 * np.eye(len(joints))])
        mix = nnls(rows, np.r_[aim, 3, np.zeros(len(joints))])[0]
        new[patch.at[k]] = 0
        new[patch.at[k], joints] = mix / mix.sum()
    out = W + near[:, None] * (even(new, MIXED) - W)
    left = np.flatnonzero(V[:, 0] > 0)
    out[left] = out[mirror[left]][:, skeleton.mirror]
    log(f"joints of {len(some)} points of a side mixed anew where arm and trunk part: raised arms could bring the skin "
        f"from {before * 1000:.1f} to {after * 1000:.1f} mm off where it is to lie")  # fmt: skip
    return out


def fitted(V, F, ways, W, still, mirror, skeleton, log=print):
    """What the morphs of both sides, by `rules` the right ones first, add at weight 1 to the points of a skin (V, F) of
    weights W, its own mirror image by `mirror`, and to each of `ways`, directions that the joints are to turn to the
    way out of the posed skin: [metres, *directions], each (n, morphs, 3). `still`: how far each point goes with what
    lies beneath it, as her breasts do with the ribs: there a raised arm draws no skin over them."""
    patch, M = _patch(V, F, W, skeleton, still), np.array([drape.matrices(skeleton, spec) for spec in arms()])
    D, before, after = _Search(_Arms(patch, V, F, W, skeleton, M, _blades(skeleton))).run()
    log(f"skin of {len(M)} arms: the raised ones' {before * 1000:.1f} mm off where it is to lie, with its morphs "
        f"{after * 1000:.1f}")  # fmt: skip
    turns = _turned(patch, V, ways, W, D, skeleton, M)
    out = np.zeros((1 + len(ways), len(V), 2 * len(RULES), 3))
    signs = np.array([(-1.0) ** ((row == 0) + (column == 0)) for *_, row, column in RULES])
    left = mirror[patch.at]
    for whole, part in zip(out, (D, *turns)):
        whole[patch.at, : len(RULES)] = part
        whole[left, len(RULES) :] = part * signs[None, :, None] * [-1, 1, 1]
    return out


def _turned(patch, V, ways, W, D, skeleton, matrices):
    """What the directions `ways` of the patch's points gain with the morphs D, so that the joints turn them to the
    normals of the posed skin, evened out: a renderer that takes a file's normals knows no others, and what lies beneath
    the skin is to stay beneath it. None of it goes beyond 1: a packed file cuts it off there, which showed as a dark
    speck."""
    much = pose.morph_weights(rules(skeleton, "_r"), matrices)
    n, count = D.shape[:2]
    A, b = np.zeros((n, 3 * count, 3 * count)), np.zeros((len(ways), n, 3 * count))
    for M, f in zip(matrices, much):
        turns = np.einsum("nj,jab->nab", W[patch.at], M[:, :3, :3])
        P = np.einsum("nab,nb->na", turns, V[patch.at] + np.einsum("k,nkb->nb", f, D)) + W[patch.at] @ M[:, :3, 3]
        wanted = unfold._unit(patch.evening(P, LIGHT)(patch.normals(P)))
        A += np.einsum("kl,nca,ncb->nkalb", np.outer(f, f), turns, turns, optimize=True).reshape(A.shape)
        for some, way in zip(b, ways):
            lacks = wanted - np.einsum("nab,nb->na", turns, way[patch.at])
            some += np.einsum("k,nca,nc->nka", f, turns, lacks, optimize=True).reshape(some.shape)
    A, b, soft = A / len(matrices), np.moveaxis(b, 0, 2) / len(matrices), np.full(n, SOFT)
    found = np.full(b.shape, np.inf)
    while (over := np.abs(found).max(axis=(1, 2)) > 1).any():
        found[over] = np.linalg.solve(A[over] + soft[over, None, None] * np.eye(3 * count), b[over])
        soft[over] *= 2
    return np.moveaxis(found, 2, 0).reshape(-1, *D.shape) * _step(patch.near / 0.5)[:, None, None]


def of_layer(skeleton, moves, turns):
    """The morphs of a layer, from what its points and their normals gain (n, morphs, 3): of each the points that it
    moves by a twentieth of a millimetre or more, or whose normals it turns by some 0.3 degrees."""
    out = []
    for k, rule in enumerate(rules(skeleton, "_r") + rules(skeleton, "_l")):
        joint, other, row, column = rule
        by = "" if skeleton.names[other] == CHEST else "_blade"  # the chest may see the same entry
        at = np.flatnonzero((np.abs(moves[:, k]) > 5e-5).any(axis=1) | (np.abs(turns[:, k]) > 5e-3).any(axis=1))
        out.append(model.Morph(f"{skeleton.names[joint]}_{row}{column}{by}", rule, at.astype(np.uint32),
                               moves[at, k].astype(np.float32), turns[at, k].astype(np.float32)))  # fmt: skip
    return out
