"""The skin's weights fitted over the range of motion, so that it stretches as little as it can (ADR 44).

Taken from the structures beneath it, the skin changes from the trunk's motion to the arm's within the few millimetres
at the end of the fold under the arm, and a raised arm stretched it there eleven times its length. Real skin slides: a
raised arm draws on the skin of the flank down to the waist. Here the weights of all points are found together. Over a
set of poses the skin is taken as a sheet that resists stretching, lies on the posed structures beneath it and does not
sink into them; what is sought are the weights that move it closest to that. They start from the given ones and stay
theirs where nothing pulls. With an arm raised, where the skin lies is known better: `laid` over the muscles as at rest
(outline.Raised).
"""

from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix, diags, eye
from scipy.spatial import cKDTree

from . import meshops, parallel, pose, tables
from .paths import RIG

JOINTS = 16  # joints a point may take weight from: the strongest within REACH of it over the skin
REACH = 0.12  # metres over which joints are handed on to look for those
SMOOTH = 0.0006  # square metres: how much a step of the weights costs beside the stretch it makes
EVEN = 2e-7  # metres to the fourth: how much a bend of theirs costs, so that they run evenly from point to point
FAIR = 2.0  # how much it costs beside stretching that a pose moves a point out of line with those round it
MIDDLE = (0.012, 0.045)  # metres from the midline up to which no weight goes to a shoulder, and from which it is free:
# the two sides' would pull the skin over the spine apart
STAY = 0.02  # how much a point keeps to the weights it came with
# skin is under tension everywhere: cut, it draws together by a tenth to a third. So it has this share of its length at
# rest without load, and what a pose leaves over is taken up instead of folding
REST = 0.87
SHRUNK = 0.35  # share of the cost of stretching that shrinking further has: loose skin wrinkles
# it gives easily up to FREE of its length at rest and then less and less: how much its cost grows with the square of
# what it is stretched further, counted up to MOST; without it the end of a fold took it all
FREE, STIFF, MOST = 0.35, 4.0, 1.6
# per square metre: the cost of sinking into what lies beneath, and of standing off it. At a seventh and a thirtieth of
# that the skin stood 10 to 30 mm off the side of the chest and the back of a raised arm
SINK, LIFT = 2e4, 2e4
# the skin may stand off by this many metres more than its depth at rest, or than what it is thick where it has less:
# where the arm presses on it at rest it has 2 mm, and held to those a raised arm showed latissimus' edge bare in a slit
LOOSE = 0.002
# and of lying off the one laid over a raised arm by more than so many metres. With a seventh of that the armpit's floor
# lay 4.5 mm too deep on average, and its hollow was a slit
LAID, SLACK = 2e6, 0.001
# metres that skin turned in over a raised arm lies under that: more lies in the armpit at rest than its floor takes up,
# and as a pleat on the floor instead of under it showed its inside
PLEAT = 0.004
LEAST = 0.003  # metres of its depth that a point keeps where it has more
NEAR = 0.03  # metres under the skin up to which a structure's face carries it
SPARE = 15.0  # what the weight beyond a point's four strongest joints comes to cost
AROUND = 8  # rounds of taking a point together with its neighbours to say which its strongest are
HEAL, OUT_OF_LINE = 2, 0.001  # turns of giving points that a pose moves this many metres out of line other joints
ALIKE = 0.004  # metres that a change of a whole joint costs such a point in every pose
# steps with all joints, while that cost grows, and with the four each point keeps: each turn, and the last
ROUNDS = (300, 500, 120, 120)
# the same from weights that were fitted before. Its last turn is the skin's last: with 80 or 120 steps it was not at
# rest yet and folded through itself at the top of a raised arm
AGAIN = (60, 200, 80, 800)
CONTACTS = 25  # steps after which the structures beneath are looked up again
BESIDE = 400  # points that a thread works out at once, in all poses


def load():
    return tables.read(RIG / "drape.yaml")


def poses():
    """The poses of rig/drape.yaml, as rig/motion/ writes them. The bends of a joint come as often as each other, in an
    order of its own."""
    data = load()
    arms = [{"upper_arm": dict(zip(("flexion", "abduction", "horizontal", "rotation"), row)),
             "shoulder": dict(zip(("elevation",), row[4:]))} for row in data["arm"]]  # fmt: skip
    legs = [dict(zip(("flexion", "abduction", "rotation"), row)) for row in data["leg"]]
    count = data["times"] * len(arms)
    # steps without a common divisor bring an arm together with another leg each time
    out = [arms[k % len(arms)] | {"thigh": legs[7 * k % len(legs)]} for k in range(count)]
    order = np.random.default_rng(0)
    for name, angles in data["bent"].items():
        joint, rotation = name.split(".")
        for spec, k in zip(out, order.permutation(count)):
            spec[joint] = {rotation: angles[k % len(angles)]}
    return out


def matrices(skeleton, spec):
    """Skin matrices of a pose given as in rig/motion/."""
    return pose.skin_matrices(skeleton, pose.world_matrices(skeleton, pose.Motion(skeleton, []).solve(spec)))


def _hangs(skeleton, joint, name):
    """Whether a joint hangs on the one of that name."""
    root = skeleton.index(name)
    while joint > root:
        joint = skeleton.parents[joint]
    return joint == root


def _simplex(W):
    """The nearest weights that are not negative and sum to one, row by row."""
    ordered = -np.sort(-W, axis=1)
    over = np.cumsum(ordered, axis=1) - 1
    count = (ordered * np.arange(1, W.shape[1] + 1) > over).sum(axis=1)
    return np.maximum(W - (over[np.arange(len(W)), count - 1] / count)[:, None], 0)


class _Sheet:
    """The right half of the skin round the points that are free, as edges with their length and share of the area; an
    edge over the midline ends in the mirror image of a point of the right half."""

    def __init__(self, V, F, mirror, free):
        right = V[:, 0] <= 0
        edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        area = np.tile(meshops.face_areas(V, F) / 3, 3)
        edges, back = np.unique(edges, axis=0, return_inverse=True)
        area = np.bincount(back.ravel(), area)
        a, b = edges.T
        swap = ~right[a]
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        over = ~right[b]
        end = np.where(over, mirror[b], b)
        keep = right[a] & (free[a] | free[end])
        a, b, area, over, end = a[keep], b[keep], area[keep], over[keep], end[keep]
        self.length = np.linalg.norm(V[a] - V[b], axis=1)
        self.points, ends = np.unique(np.r_[a, end], return_inverse=True)
        self.a, self.b = ends[: len(a)], ends[len(a) :]
        self.over, area = over, np.where(over, area / 2, area)
        self.cost = area / np.maximum(self.length, 0.0015) ** 2
        n, e = len(self.points), len(a)
        rows, ones = np.tile(np.arange(e), 2), np.ones(e)

        def step(crossing):
            """What an edge spans, from the values at the points; of what turns its sign in the mirror with 1."""
            return csr_matrix((np.r_[ones, np.where(over, crossing, -1.0)], (rows, np.r_[self.a, self.b])),
                              shape=(e, n), dtype=np.float32)  # fmt: skip

        self.steps = (step(1.0), step(-1.0), step(-1.0))
        self.backs = [step.T.tocsr().astype(float) for step in self.steps]  # and from the edges back to their points
        self.touch = abs(self.backs[0])  # what the edges of a point have together
        self.area = np.bincount(np.r_[self.a, self.b], np.r_[area, area] / 2, minlength=n)
        self.degree = np.bincount(np.r_[self.a, self.b], np.r_[self.cost, self.cost], minlength=n)
        within = self.steps[1][~over]
        self.graph = within.T @ within.multiply(self.cost[~over, None]).tocsr()  # its Laplacian
        self.beside = eye(n, format="csr") - diags(1 / self.graph.diagonal()) @ self.graph  # the mean of its neighbours
        self.beside.data = np.maximum(self.beside.data, 0)
        self.beneath = self.beside.T.tocsr()  # the same from a point to those that it is a neighbour of


class Under:
    """The faces of the structures under the skin, posed: what it lies on; and in the last poses the skins `laid` over
    them, off which each point may lie by `proud` metres. `faces`: the skin's own, between the points given to pull."""

    def __init__(self, V, m, poses_, laid=(), proud=0.0, faces=None):
        self.laid, self.proud, self.faces = laid, proud, faces
        layers = [la for la in m.layers.values()]
        P, N = (np.concatenate([getattr(la, a) for la in layers]).astype(float) for a in ("V", "N"))
        joints, weights = (np.concatenate([getattr(la, a) for la in layers]) for a in ("joints", "weights"))
        distance, nearest = cKDTree(V).query(P, workers=-1, distance_upper_bound=NEAR)
        near = np.isfinite(distance) & (P[:, 0] < 0.01)
        near[near] = ((V[nearest[near]] - P[near]) * N[near]).sum(axis=1) > 0.6 * distance[near]
        P, N, joints, weights = P[near], N[near], joints[near], weights[near].astype(float)
        self.rest = cKDTree(P)

        def posed(M):
            at = pose.skin(P, joints, weights, M).astype(np.float32)
            turned = [w[:, None] * np.einsum("nij,nj->ni", M[j, :3, :3], N) for j, w in zip(joints.T, weights.T)]
            n = np.sum(turned, axis=0)
            return at, (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)).astype(np.float32), cKDTree(at)

        self.at, self.normal, self.trees = zip(*parallel.tmap(posed, poses_))

    def _turned(self, x, out):
        """Which of the points x (n, 3) belong to a face that lies inside out, by the way `out` of what is laid."""
        a, b, c = (x[self.faces[:, k]] for k in range(3))
        over = (np.cross(b - a, c - a) * out[self.faces].sum(axis=1)).sum(axis=1) < 0
        turned = np.zeros(len(x), bool)
        turned[self.faces[over]] = True
        return turned

    def pull(self, x, depth):
        """For posed points x (n, poses, 3) of the `depth` they have at rest and are to have at most, both metres: where
        each is to go (n, poses, 3) and how much that counts (n, poses): out of what it sinks into, back to what it
        stands off. Where the skin over a raised arm runs over a hollow the other poses leave it that room."""
        to, much = np.empty_like(x), np.empty(x.shape[:2], np.float32)
        said, first = np.zeros(x.shape[:2], bool), len(self.trees) - len(self.laid)

        def on_laid(p):
            off, out, said[:, p] = self.laid[p - first](x[:, p])
            off = off - self.proud + PLEAT * self._turned(x[:, p], out)
            back = np.clip(off, -SLACK, SLACK) - off
            to[:, p] = x[:, p] + back[:, None] * out
            much[:, p] = np.where(back != 0, LAID, 0)
            return np.where(said[:, p], self.trees[p].query(to[:, p])[0], 0)

        least = np.minimum(depth[0], LEAST)
        most = np.max([depth[1], *parallel.tmap(on_laid, range(first, len(self.trees)))], axis=0) + LOOSE

        def in_pose(p):
            own = np.flatnonzero(~said[:, p])
            at = x[own, p]
            distance, k = self.trees[p].query(at)
            away = at - self.at[p][k]
            out = (away * self.normal[p][k]).sum(axis=1)
            sunk = (out < least[own]) & (distance < NEAR)
            off = distance > most[own]
            goes = at + np.where(sunk[:, None], (least[own] - out)[:, None] * self.normal[p][k], 0)
            goes[off] = self.at[p][k[off]] + away[off] * (most[own[off]] / distance[off])[:, None]
            to[own, p] = goes
            much[own, p] = np.where(off, LIFT, np.where(sunk, SINK, 0))

        parallel.tmap(in_pose, range(len(self.trees)))
        return to, much


def _healed(fit, sheet, M, H, moves, middle, twin, open_):
    """The weights `fit` with those of points that a pose moves out of line with the points round them found anew: of
    all choices of four joints the one that brings the point nearest to where the weights round it would take it. `M`
    the poses' matrices, `H` the points with a one, `moves` which may change, `middle` those of the midline, whose
    weights for the right side's joints stand for both sides', `open_` the joints each may take."""
    fit = fit.copy()
    paired = twin != np.arange(len(twin))
    left = paired & (fit[middle].sum(axis=0) == 0)
    healed = set()
    for _ in range(5):
        wanted = sheet.beside @ fit
        wanted[middle] += np.where(paired, wanted[middle][:, twin], 0)
        wanted[np.ix_(middle, left)] = 0
        wanted *= open_
        found = 0
        for i in np.flatnonzero(moves)[_out_of_line(fit[moves], wanted[moves], M, H[moves], middle[moves])]:
            joints = np.flatnonzero((wanted[i] > 0.004) | (fit[i] > 0))
            places = _places(M, joints, H[i], middle[i])
            target = wanted[i, joints] @ places / wanted[i, joints].sum()
            off = np.sqrt(((fit[i, joints] @ places - target) ** 2).reshape(-1, 3).sum(axis=1).max())
            if off < OUT_OF_LINE:
                continue
            joints = joints[np.argsort(-wanted[i, joints], kind="stable")[:8]]
            places = _places(M, joints, H[i], middle[i])
            takes = np.where(middle[i] & paired[joints], 2, 1)
            # of joints that the poses hardly tell apart the weights round it say how much each gets
            places = np.hstack([places, ALIKE * np.sqrt(len(M)) * np.eye(len(joints))])
            target = np.r_[target, ALIKE * np.sqrt(len(M)) * wanted[i, joints]]
            best, weights = np.inf, None
            for four in combinations(range(len(joints)), min(4, len(joints))):
                four = tuple(np.array(four)[np.cumsum(takes[list(four)]) <= 4])
                B = places[list(four)]
                w, cost = _nearest_mix(B, target)
                if cost < best:
                    best, weights = cost, (joints[list(four)], w)
            fit[i] = 0
            fit[i, weights[0]] = weights[1]
            found += 1
            healed.add(i)
        if not found:
            break
    return fit, len(healed)


def _out_of_line(fit, wanted, M, H, middle):
    """Which points the poses may move OUT_OF_LINE or further from where the weights `wanted` would take them with those
    of the joints that count there, as `_healed` measures it: all it finds, and those within rounding of it."""
    counts = (wanted > 0.004) | (fit > 0)
    apart = np.where(counts, fit - wanted / np.where(counts, wanted, 0).sum(axis=1, keepdims=True), 0)
    used = np.flatnonzero(apart.any(axis=0))

    def moved(posed):
        turned = (apart[:, used] @ posed[used, :3].reshape(len(used), -1)).reshape(-1, 3, 4)
        way = np.einsum("nab,nb->na", turned, H)
        way[middle, 0] = 0
        return (way * way).sum(axis=1)

    return np.max(parallel.tmap(moved, M), axis=0) > (0.999 * OUT_OF_LINE) ** 2


def _places(M, joints, point, middle):
    """Where each of `joints` alone would take a point in every pose, a row each; in the `middle` both sides' do."""
    places = np.einsum("pjab,b->jpa", M[:, joints, :3], point)
    if middle:
        places[..., 0] = 0
    return places.reshape(len(joints), -1)


def _nearest_mix(B, target):
    """Weights, not negative and summing to one, whose mix of the rows of B comes nearest to `target`, and how near."""
    kept = np.ones(len(B), bool)
    while True:
        rows = B[kept] - target
        G = rows @ rows.T
        w = np.linalg.solve(G + 1e-9 * (1 + np.trace(G)) * np.eye(len(G)), np.ones(len(G)))
        w /= w.sum()
        if (w >= 0).all() or len(w) == 1:
            break
        kept[np.flatnonzero(kept)[w.argmin()]] = False
    out = np.zeros(len(B))
    out[kept] = w
    return out, float(((w @ rows) ** 2).sum())


class _Fit:
    """The search for the weights of the points of a sheet: `joints` those each may take weight from, `start` the
    weights they came with, both a row a point.

    A step is worked out in threads, each over some of the poses, of the points or of the joints. Every sum runs over
    the edges of a point, over its poses or over its joints and stays whole within one part, so that how the work is
    divided changes no bit of the result."""

    def __init__(self, sheet, M, H, joints, start, middle, moves, under, depth, price):
        self.sheet, self.joints, self.start, self.moves = sheet, joints, start, moves
        self.under, self.depth, self.price = under, depth, price
        n, k = joints.shape
        # where each joint alone would take a point, from the mean of them
        A = np.empty((n, len(M), 3, k), np.float32)

        def alone(p):
            A[:, p] = np.einsum("nkij,nj->nik", M[p][joints][:, :, :3], H)

        parallel.tmap(alone, range(len(M)))
        A[middle, :, 0] = 0
        self.centre = A.mean(axis=3)
        self.places = A - self.centre[..., None]
        self.used, column = np.unique(joints, return_inverse=True)
        self.at = np.repeat(np.arange(n), k) * len(self.used) + column.ravel()
        self.poses = parallel.runs(len(M), max(parallel.BLOCK // len(sheet.length), 1))
        self.rows = parallel.runs(n, BESIDE)
        self.columns = parallel.runs(len(self.used), -(-len(self.used) // parallel.jobs()))
        alike = parallel.tmap(lambda r: np.einsum("npck,npcl->nkl", self.places[r], self.places[r]), self.rows)
        self.alike = np.concatenate(alike) / len(M)  # how the places go together
        self.size = size = np.linalg.eigvalsh(self.alike)[:, -1]
        self.sizes = np.einsum("npck,npck->np", self.places, self.places, dtype=float)  # and at most in every pose
        self.fair = FAIR * sheet.degree
        steep = abs(sheet.graph) @ ((abs(sheet.graph) @ np.ones(n)) / sheet.area)
        self.bound = 4 * sheet.degree * (size + SMOOTH) + 2 * sheet.area * STAY + 2 * EVEN * steep
        self.bound += 4 * (self.fair * size + sheet.beside.T @ (self.fair * size))

    def spread(self, values):
        """Values by a point's joints as columns of all joints."""
        full = np.zeros(len(values) * len(self.used))
        full[self.at] = values.ravel()  # a point has each of its joints once
        return full.reshape(len(values), -1)

    def beyond(self, values, takes, each=parallel.tmap):
        """Whether a point has four stronger joints than each of its own, by how far it would move without one, taken
        with the points round it: they are to keep the same ones. `takes`: how many of the four each counts as;
        `each(fn, parts)` runs a function over parts of the work in threads."""
        mix = np.einsum("nkl,nl->nk", self.alike, values)
        away = np.einsum("nkk->nk", self.alike) - 2 * mix + (values * mix).sum(axis=1)[:, None]
        full = self.spread(values * np.sqrt(np.maximum(away, 0.003**2)))

        def evened(part):
            own = full[:, part]
            for _ in range(AROUND):
                own = (own + self.sheet.beside @ own) / 2
            full[:, part] = own

        each(evened, self.columns)
        order = np.argsort(-full.ravel()[self.at].reshape(values.shape), axis=1, kind="stable")
        out = np.empty(values.shape, bool)
        np.put_along_axis(out, order, np.cumsum(np.take_along_axis(takes, order, axis=1), axis=1) > 4, axis=1)
        return out

    def _stretched(self, x):
        """Of points `x` in some poses: (the edges between them, axis by axis, their lengths, how much longer they are
        than without load, what that costs, how far past FREE they are stretched)."""
        sheet = self.sheet
        spans = [step @ x[..., c] for c, step in enumerate(sheet.steps)]
        now = np.sqrt(sum(s * s for s in spans))
        change = now - REST * sheet.length[:, None]
        over = np.clip(now / sheet.length[:, None] - 1 - FREE, 0, MOST)
        return spans, now, change, sheet.cost[:, None] * np.where(change > 0, 1 + STIFF * over**2, SHRUNK), over

    def _bound(self, x, much, each):
        """What the steps are divided by, a point each: they are as short as its edges and what it lies on, `much`, ask,
        pose by pose, or as the steepest pose would if all were like it, where that is less."""
        sheet, firm = self.sheet, np.maximum(much, SINK)

        def steep(part):
            over = self._stretched(x[:, part])[-1]
            by_edge = sheet.cost[:, None] * STIFF * over * (3 * over + 2 * (FREE + 1 - REST))
            by_point = sheet.touch @ by_edge
            return by_edge.max(axis=1), (by_point * self.sizes[:, part]).sum(axis=1)

        most, all_ = zip(*each(steep, self.poses))
        edges = np.minimum((sheet.touch @ np.max(most, axis=0)) * self.size, np.sum(all_, axis=0) / x.shape[1])
        lies = np.minimum(firm.max(axis=1) * self.size, (firm * self.sizes).mean(axis=1))
        return self.bound + 5.2 * edges + 2 * sheet.area * lies

    def _pull(self, x, to, much, force, each):
        """What the stretched edges and the structures beneath do to the points `x` in every pose, into `force`."""
        sheet = self.sheet

        def pulled(part):
            spans, now, change, cost, _ = self._stretched(x[:, part])
            pull = 2 * cost * change / np.maximum(now, 1e-9)
            g = np.stack([back @ (pull * s) for back, s in zip(sheet.backs, spans)], axis=-1).astype(np.float32)
            g += (2 * sheet.area[:, None] * much[:, part])[..., None] * (x[:, part] - to[:, part])
            force[:, part] = g

        each(pulled, self.poses)

    def _uneven(self, y, alone, each):
        """How far the weights `y` run unevenly from point to point, as columns of all joints: by where that takes the
        points, and unless `alone` by how they step and bend."""
        sheet, full = self.sheet, self.spread(y)
        off, even = np.empty_like(full), np.zeros_like(full)

        def apart(part):
            own = full[:, part]
            off[:, part] = own - sheet.beside @ own
            if not alone:
                bend = sheet.graph @ own
                even[:, part] = SMOOTH * bend + EVEN * (sheet.graph @ (bend / sheet.area[:, None]))

        each(apart, self.columns)
        off = off.ravel()[self.at].reshape(y.shape)
        off = self.spread(self.fair[:, None] * np.einsum("nkl,nl->nk", self.alike, off))

        def back(part):
            own = off[:, part]
            even[:, part] = own - sheet.beneath @ own + even[:, part]

        each(back, self.columns)
        return even.ravel()[self.at].reshape(y.shape)

    def descend(self, w, steps, barred, takes=None, alone=False):
        """The weights after so many steps of accelerated descent from `w`; those `barred` stay none. With `takes` the
        weight beyond four joints costs more and more; `alone`: neighbours have joints of their own by then, and only
        what they move counts, not how alike their weights are. Also the share of the skin over twice its length and
        the mean strain at the end."""
        sheet, poses_ = self.sheet, self.places.shape[1]
        w = before = _simplex(np.where(barred, -1e3, w))
        speed, x, force = 1.0, np.empty_like(self.centre), np.empty_like(self.centre)

        def posed(part):
            x[part] = self.centre[part] + np.einsum("npck,nk->npc", self.places[part], y[part].astype(np.float32))

        def by_joint(part):
            return np.einsum("npck,npc->nk", self.places[part], force[part])

        with parallel.threads() as pool:
            each = lambda fn, parts: list(pool.map(fn, parts))  # noqa: E731
            for k in range(steps):
                faster = (1 + np.sqrt(1 + 4 * speed**2)) / 2
                y = w + (speed - 1) / faster * (w - before)
                each(posed, self.rows)
                if k % CONTACTS == 0:
                    to, much = self.under.pull(x, self.depth)
                    bound = self._bound(x, much, each)
                self._pull(x, to, much, force, each)
                slope = np.concatenate(each(by_joint, self.rows)) / poses_
                if not alone:
                    slope += 2 * STAY * sheet.area[:, None] * (y - self.start)
                slope += 2 * self._uneven(y, alone, each) + self.price * sheet.area[:, None]
                if takes is not None:
                    beyond = self.beyond(y, takes, each)
                    slope += SPARE * min(1.0, 1.5 * k / steps) * sheet.area[:, None] * beyond
                new = _simplex(np.where(barred, -1e3, y - slope / bound[:, None]))
                new[~self.moves] = w[~self.moves]
                if ((y - new) * (new - w)).sum() > 0:  # the momentum points uphill: begin it anew
                    faster = 1.0
                before, w, speed = w, new, faster
        _, now, change, cost, _ = self._stretched(x)
        share = np.average((now > 2 * sheet.length[:, None]).mean(axis=1), weights=sheet.cost * sheet.length**2)
        return w, share, np.sqrt((cost * change**2).sum() / poses_ / sheet.area.sum())


def fitted(V, F, W, wide, mirror, m, free, log=print, rounds=ROUNDS, laid=(), thick=0.0, proud=0.0):
    """The weights W (n, J) of a skin, those of its points `free` fitted over `poses` and those of the skins `laid` over
    raised arms (outline.Raised); `wide` are W spread over REACH of the skin, `rounds` the steps of the search. `thick`:
    metres of skin and fat at each point, `proud`: metres it stands off what is laid beyond them. Mirrored points keep
    mirrored weights, and no point has more than four."""
    sk = m.skeleton
    M = np.array([matrices(sk, spec) for spec in poses()] + [skin.matrices for skin in laid])
    sheet = _Sheet(V, F, mirror, free)
    at, moves = sheet.points, free[sheet.points]
    middle, side = mirror[at] == at, np.abs(V[at, 0])
    twin = sk.mirror
    paired = twin != np.arange(len(twin))
    girdle = np.array([_hangs(sk, j, "spine_05") for j in range(len(sk.names))]) & paired
    of_left = np.array([name.endswith("_l") for name in sk.names])
    # joints that a point has no part of: a shoulder's near the midline, and the other side's anywhere
    never = girdle & ((side < MIDDLE[0])[:, None] | (of_left & ~middle[:, None]))
    given, spread_out = W[at], wide[at]
    for values in (given, spread_out):  # a point of the midline takes both sides' joints alike: as one, the right one
        values[middle] += np.where(paired, values[middle][:, twin], 0)
        values[np.ix_(middle, of_left)] = 0
        values[moves[:, None] & never] = 0
    given /= given.sum(axis=1, keepdims=True)
    H = np.c_[V[at], np.ones(len(at))]
    thick, proud = (np.broadcast_to(metres, len(V))[at] for metres in (thick, proud))
    of = np.full(len(V), -1)
    of[at] = np.arange(len(at))
    under = Under(V, m, M, laid, proud, of[F[(of[F] >= 0).all(axis=1)]])
    depth = under.rest.query(V[at], workers=-1)[0]
    depth = depth, np.maximum(depth, thick)

    def fit_of(order):
        """The search with the JOINTS joints of each point that are first by `order`; how many of the four each takes,
        and which no point here may have."""
        joints = np.argsort(-order, axis=1, kind="stable")[:, :JOINTS]
        over = girdle[joints] & (side < MIDDLE[1])[:, None]  # a shoulder's joint near the midline
        price = SPARE * np.where(over, 1 - (side / MIDDLE[1])[:, None], 0)
        found = _Fit(sheet, M, H, joints, np.take_along_axis(given, joints, axis=1), middle, moves, under, depth, price)
        takes = np.where(middle[:, None] & paired[joints], 2, 1)  # a joint of both sides two
        return found, takes, moves[:, None] & np.take_along_axis(never, joints, axis=1)

    fit, takes, barred = fit_of(np.maximum(given, np.where(moves[:, None], spread_out, 0)))
    w, before, strain = fit.descend(fit.start, 1, barred)
    log(f"the skin's weights as given: {before:.2%} of it over twice its length in {len(M)} poses, strain {strain:.3f}")
    w, _, _ = fit.descend(fit.start, rounds[0], barred)
    w, _, _ = fit.descend(w, rounds[1], barred, takes)
    spare = fit.beyond(w, takes) | barred
    for turn in range(HEAL + 1):  # settle all together, then give single points out of line other joints
        w, share, strain = fit.descend(w, rounds[3 if turn == HEAL else 2], spare, alone=True)
        full = np.zeros_like(given)
        np.put_along_axis(full, fit.joints, w, axis=1)
        full, healed = _healed(full, sheet, M, H, moves, middle, twin, ~never)
        log(f"with four joints to a point {share:.2%} over twice its length, strain {strain:.3f}; {healed} points of a "
            "side brought back into line with the skin round them")  # fmt: skip
        if turn < HEAL:
            fit, takes, barred = fit_of(full + (full > 0) + sheet.beside @ full)
            w = np.take_along_axis(full, fit.joints, axis=1)
            spare = (w == 0) | barred
    full[middle] = (full[middle] + full[middle][:, twin]) / 2
    out = W.copy()
    out[at[moves]] = full[moves]
    left = np.flatnonzero(V[:, 0] > 0)
    out[left] = out[mirror[left]][:, sk.mirror]
    return out
