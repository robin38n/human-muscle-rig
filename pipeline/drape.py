"""The skin's weights fitted over the range of motion, so that it stretches as little as it can (ADR 44).

Taken from the structures beneath it, the skin changes from the trunk's motion to the arm's within the few millimetres
at the end of the fold under the arm, and a raised arm stretched it there eleven times its length. Real skin slides: a
raised arm draws on the skin of the flank down to the waist. Here the weights of all points are found together. Over a
set of poses the skin is taken as a sheet that resists stretching, lies on the posed structures beneath it and does not
sink into them; what is sought are the weights that move it closest to that. They start from the given ones and stay
theirs where nothing pulls.
"""

from itertools import combinations

import numpy as np
import yaml
from scipy.sparse import csr_matrix, diags, eye
from scipy.spatial import cKDTree

from . import meshops, pose
from .paths import RIG

JOINTS = 10  # joints a point may take weight from: the strongest within REACH of it over the skin
REACH = 0.07  # metres over which joints are handed on to look for those
SMOOTH = 0.0006  # square metres: how much a step of the weights costs beside the stretch it makes
EVEN = 2e-7  # metres to the fourth: how much a bend of theirs costs, so that they run evenly from point to point
FAIR = 2.0  # how much it costs beside stretching that a pose moves a point out of line with those round it
MIDDLE = (0.012, 0.045)  # metres from the midline up to which no weight goes to a shoulder, and from which it is free:
# the two sides' would pull the skin over the spine apart
STAY = 0.02  # how much a point keeps to the weights it came with
SHRUNK = 0.35  # share of the cost of stretching that shrinking has: loose skin wrinkles
SINK = 3e3  # per square metre: the cost of sinking into what lies beneath
LIFT = 6e2  # and of standing off it
LOOSE = (1.5, 0.004)  # the skin may stand off by its depth at rest times the first and the second more
LEAST = 0.003  # metres of its depth that a point keeps where it has more
NEAR = 0.03  # metres under the skin up to which a structure's face carries it
SPARE = 15.0  # what the weight beyond a point's four strongest joints comes to cost
AROUND = 8  # rounds of taking a point together with its neighbours to say which its strongest are
HEAL, OUT_OF_LINE = 2, 0.001  # turns of giving points that a pose moves this many metres out of line other joints
ALIKE = 0.004  # metres that a change of a whole joint costs such a point in every pose
ROUNDS = (300, 500, 120)  # steps with all joints, while that cost grows, and with the four each point keeps, each turn
AGAIN = (60, 200, 80)  # the same from weights that were fitted before
CONTACTS = 25  # steps after which the structures beneath are looked up again


def load():
    return yaml.safe_load((RIG / "drape.yaml").read_text("utf-8"))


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
        self.area = np.bincount(np.r_[self.a, self.b], np.r_[area, area] / 2, minlength=n)
        self.degree = np.bincount(np.r_[self.a, self.b], np.r_[self.cost, self.cost], minlength=n)
        within = self.steps[1][~over]
        self.graph = within.T @ within.multiply(self.cost[~over, None]).tocsr()  # its Laplacian
        self.beside = eye(n, format="csr") - diags(1 / self.graph.diagonal()) @ self.graph  # the mean of its neighbours
        self.beside.data = np.maximum(self.beside.data, 0)


class Under:
    """The faces of the structures under the skin, posed: what it lies on."""

    def __init__(self, V, m, poses_):
        layers = [la for la in m.layers.values()]
        P, N = (np.concatenate([getattr(la, a) for la in layers]).astype(float) for a in ("V", "N"))
        joints, weights = (np.concatenate([getattr(la, a) for la in layers]) for a in ("joints", "weights"))
        distance, nearest = cKDTree(V).query(P, workers=-1, distance_upper_bound=NEAR)
        near = np.isfinite(distance) & (P[:, 0] < 0.01)
        near[near] = ((V[nearest[near]] - P[near]) * N[near]).sum(axis=1) > 0.6 * distance[near]
        P, N, joints, weights = P[near], N[near], joints[near], weights[near].astype(float)
        self.rest = cKDTree(P)
        self.at, self.normal, self.trees = [], [], []
        for M in poses_:
            self.at.append(pose.skin(P, joints, weights, M).astype(np.float32))
            turned = [w[:, None] * np.einsum("nij,nj->ni", M[j, :3, :3], N) for j, w in zip(joints.T, weights.T)]
            n = np.sum(turned, axis=0)
            self.normal.append((n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)).astype(np.float32))
            self.trees.append(cKDTree(self.at[-1]))

    def pull(self, x, depth):
        """For posed points x (n, poses, 3) of the depth they have at rest: where each is to go (n, poses, 3) and how
        much that counts (n, poses): out of what it sinks into, back to what it stands off."""
        to, much = np.zeros_like(x), np.zeros(x.shape[:2], np.float32)
        least, most = np.minimum(depth, LEAST), LOOSE[0] * depth + LOOSE[1]
        for p, tree in enumerate(self.trees):
            distance, k = tree.query(x[:, p], workers=-1)
            away = x[:, p] - self.at[p][k]
            out = (away * self.normal[p][k]).sum(axis=1)
            sunk = (out < least) & (distance < NEAR)
            off = distance > most
            to[:, p] = x[:, p] + np.where(sunk[:, None], (least - out)[:, None] * self.normal[p][k], 0)
            to[off, p] = self.at[p][k[off]] + away[off] * (most[off] / distance[off])[:, None]
            much[:, p] = np.where(off, LIFT, np.where(sunk, SINK, 0))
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
        for i in np.flatnonzero(moves):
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
    weights they came with, both a row a point."""

    def __init__(self, sheet, M, H, joints, start, middle, moves, under, depth, price):
        self.sheet, self.joints, self.start, self.moves = sheet, joints, start, moves
        self.under, self.depth, self.price = under, depth, price
        n, k = joints.shape
        # where each joint alone would take a point, from the mean of them
        A = np.empty((n, len(M), 3, k), np.float32)
        for p, posed in enumerate(M):
            A[:, p] = np.einsum("nkij,nj->nik", posed[joints][:, :, :3], H)
        A[middle, :, 0] = 0
        self.centre = A.mean(axis=3)
        self.places = A - self.centre[..., None]
        self.alike = np.einsum("npck,npcl->nkl", self.places, self.places) / len(M)  # how the places go together
        self.used, column = np.unique(joints, return_inverse=True)
        self.at = np.repeat(np.arange(n), k), column.ravel()
        size = np.linalg.eigvalsh(self.alike)[:, -1]
        self.fair = FAIR * sheet.degree
        steep = abs(sheet.graph) @ ((abs(sheet.graph) @ np.ones(n)) / sheet.area)
        self.bound = 4 * sheet.degree * (size + SMOOTH) + 2 * sheet.area * (SINK * size + STAY) + 2 * EVEN * steep
        self.bound += 4 * (self.fair * size + sheet.beside.T @ (self.fair * size))

    def spread(self, values):
        """Values by a point's joints as columns of all joints."""
        full = np.zeros((len(values), len(self.used)))
        np.add.at(full, self.at, values.ravel())
        return full

    def beyond(self, values, takes):
        """Whether a point has four stronger joints than each of its own, by how far it would move without one, taken
        with the points round it: they are to keep the same ones. `takes`: how many of the four each counts as."""
        mix = np.einsum("nkl,nl->nk", self.alike, values)
        away = np.einsum("nkk->nk", self.alike) - 2 * mix + (values * mix).sum(axis=1)[:, None]
        full = self.spread(values * np.sqrt(np.maximum(away, 0.003**2)))
        for _ in range(AROUND):
            full = (full + self.sheet.beside @ full) / 2
        order = np.argsort(-full[self.at].reshape(values.shape), axis=1, kind="stable")
        out = np.empty(values.shape, bool)
        np.put_along_axis(out, order, np.cumsum(np.take_along_axis(takes, order, axis=1), axis=1) > 4, axis=1)
        return out

    def descend(self, w, steps, barred, takes=None, alone=False):
        """The weights after so many steps of accelerated descent from `w`; those `barred` stay none. With `takes` the
        weight beyond four joints costs more and more; `alone`: neighbours have joints of their own by then, and only
        what they move counts, not how alike their weights are. Also the share of the skin over twice its length and
        the mean strain at the end."""
        sheet, poses_ = self.sheet, self.places.shape[1]
        w = before = _simplex(np.where(barred, -1e3, w))
        speed = 1.0
        for k in range(steps):
            faster = (1 + np.sqrt(1 + 4 * speed**2)) / 2
            y = w + (speed - 1) / faster * (w - before)
            x = self.centre + np.einsum("npck,nk->npc", self.places, y.astype(np.float32))
            if k % CONTACTS == 0:
                to, much = self.under.pull(x, self.depth)
            spans = [step @ x[..., c] for c, step in enumerate(sheet.steps)]
            now = np.sqrt(sum(s * s for s in spans))
            change = now - sheet.length[:, None]
            cost = sheet.cost[:, None] * np.where(change > 0, 1, SHRUNK)
            pull = 2 * cost * change / np.maximum(now, 1e-9)
            g = np.stack([step.T @ (pull * s) for step, s in zip(sheet.steps, spans)], axis=-1).astype(np.float32)
            g += (2 * sheet.area[:, None] * much)[..., None] * (x - to)
            slope = np.einsum("npck,npc->nk", self.places, g) / poses_
            full = self.spread(y)
            off = (full - sheet.beside @ full)[self.at].reshape(slope.shape)
            off = self.spread(self.fair[:, None] * np.einsum("nkl,nl->nk", self.alike, off))
            even = off - sheet.beside.T @ off
            if not alone:
                bend = sheet.graph @ full
                even += SMOOTH * bend + EVEN * (sheet.graph @ (bend / sheet.area[:, None]))
                slope += 2 * STAY * sheet.area[:, None] * (y - self.start)
            slope += 2 * even[self.at].reshape(slope.shape) + self.price * sheet.area[:, None]
            if takes is not None:
                slope += SPARE * min(1.0, 1.5 * k / steps) * sheet.area[:, None] * self.beyond(y, takes)
            new = _simplex(np.where(barred, -1e3, y - slope / self.bound[:, None]))
            new[~self.moves] = w[~self.moves]
            if ((y - new) * (new - w)).sum() > 0:  # the momentum points uphill: begin it anew
                faster = 1.0
            before, w, speed = w, new, faster
        share = np.average((change > sheet.length[:, None]).mean(axis=1), weights=sheet.cost * sheet.length**2)
        return w, share, np.sqrt((cost * change**2).sum() / poses_ / sheet.area.sum())


def fitted(V, F, W, wide, mirror, m, free, log=print, rounds=ROUNDS):
    """The weights W (n, J) of a skin, those of its points `free` fitted over `poses`; `wide` are W spread over REACH
    of the skin, `rounds` the steps of the search. Mirrored points keep mirrored weights, and no point has more than
    four."""
    sk = m.skeleton
    M = np.array([matrices(sk, spec) for spec in poses()])
    sheet = _Sheet(V, F, mirror, free)
    at, moves = sheet.points, free[sheet.points]
    middle, side = mirror[at] == at, np.abs(V[at, 0])
    twin = sk.mirror
    paired = twin != np.arange(len(twin))
    girdle = np.array([_hangs(sk, j, "spine_05") for j in range(len(sk.names))]) & paired
    given, spread_out = W[at], wide[at]
    for values in (given, spread_out):  # a point of the midline takes both sides' joints alike: as one, the right one
        values[middle] += np.where(paired, values[middle][:, twin], 0)
        values[np.ix_(middle, [name.endswith("_l") for name in sk.names])] = 0
        values[np.ix_(moves & (side < MIDDLE[0]), girdle)] = 0
    given /= given.sum(axis=1, keepdims=True)
    H = np.c_[V[at], np.ones(len(at))]
    under = Under(V, m, M)
    depth = under.rest.query(V[at], workers=-1)[0]

    def fit_of(order):
        """The search with the JOINTS joints of each point that are first by `order`; how many of the four each takes,
        and which no point here may have."""
        joints = np.argsort(-order, axis=1, kind="stable")[:, :JOINTS]
        over = girdle[joints] & (side < MIDDLE[1])[:, None]  # a shoulder's joint near the midline
        price = SPARE * np.where(over, 1 - (side / MIDDLE[1])[:, None], 0)
        found = _Fit(sheet, M, H, joints, np.take_along_axis(given, joints, axis=1), middle, moves, under, depth, price)
        takes = np.where(middle[:, None] & paired[joints], 2, 1)  # a joint of both sides two
        return found, takes, (moves & (side < MIDDLE[0]))[:, None] & girdle[joints]

    fit, takes, barred = fit_of(np.maximum(given, np.where(moves[:, None], spread_out, 0)))
    w, before, strain = fit.descend(fit.start, 1, barred)
    log(f"the skin's weights as given: {before:.2%} of it over twice its length in {len(M)} poses, strain {strain:.3f}")
    w, _, _ = fit.descend(fit.start, rounds[0], barred)
    w, _, _ = fit.descend(w, rounds[1], barred, takes)
    spare = fit.beyond(w, takes) | barred
    for turn in range(HEAL + 1):  # settle all together, then give single points out of line other joints
        w, share, strain = fit.descend(w, rounds[2], spare, alone=True)
        full = np.zeros_like(given)
        np.put_along_axis(full, fit.joints, w, axis=1)
        open_ = np.where(side < MIDDLE[0], 0, 1)[:, None] | ~girdle
        full, healed = _healed(full, sheet, M, H, moves, middle, twin, open_)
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
