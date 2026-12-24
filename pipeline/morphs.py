"""What joints alone cannot give the skin of a raised arm: morphs that move it beside them (ADR 44).

A point has four joints, and between those of the trunk and those of the arm the skin of the armpit comes to lie in
creases, some 3 mm off where it belongs. A morph says how far points go at rest, before the joints turn them, and its
rule how much of it a pose takes: an entry of one joint's rotation against another's, less the entry at rest. The nine
entries of the upper arm's rotation against the chest serve every arm, those the search never saw as well, and as they
are plain functions of the pose nothing jumps where one key pose would give way to the next.

All of them are found at once, over arms all round the shoulder. With them the skin lies on the one laid over the raised
muscles (outline.Raised), evenly where its joints draw it far out or fold it, and where they do not, as they have it. An
arm that hangs or is held forward keeps the skin its joints give it: there arm and chest press the armpit closed.
"""

import copy

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import coo_matrix, diags, identity

from . import drape, meshops, model, pose, unfold

ARM, CHEST = "upper_arm", "spine_05"
ENTRIES = [(row, column) for row in range(3) for column in range(3)]
# metres from the shoulder, of which those up and down count less, and from the midline, over which it runs out
REACHES, RUNS, FLAT, MIDDLE = 0.34, 0.10, 0.75, 0.02
BENT = {"forearm_r": (0.0, 0.3), "neck_01": (0.45, 0.95)}  # and with a point's weight on what turns by itself
# an arm is held forward or hangs, and keeps its skin, while its bone points up and out to the side by less than this
UP, ASIDE = 0.2, 0.7
# what counts how much, beside each other: that the skin lies on the laid one, that it runs evenly, that an arm held
# forward keeps the skin its joints give it, that the border stays, and that a morph is no larger than it has to be
LAID, EVEN, KEPT, BORDER, SMALL = 60.0, 600.0, 6.0, 3.0, 0.02
FARTHEST = 0.02  # metres off the laid skin from which on it draws no harder
STEEP = 4, 0.95  # as how many an arm counts that goes up this steeply: as one, its fold ended in a hole
# times its length at rest from which on, and from which wholly, the skin itself is to run evenly: drawn out, and pushed
# together, where it lay in pleats
STRETCHED, SQUEEZED = (1.5, 2.2), (0.7, 0.4)
HOLLOW = 0.045  # and metres round the middle of the armpit
SPREAD = 0.017  # metres over which these places run out
ROUNDS, STEPS, WAY = 8, 60, 0.7  # rounds of the search, steps to solve each, and the share of its way that it goes
LIGHT, SOFT = 0.0085, 0.004  # metres over which the normals are evened out that the morphs give, and how small they are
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
    return [(skeleton.index(ARM + side), skeleton.index(CHEST), row, column) for row, column in ENTRIES]


class _Arms:
    """What each of the arms asks of the points of the patch: `laid` those with a laid skin, `others` skin matrices of
    those that keep the skin their joints give them."""

    def __init__(self, patch, V, W, skeleton, laid, others):
        self.laid = laid
        M = np.array([skin.matrices for skin in laid] + list(others))
        W, rest = W[patch.at], V[patch.at]
        self.much = pose.morph_weights(rules(skeleton, "_r"), M)
        self.turns = np.einsum("nj,pjab->pnab", W, M[:, :, :3, :3])
        self.placed = np.einsum("pnab,nb->pna", self.turns, rest) + np.einsum("nj,pja->pna", W, M[:, :, :3, 3])
        i, j = patch.edges.T
        n, pairs = len(rest), np.ones(len(i))
        beside = coo_matrix((pairs, (i, j)), shape=(n, n)).tocsr()
        self.bend = (diags(1 / np.asarray(beside.sum(axis=1)).ravel()) @ beside - identity(n)).tocsr()
        self.free = _step(patch.near / 0.5)
        arm = skeleton.index(ARM + "_r")
        up = np.array([(turns @ skeleton.bone(arm))[1] for turns in M[:, arm, :3, :3]])
        self.counts = 1 + (STEEP[0] - 1) * _step((up - STEEP[1]) / 0.04)
        at_rest = meshops.face_areas(rest, patch.F)
        area = np.bincount(patch.F.ravel(), np.repeat(at_rest / 3, 3), n)
        self.firm = LAID * patch.near * np.clip(area / area[patch.near > 0].mean(), 0.2, 3)
        kept = np.where(np.arange(len(M)) < len(laid), 0, KEPT)[:, None]
        self.stay = 1e-4 + BORDER * (1 - patch.near) ** 4 + kept * patch.near
        long = np.linalg.norm(rest[i] - rest[j], axis=1)
        self.even, self.rough = np.zeros((len(M), n)), self.bend_of(self.placed)
        for p, skin in enumerate(laid):
            P = self.placed[p]
            most, least, length = np.zeros(n), np.ones(n), np.linalg.norm(P[i] - P[j], axis=1) / long
            np.maximum.at(most, i, length)
            np.minimum.at(least, i, length)
            out = np.cross(P[patch.F[:, 1]] - P[patch.F[:, 0]], P[patch.F[:, 2]] - P[patch.F[:, 0]])
            size = np.linalg.norm(out, axis=1)
            _, way, here = skin(P)
            folded = ((out * way[patch.F].sum(axis=1)).sum(axis=1) < 0.9 * size) & (here[patch.F] > 0.5).all(axis=1)
            itself = _step((most - STRETCHED[0]) / (STRETCHED[1] - STRETCHED[0]))
            itself = np.maximum(itself, _step((SQUEEZED[0] - least) / (SQUEEZED[0] - SQUEEZED[1]))) * patch.near
            np.maximum.at(itself, patch.F.ravel(), np.repeat(folded * 1.0, 3))
            itself = np.clip(1.6 * patch.evening(rest, SPREAD)(itself), 0, 1)
            itself = np.maximum(itself, _step(1.5 - np.linalg.norm(P - skin.middle, axis=1) / HOLLOW)) * self.free
            self.rough[p] *= itself[:, None]  # elsewhere only what it moves by is to run evenly: relief stays
            weight = np.bincount(patch.F.ravel(), np.repeat(np.maximum(size, 2 * at_rest), 3), n)
            self.even[p] = self.counts[p] * EVEN * weight / weight[patch.near > 0].mean()

    def by_itself(self):
        """The same for the raised arms alone, each of which moves its points as it likes."""
        own, count = copy.copy(self), len(self.laid)
        own.placed, own.even, own.rough, own.stay = (a[:count] for a in (self.placed, self.even, self.rough, self.stay))
        own.much, own.turns = np.eye(count), np.tile(np.eye(3), (*own.placed.shape[:2], 1, 1))
        return own

    def bend_of(self, x):
        """How far the points of every arm (p, n, 3) lie off the mean of those round them."""
        return np.stack([self.bend @ P for P in x])

    def pull(self, x):
        """Where the laid skins hold the points x (p, n, 3): how much, the way out, and how far off they are."""
        hold, way, off = np.zeros(x.shape[:2]), np.zeros(x.shape), np.zeros(x.shape[:2])
        for p, skin in enumerate(self.laid):
            metres, way[p], here = skin(x[p])
            hold[p], off[p] = self.counts[p] * self.firm * here, np.clip(metres, -FARTHEST, FARTHEST)
        return hold, way, off


class _Search:
    """The morphs of a patch, found round by round: the whole problem made linear where the skin then lies, and solved
    by conjugate gradients, with a block a point to go by."""

    def __init__(self, arms):
        self.arms, self.count, self.free = arms, arms.much.shape[1], arms.free[:, None, None]
        self.squares = np.einsum("pk,pl->pkl", arms.much, arms.much)
        self.bends = np.stack([arms.bend.multiply(arms.bend).T @ even for even in arms.even])

    def moved(self, D):
        """Where the morphs take the points in every arm, (p, n, 3)."""
        return np.einsum("pnab,pk,nkb->pna", self.arms.turns, self.arms.much, D * self.free, optimize=True)

    def back(self, force):
        """What a force on the points in every arm asks of the morphs."""
        return np.einsum("pnab,pk,pna->nkb", self.arms.turns, self.arms.much, force, optimize=True) * (
            self.free / len(force)
        )

    def unbent(self, rough):
        return np.stack([self.arms.bend.T @ (even[:, None] * r) for even, r in zip(self.arms.even, rough)])

    def asked(self, D, hold, way):
        x = self.moved(D)
        held = (hold * (way * x).sum(axis=2))[..., None] * way
        return self.back(held + self.arms.stay[..., None] * x + self.unbent(self.arms.bend_of(x))) + SMALL * D

    def blocks(self, hold, way):
        """The inverse of what a point's own morphs ask, without those round it."""
        poses, n = hold.shape
        own = np.einsum("pn,pna,pnb->pnab", hold, way, way) + (self.arms.stay + self.bends)[..., None, None] * np.eye(3)
        own = np.einsum("pnca,pncd,pndb->pnab", self.arms.turns, own, self.arms.turns, optimize=True)
        block = np.einsum("pkl,pnab->nkalb", self.squares, own, optimize=True).reshape(n, 3 * self.count, -1)
        return np.linalg.inv(block * self.free**2 / poses + SMALL * np.eye(3 * self.count))

    def solved(self, D):
        """The morphs that would be best if the laid skins ran on as they do where the morphs D take the points; and how
        far off them the skin lies there, metres."""
        go = self.moved(D)
        hold, way, off = self.arms.pull(self.arms.placed + go)
        asks = (hold * ((way * go).sum(axis=2) - off))[..., None] * way - self.unbent(self.arms.rough)
        block = self.blocks(hold, way)

        def near(r):
            return np.einsum("nab,nb->na", block, r.reshape(len(r), -1)).reshape(r.shape)

        x = D
        r = self.back(asks) - self.asked(x, hold, way)
        z = near(r)
        ahead, size = z, (r * z).sum()
        for _ in range(STEPS):
            q = self.asked(ahead, hold, way)
            length = size / (ahead * q).sum()
            x, r = x + length * ahead, r - length * q
            z = near(r)
            size, last = (r * z).sum(), size
            ahead = z + size / last * ahead
        return x, np.sqrt((off[hold > 0] ** 2).mean())

    def run(self):
        """The morphs (n, morphs, 3), and how far off the laid skins the skin lies without and with them, metres."""
        D, off = np.zeros((self.arms.placed.shape[1], self.count, 3)), []
        for _ in range(ROUNDS):
            best, metres = self.solved(D)
            D = D + WAY * (best - D)
            off.append(metres)
        return D * self.free, off[0], off[-1]


def _region(V, F, W, skeleton):
    """The part of the skin that takes morphs on the right, round the shoulder, with a ring round it that stays."""
    far = np.linalg.norm((V - skeleton.positions[skeleton.index(ARM + "_r")]) * [1, FLAT, 1], axis=1)
    near = _step((REACHES - far) / RUNS) * _step(-V[:, 0] / MIDDLE)
    for name, (low, high) in BENT.items():
        near *= _step((high - W[:, skeleton.below(skeleton.index(name))].sum(axis=1)) / (high - low))
    return unfold._Patch(V, F, near)


def _held(skeleton):
    """Skin matrices of the arms of rig/drape.yaml, and of those that hang or are held forward."""
    arms = [drape.matrices(skeleton, spec) for spec in drape.arms()]
    chest, arm = skeleton.index(CHEST), skeleton.index(ARM + "_r")
    bones = [M[chest, :3, :3].T @ M[arm, :3, :3] @ skeleton.bone(arm) for M in arms]
    return arms, [M for M, bone in zip(arms, bones) if bone[1] < UP and -bone[0] < ASIDE]


def remixed(V, F, W, free, mirror, skeleton, laid, even, log=print):
    """The weights W with a new start for their last search (drape.fitted) where arm and trunk part. Held by both in
    equal parts, the points there meet in one place as an arm goes straight up in front: it turns by half a circle, and
    the skin was pinched to a point with creases like rays, out of which that search found no way. So each point takes
    the mix of joints that brings it nearest to where the skin would lie if every raised arm moved its points by itself,
    and an arm that hangs or is held forward leaves them; evened out over the skin by `even(values, metres)`."""
    patch, (_, others) = _region(V, F, W, skeleton), _held(skeleton)
    arms = _Arms(patch, V, W, skeleton, laid, others)
    alone = arms.by_itself()
    moved, before, after = _Search(alone).run()
    wanted = np.concatenate([alone.placed + np.moveaxis(moved, 1, 0), arms.placed[len(laid) :]])
    ways = np.stack([unfold._unit(patch.evening(P, LIGHT)(patch.normals(P))) for P in wanted])
    across = np.einsum("pna,pnb->npab", ways, ways) * (1 - ALONG) + np.eye(3) * ALONG
    across *= np.where(np.arange(len(wanted)) < len(laid), 1, HELD)[None, :, None, None]
    centre = skeleton.positions[skeleton.index(ARM + "_r")] + CROTCH
    near = _step((ROUND[1] - np.linalg.norm(V - centre, axis=1)) / (ROUND[1] - ROUND[0])) * (V[:, 0] < 0) * free
    joints = [skeleton.index(name) for name in MIXING]
    M = np.array([skin.matrices for skin in laid] + others)[:, joints, :3]
    some = np.flatnonzero(near[patch.at] > 0)
    new = W.copy()
    for k in some:
        places = np.einsum("pab,pjb->paj", across[k], M @ np.append(V[patch.at[k]], 1)).reshape(-1, len(joints))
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
        f"from {before * 1000:.1f} to {after * 1000:.1f} mm off the laid one")  # fmt: skip
    return out


def fitted(V, F, ways, W, mirror, skeleton, laid, log=print):
    """What the morphs of both sides, by `rules` the right ones first, add at weight 1 to the points of a skin (V, F) of
    weights W, its own mirror image by `mirror`, and to each of `ways`, directions that the joints are to turn to the
    way out of the posed skin: [metres, *directions], each (n, morphs, 3). `laid`: skins laid over raised arms
    (outline.Raised)."""
    patch, (arms, others) = _region(V, F, W, skeleton), _held(skeleton)
    D, before, after = _Search(_Arms(patch, V, W, skeleton, laid, others)).run()
    log(f"skin of raised arms {before * 1000:.1f} mm off the laid one, with its morphs {after * 1000:.1f}")
    turns = _turned(patch, V, ways, W, D, skeleton, arms + [skin.matrices for skin in laid])
    out = np.zeros((1 + len(ways), len(V), 2 * len(ENTRIES), 3))
    signs = np.array([(-1.0) ** ((row == 0) + (column == 0)) for row, column in ENTRIES])
    left = mirror[patch.at]
    for whole, part in zip(out, (D, *turns)):
        whole[patch.at, : len(ENTRIES)] = part
        whole[left, len(ENTRIES) :] = part * signs[None, :, None] * [-1, 1, 1]
    return out


def _turned(patch, V, ways, W, D, skeleton, matrices):
    """What the directions `ways` of the patch's points gain with the morphs D, so that the joints turn them to the
    normals of the posed skin, evened out: a renderer that takes a file's normals knows no others, and what lies beneath
    the skin is to stay beneath it."""
    much = pose.morph_weights(rules(skeleton, "_r"), np.array(matrices))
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
    found = np.linalg.solve(A / len(matrices) + SOFT * np.eye(3 * count), np.moveaxis(b, 0, 2) / len(matrices))
    return np.moveaxis(found, 2, 0).reshape(-1, *D.shape) * _step(patch.near / 0.5)[:, None, None]


def of_layer(skeleton, moves, turns):
    """The morphs of a layer, from what its points and their normals gain (n, morphs, 3): of each the points that it
    moves by a hundredth of a millimetre or more."""
    out = []
    for k, rule in enumerate(rules(skeleton, "_r") + rules(skeleton, "_l")):
        joint, _, row, column = rule
        at = np.flatnonzero((np.abs(moves[:, k]) > 1e-5).any(axis=1) | (np.abs(turns[:, k]) > 1e-3).any(axis=1))
        out.append(model.Morph(f"{skeleton.names[joint]}_{row}{column}", rule, at.astype(np.uint32),
                               moves[at, k].astype(np.float32), turns[at, k].astype(np.float32)))  # fmt: skip
    return out
