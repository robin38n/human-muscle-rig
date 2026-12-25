"""The skin of the armpit evened out as a raised arm shows it (ADR 44).

At rest arm and flank lie against each other, and the skin between the two is cut flat midway, with an edge where the
cut leaves the body. A raised arm shows that: a flat strip with sharp borders ran down the flank. So the skin round the
fold is evened out in poses that open it: posed, every point is to lie where the skin round it runs smoothly, and all
move along their normals at rest until the poses together come nearest to that. At rest the two sides stay apart, and
over what lies beneath there stays room for the thinnest layers.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags, identity, kron
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import drape, meshops

BESIDE = 0.022  # metres: skin that faces other skin nearer than this under the arm lies in the fold
UNDER_ARM, ELBOW, DEEP = 0.04, 0.02, 0.12  # looked for from this far under the shoulder to below the elbow, and so deep
FULL, OUT = 0.012, 0.045  # metres from the fold within which it is evened out wholly, and over which that runs out
WIDTH = 0.016  # metres over which the posed skin is evened out
LONG = 0.6  # share of what this takes off its longer forms that comes back
ROUNDS, STEP = 12, 0.7  # rounds, and the share of the way each goes
APART, SHARE = 0.0015, 0.42  # metres that stay between the two sides at rest, and the share of the rest a side may take
FAR, FINE = 0.03, 0.004  # metres up to which another side is looked for; metres over which moves and limits are evened
FLAT = 0.15  # least share of a move at rest that a pose has to show to say something about it
BACK = 40  # rounds of taking back what crosses
# the light (`lit`): metres round the shoulder in which normals are turned; the shares of the sky a point sees at rest
# from which its own normal begins to count and counts in full, and how much that is beside what the poses ask
REACHES, SEEN, OWN = 0.24, (0.25, 0.95), 4.0
KEEPS = (
    1e4  # what a point's own normal counts where nothing is to turn it: round the patch, and where the neck moves it
)
# metres over which the normals are evened out, and rounds of finding them: a hang and an arm held out to the side ask
# different ones of a point, and evened out less the light under the arm was in patches
SOFT, TURNS = 0.018, 8


def poses():
    return drape.load()["unfolded"]


def _fold(V, F, N, skeleton):
    """How much each point of the right side takes part, 0 to 1: all of it in the fold, less and less beside it."""
    shoulder, elbow = (skeleton.positions[skeleton.index(name)] for name in ("upper_arm_r", "forearm_r"))
    under = (V[:, 0] < -0.06) & (V[:, 1] < shoulder[1] - UNDER_ARM) & (V[:, 1] > elbow[1] - ELBOW)
    under &= np.abs(V[:, 2] - shoulder[2]) < DEEP
    skin = meshops.triangle_tree(V, F)
    within = [k for k in np.flatnonzero(under) if skin.ray_cast(V[k] + 1e-4 * N[k], N[k], BESIDE)[0] is not None]
    if not within:
        return np.zeros(len(V))
    near = np.clip(1 - (cKDTree(V[within]).query(V)[0] - FULL) / OUT, 0, 1)
    return near**2 * (3 - 2 * near) * (V[:, 0] < 0)


class _Patch:
    """The part of the skin that moves, with a ring round it that stays."""

    def __init__(self, V, F, near):
        faces = F[(near[F] > 0).any(axis=1)]
        self.at, corners = np.unique(faces, return_inverse=True)
        self.F, self.near = corners.reshape(-1, 3), near[self.at]
        self.edges = np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]])
        self.edges = np.unique(np.concatenate([self.edges, self.edges[:, ::-1]]), axis=0)

    def spread(self, P, width):
        """The Laplacian of the patch as it lies at P, by which values even out over `width`, as in
        cover_skin._diffuse."""
        i, j = self.edges.T
        rates = (width**2 / np.bincount(i, minlength=len(P)))[i] / np.maximum(((P[i] - P[j]) ** 2).sum(axis=1), 1e-12)
        graph = coo_matrix((rates, (i, j)), shape=(len(P), len(P))).tocsc()
        return diags(graph.sum(axis=1).A1, format="csc") - graph

    def evening(self, P, width):
        """The function that evens out values along the patch as it lies at P."""
        return splu((identity(len(P), format="csc") + self.spread(P, width)).tocsc()).solve

    def normals(self, P):
        return meshops.vertex_normals(P, self.F)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _limits(V, F, N, at, beneath, least):
    """Metres in (not positive) and out that the points `at` may move along their normals N at rest: in as far as what
    lies beneath leaves `least`, out by a share of the way to the other side of the fold."""
    skin, out = meshops.triangle_tree(V, F), np.full(len(at), FAR)
    for row, (v, n) in enumerate(zip(V[at], N)):
        gap = skin.ray_cast(v + 1e-4 * n, n, FAR)[3]
        if gap is not None:
            out[row] = SHARE * max(gap - APART, 0)
    return -np.maximum(beneath(V[at]) - least, 0), out


def evened(V, F, W, mirror, m, beneath, least, log=print):
    """The skin (V, F) of weights W, alike on both sides by `mirror`, evened out round the armpit. `beneath` gives
    the metres from points to the nearest structure at rest, of which one that moves in leaves `least`."""
    N = meshops.vertex_normals(V, F)
    near = _fold(V, F, N, m.skeleton)
    if not near.any():
        return V
    patch = _Patch(V, F, near)
    at, share, rest = patch.at, patch.near, V[patch.at]
    fine = patch.evening(rest, FINE)
    N = _unit(fine(fine(N[at])))
    low, high = _limits(V, F, N, at, beneath, least)
    for sign, limit in ((-1, low), (1, high)):  # a limit that jumps from point to point brought to an even one under it
        size = np.abs(limit)
        round_ = size.copy()
        np.minimum.at(round_, patch.edges[:, 0], size[patch.edges[:, 1]])
        limit[:] = sign * np.minimum(size, np.maximum(fine(round_), 0))
    M = np.array([drape.matrices(m.skeleton, spec) for spec in poses()])
    turns = np.einsum("nj,pjab->pnab", W[at], M[:, :, :3, :3])
    placed = np.einsum("pnab,nb->pna", turns, rest) + np.einsum("nj,pja->pna", W[at], M[:, :, :3, 3])
    ways = np.einsum("pnab,nb->pna", turns, N)  # where a move of one metre at rest takes a point in each pose
    metres, rough = np.zeros(len(at)), []
    for _ in range(ROUNDS):
        x = placed + ways * metres[:, None]
        step, told, off = np.zeros(len(at)), np.full(len(at), 1e-9), 0.0
        for p, P in enumerate(x):
            even = patch.evening(P, WIDTH * share)
            smooth = even(P)
            smooth = smooth + LONG * even(P - smooth)
            n = _unit(even(patch.normals(P)))
            go = ((smooth - P) * n).sum(axis=1)
            off += np.average(go**2, weights=share) / len(x)
            shown = (ways[p] * n).sum(axis=1)
            step += np.where(shown > FLAT, go * shown, 0)
            told += np.where(shown > FLAT, shown**2, 0)
        rough.append(np.sqrt(off))
        metres = np.clip(metres + STEP * share * fine(step / told), low, high)
    V, was, left = V.copy(), V, np.flatnonzero(V[:, 0] > 0)
    V[at] = rest + N * metres[:, None]
    V[left] = V[mirror[left]] * [-1, 1, 1]
    for _ in range(BACK):  # what now crosses goes back halfway, with the skin round it
        crossing = meshops.crossing(V, F)
        if not len(crossing):
            break
        again = np.zeros(len(V))
        again[crossing] = again[mirror[crossing]] = 1
        for _ in range(2):
            np.maximum.at(again, F.ravel(), np.repeat(0.7 * again[F].max(axis=1), 3))
        V = V + 0.5 * again[:, None] * (was - V)
    else:
        raise RuntimeError("The skin of the armpit still crosses itself")
    far = np.average(np.linalg.norm(V - was, axis=1)[at], weights=share)
    log(
        f"armpit evened out as a raised arm shows it: {(share > 0).sum()} points a side, moved by "
        f"{metres.min() * 1000:.1f} to {metres.max() * 1000:.1f} mm, on average {far * 1000:.1f}; "
        f"off an even skin by {rough[0] * 1000:.2f} mm before, {rough[-1] * 1000:.2f} after"
    )
    return V


def lit(V, F, N, W, seen, skeleton):
    """The normals N of the skin (V, F) of weights W, those round the armpit turned so that the light is right on a
    raised arm. What draws the skin turns a normal by the point's mix of matrices alone and knows nothing of how the
    skin round it opens: the end of the fold, whose sides face each other at rest, kept facing into it, and a jagged
    edge between light and dark ran round the arm. Where a point is `seen` at rest (the share of the sky, as shaded) it
    keeps its normal; one hidden in the fold takes the one that, turned so, comes nearest to the posed skin's in every
    pose."""
    shoulder, right = skeleton.positions[skeleton.index("upper_arm_r")], V[:, 0] < 0
    near = np.linalg.norm(V - shoulder, axis=1)
    patch = _Patch(V, F, np.where(right & (near < REACHES), 1.0, 0.0))
    at, n = patch.at, len(patch.at)
    turns, normals = [], []
    for spec in poses():
        M = drape.matrices(skeleton, spec)
        mix = np.einsum("nj,jab->nab", W[at], M[:, :3])
        P = np.einsum("nab,nb->na", mix, np.c_[V[at], np.ones(n)])
        turns.append(mix[:, :, :3])
        normals.append(patch.normals(P))
    turns, normals = np.stack(turns), np.stack(normals)
    share = np.clip((seen[at] - SEEN[0]) / (SEEN[1] - SEEN[0]), 0, 1)
    own = np.where(patch.near > 0, OWN * share**2 * (3 - 2 * share) + 0.02, KEEPS)
    # the poses hold the neck still and know nothing of its light, and the skin of a plain head ends on it
    own += KEEPS * W[np.ix_(at, [skeleton.index(name) for name in skeleton.joints("neck")])].sum(axis=1)
    even, eye = kron(patch.spread(V[at], SOFT), identity(3)), np.eye(3)
    rows = np.arange(3 * n).reshape(n, 3)
    block = np.repeat(rows, 3, axis=1).ravel(), np.tile(rows, 3).ravel()
    out = N[at]
    for _ in range(TURNS):  # each round with the lengths that the last one's come to in the poses
        long = np.linalg.norm(np.einsum("pnab,nb->pna", turns, out), axis=2)
        Q = turns / np.maximum(long, 0.05)[..., None, None]
        A = np.einsum("pnba,pnbc->nac", Q, Q) / len(Q) + own[:, None, None] * eye
        b = np.einsum("pnba,pnb->na", Q, normals) / len(Q) + own[:, None] * N[at]
        out = _unit(splu((coo_matrix((A.ravel(), block)) + even).tocsc()).solve(b.ravel()).reshape(n, 3))
    N = N.copy()
    N[at[patch.near > 0]] = out[patch.near > 0]
    return N
