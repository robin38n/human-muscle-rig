"""From the tissue at rest to what an app shows: skin weights, and a few shapes for what weights cannot do (ADR 64).

    y = sum over joints j of w_j T_j (X + sum over shapes k of c_k(q) d_k)

First the weights alone, fitted to the poses worked out: none negative, their sum 1, at most four joints a point, and
near alike on neighbours. Then shapes `d` in the rest pose, moved before the skinning, for what is left; they are found
in this forward model, so that no blend of turns has to be inverted. How much of each shape a pose takes, `c`, is read
off its joint turns by a smooth interpolation that is 0 in the rest pose (`forms.Form`).

Joints that move alike in all of the region's poses cannot be told apart by them: they are fitted as one, and what one
such group has of a point is shared out among its joints as before. So a region leaves alone what other joints do.
"""

from dataclasses import dataclass

import numpy as np

from .. import meshops, skin

ALIKE = 1e-9  # difference of two joints' matrices below which they move alike
SMOOTH = 3e-6  # m2, price of a difference of weights between neighbours, beside the squared distance it saves
STAY = 1e-7  # m2, price of a weight other than before
ROUNDS = 800


@dataclass
class Sample:
    """One pose worked out: the skin matrices (j, 4, 4) and where the points (n, 3) lie."""

    matrices: np.ndarray
    Y: np.ndarray


def _simplex(U):
    """The nearest rows that are not negative and sum to 1."""
    n = U.shape[1]
    high = -np.sort(-U, axis=1)
    over = np.cumsum(high, axis=1) - 1
    count = (high - over / np.arange(1, n + 1) > 0).sum(1)
    return np.maximum(U - (over[np.arange(len(U)), count - 1] / count)[:, None], 0)


def groups(samples):
    """The joints by how they move: a number for each joint, the same for those that move alike in all samples."""
    M = np.stack([s.matrices[:, :3] for s in samples], axis=1).reshape(len(samples[0].matrices), -1)
    first, number = [], np.zeros(len(M), int)
    for j, row in enumerate(M):
        for k, other in enumerate(first):
            if np.abs(row - M[other]).max() < ALIKE:
                number[j] = k
                break
        else:
            number[j] = len(first)
            first.append(j)
    return number


def _shares(W, number):
    """What each group of joints has of each point (n, g)."""
    out = np.zeros((len(W), number.max() + 1))
    for j, k in enumerate(number):
        out[:, k] += W[:, j]
    return out


def _steps(parents):
    """How many bones lie between every two joints of a skeleton (j, j)."""
    count = len(parents)
    ways = [[j] for j in range(count)]
    for way in ways:
        while parents[way[-1]] >= 0:
            way.append(int(parents[way[-1]]))
    out = np.zeros((count, count), int)
    for a, up in enumerate(ways):
        for b, other in enumerate(ways):
            meet = next((n for n, j in enumerate(up) if j in other), len(up))
            out[a, b] = meet + (other.index(up[meet]) if meet < len(up) else len(other))
    return out


def _spread(U, W, number, parents):
    """Weights (n, j) of the joints from the shares U of the groups: as W has them within a group, and where W has none
    of it that joint of the group which lies nearest to the one that has most of the point: what of the calf begins to
    go with the thigh is given to the thigh, though the hips and all above them move alike as the knee bends."""
    out, own, steps, most = np.zeros_like(W), _shares(W, number), _steps(parents), W.argmax(1)
    for k in range(U.shape[1]):
        joints, none = np.flatnonzero(number == k), np.flatnonzero(own[:, k] <= 1e-6)
        part = np.divide(
            W[:, joints], own[:, k : k + 1], out=np.zeros((len(W), len(joints))), where=own[:, k : k + 1] > 1e-6
        )
        part[none] = 0.0
        part[none, steps[most[none]][:, joints].argmin(1)] = 1.0
        out[:, joints] = U[:, k : k + 1] * part
    return out


def fit_weights(X, F, W, samples, parents, fixed=None, smooth=SMOOTH, stay=STAY, rounds=ROUNDS):
    """The weights (n, j) of points X that carry them nearest to where the samples have them. W: those before; `fixed`:
    {point: joint} of points that a bone holds, which keep to its joint."""
    number = groups(samples)
    U0, count = _shares(W, number), number.max() + 1
    lead = [int(np.flatnonzero(number == k)[0]) for k in range(count)]
    at = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    H, b = np.zeros((len(X), count, count)), np.zeros((len(X), count))
    for s in samples:
        A = np.einsum("gij,nj->ngi", s.matrices[lead, :3], at)
        H += np.einsum("ngi,nhi->ngh", A, A)
        b += np.einsum("ngi,ni->ng", A, s.Y)
    H, b = H / len(samples), b / len(samples)
    # a point's own terms are large, as positions are: only differences count, since the shares sum to 1
    mask = np.ones((len(X), count), bool)
    for p, joint in (fixed or {}).items():
        mask[p] = np.arange(count) == number[joint]
    beside = meshops.neighbour_mean(meshops.edges_of(F)[0], len(X))
    steep = np.linalg.eigvalsh(H - H.mean(axis=(1, 2), keepdims=True)).max(1) + 2 * smooth + stay

    def solve(U, mask):
        Z, t = U.copy(), 1.0
        for _ in range(rounds):
            g = np.einsum("ngh,nh->ng", H, Z) - b + smooth * (Z - beside @ Z) + stay * (Z - U0)
            g -= (g * mask).sum(1, keepdims=True) / mask.sum(1, keepdims=True)
            new = _simplex(np.where(mask, Z - g / steep[:, None], -1e3))
            t1 = (1 + np.sqrt(1 + 4 * t * t)) / 2
            Z, U, t = new + (t - 1) / t1 * (new - U), new, t1
        return U

    U = solve(_simplex(np.where(mask, U0, -1e3)), mask)
    # at most four joints a point: the groups that count least go first, and what is left is fitted again
    many = _spread(U, W, number, parents)
    joints, weights = skin.top_influences(many, parents)
    kept = np.zeros_like(many)
    # added up: a place that is not used names joint 0 with nothing, and would wipe out what that joint has
    np.add.at(kept, (np.arange(len(kept))[:, None], joints), weights)
    U = solve(_shares(kept, number), mask & (_shares(kept, number) > 0))
    inner = _spread(U, kept, number, parents)
    return inner / inner.sum(1, keepdims=True)


def skinned(X, W, matrices, moved=None):
    """Positions of points with dense weights (n, j)."""
    at = np.concatenate([X if moved is None else X + moved, np.ones((len(X), 1))], axis=1)
    return np.einsum("nj,jik,nk->ni", W, matrices[:, :3], at, optimize=True)


def _asked(X, W, samples, heed=None):
    """What the skinning with weights W (n, j) leaves of the samples, for moves in the rest pose: (R'R (s, n, 3, 3) and
    R'l (s, n, 3)) of each point's blended turns R and what is left l, both times `heed` (s, n)."""
    R = np.stack([np.einsum("nj,jik->nik", W, s.matrices[:, :3, :3]) for s in samples])  # (s, n, 3, 3)
    left = np.stack([s.Y - skinned(X, W, s.matrices) for s in samples])
    RR, Rl = np.einsum("snki,snkj->snij", R, R), np.einsum("snki,snk->sni", R, left)
    return (RR, Rl) if heed is None else (RR * heed[..., None, None], Rl * heed[..., None])


def fit_shapes(X, W, samples, count, area, heed=None, start=None, tiny=1e-4, rounds=12):
    """(shapes (k, n, 3), how much of each the samples take (s, k)): moves of the points in the rest pose that make up,
    before the skinning, for most of what it leaves of the samples. `area`: what each point counts; `heed` (s, n): how
    many times that in each sample; `start`: shares (s, k) to go on from."""
    RR, Rl = _asked(X, W, samples, heed)
    if start is None:
        first = np.linalg.solve(RR + tiny * np.eye(3), Rl[..., None])[..., 0]  # what each sample by itself asks for
        root = np.sqrt(area / area.sum())[None, :, None]
        u, size, _ = np.linalg.svd((first * root).reshape(len(samples), -1), full_matrices=False)
        start = u[:, :count] * size[:count]
    c = start.copy()
    D = np.zeros((c.shape[1], len(X), 3))
    for _ in range(rounds):
        c /= np.maximum(np.abs(c).max(0), 1e-300)
        D = np.linalg.solve(*_of_points(RR, Rl, c, tiny))[..., 0].reshape(len(X), -1, 3).transpose(1, 0, 2)
        G = np.einsum("kni,snij,lnj,n->skl", D, RR, D, area, optimize=True)
        h = np.einsum("kni,sni,n->sk", D, Rl, area, optimize=True)
        scale = np.trace(G.mean(0)) / max(G.shape[1], 1)
        c = np.linalg.solve(G + 1e-9 * scale * np.eye(G.shape[1]), h[..., None])[..., 0]
    size = np.maximum(np.abs(c).max(0), 1e-300)
    return D * size[:, None, None], c / size


def _of_points(RR, Rl, c, tiny):
    """(A (n, 3k, 3k), b (n, 3k, 1)) of the shapes that the shares c (s, k) ask of each point: A D = b."""
    A = np.einsum("sk,sl,snij->nkilj", c, c, RR, optimize=True).reshape(RR.shape[1], 3 * c.shape[1], -1)
    b = np.einsum("sk,sni->nki", c, Rl).reshape(RR.shape[1], -1, 1)
    return A + tiny * np.eye(A.shape[1]), b


def thinned(X, W, samples, D, c, spare, heed=None, tiny=1e-4):
    """The shapes D (k, n, 3) without those that a point can do without: the one that counts least goes first and the
    others take over from it, as long as the point comes to lie no more than `spare` metres further off, in the root
    mean square over the samples, with `heed` as in `fit_shapes`. A file holds only what moves a point."""
    A, b = _of_points(*_asked(X, W, samples, heed), c, tiny)
    k, eye = len(D), np.eye(3 * len(D))
    has, going, spent, out = np.ones((len(X), k), bool), np.arange(len(X)), np.zeros(len(X)), D.copy()
    while len(going):
        own = np.repeat(has[going], 3, axis=1)[..., None]
        back = np.linalg.inv(np.where(own & own.swapaxes(1, 2), A[going], eye))
        x = (back @ np.where(own, b[going], 0.0))[..., 0].reshape(len(going), k, 3)
        out[:, going] = x.transpose(1, 0, 2)
        blocks = np.stack([back[:, 3 * i : 3 * i + 3, 3 * i : 3 * i + 3] for i in range(k)], axis=1)
        costs = np.einsum("nki,nki->nk", x, np.linalg.solve(blocks, x[..., None])[..., 0])
        costs[~has[going]] = np.inf
        least = costs.argmin(1)
        cost = costs[np.arange(len(going)), least]
        can = spent[going] + cost <= len(samples) * spare**2
        going, least = going[can], least[can]
        spent[going] += cost[can]
        has[going, least] = False
    return out
