from dataclasses import dataclass

import numpy as np

from .. import meshops, skin

ALIKE = 1e-9
SMOOTH = 3e-6
STAY = 1e-7
ROUNDS = 800


@dataclass
class Sample:
    matrices: np.ndarray
    Y: np.ndarray


def _simplex(U):
    n = U.shape[1]
    high = -np.sort(-U, axis=1)
    over = np.cumsum(high, axis=1) - 1
    count = (high - over / np.arange(1, n + 1) > 0).sum(1)
    return np.maximum(U - (over[np.arange(len(U)), count - 1] / count)[:, None], 0)


def groups(samples):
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
    out = np.zeros((len(W), number.max() + 1))
    for j, k in enumerate(number):
        out[:, k] += W[:, j]
    return out


def _steps(parents):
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
    many = _spread(U, W, number, parents)
    joints, weights = skin.top_influences(many, parents)
    kept = np.zeros_like(many)
    np.add.at(kept, (np.arange(len(kept))[:, None], joints), weights)
    U = solve(_shares(kept, number), mask & (_shares(kept, number) > 0))
    inner = _spread(U, kept, number, parents)
    return inner / inner.sum(1, keepdims=True)


def skinned(X, W, matrices, moved=None):
    at = np.concatenate([X if moved is None else X + moved, np.ones((len(X), 1))], axis=1)
    return np.einsum("nj,jik,nk->ni", W, matrices[:, :3], at, optimize=True)


def _asked(X, W, samples, heed=None):
    R = np.stack([np.einsum("nj,jik->nik", W, s.matrices[:, :3, :3]) for s in samples])
    left = np.stack([s.Y - skinned(X, W, s.matrices) for s in samples])
    RR, Rl = np.einsum("snki,snkj->snij", R, R), np.einsum("snki,snk->sni", R, left)
    return (RR, Rl) if heed is None else (RR * heed[..., None, None], Rl * heed[..., None])


def fit_shapes(X, W, samples, count, area, heed=None, start=None, tiny=1e-4, rounds=12):
    RR, Rl = _asked(X, W, samples, heed)
    if start is None:
        first = np.linalg.solve(RR + tiny * np.eye(3), Rl[..., None])[..., 0]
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
    A = np.einsum("sk,sl,snij->nkilj", c, c, RR, optimize=True).reshape(RR.shape[1], 3 * c.shape[1], -1)
    b = np.einsum("sk,sni->nki", c, Rl).reshape(RR.shape[1], -1, 1)
    return A + tiny * np.eye(A.shape[1]), b


def thinned(X, W, samples, D, c, spare, heed=None, tiny=1e-4):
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
