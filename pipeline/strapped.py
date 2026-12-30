import numpy as np

from . import strung


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def weights(skeleton, spec, V, W):
    V, W = np.asarray(V, np.float64), np.array(W, np.float64)
    chains = [[skeleton.index(name + "_r") for name in chain] for chain in spec["along"]]
    chains = [[skeleton.parents[chain[0]], *chain] for chain in chains]
    lines = [np.vstack([at, 2 * at[-1] - at[-2]]) for at in (skeleton.positions[chain] for chain in chains)]
    nearest = np.argmin([strung._along(line, V)[1] for line in lines], axis=0)
    for k, (chain, line) in enumerate(zip(chains, lines)):
        own, ways, below = np.flatnonzero(nearest == k), _unit(np.diff(line, axis=0)), skeleton.below(chain[0])
        beyond = np.einsum("nja,ja->nj", V[own][:, None] - line[1:-1], _unit(ways[:-1] + ways[1:]))
        passed = np.minimum.accumulate(np.clip((1 + beyond / spec["within"]) / 2, 0, 1), axis=1)
        whole = W[np.ix_(own, below)].sum(axis=1, keepdims=True)
        W[np.ix_(own, below)] = 0
        W[np.ix_(own, chain)] = whole * -np.diff(passed, axis=1, prepend=1, append=0)
    return W
