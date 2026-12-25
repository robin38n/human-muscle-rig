"""The second step of the cover (cover_steps.py): the weights of the skin as cut, taken from the structures beneath it,
blended along the surface across each joint and fitted over the range of motion (drape.py), and its armpit evened out as
a raised arm shows it (unfold.py)."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from . import breast, cover_steps, drape, model, outline, parallel, unfold
from .cover_skin import FINE_MARGIN, MIN_FAT, _Beneath, _diffuse, _symmetric, _wanted

BENEATH = 16  # the skin's weights: the mean of those of the full model's vertices this many nearest to each of its own
THIN_SKIN = 0.0006  # what the skin of head, hands, feet and armpit keeps where there is little room over a muscle


def _store():
    cover_steps.leave("weights", _made(cover_steps.taken("skin"), print))


def _beneath(V, F, N, mirror, m, extremity):
    """Sample weights inside the skin so the other side of a fold has little influence. Blend along the surface
    over a wider band at the shoulder where the arm has to unfold from the flank, a narrow one on the fingers.
    """
    skeleton = m.skeleton
    layers = list(m.layers.values())
    P = np.concatenate([la.V for la in layers]).astype(np.float64)
    J = np.concatenate([la.joints for la in layers]).astype(np.int64)
    Wt = np.concatenate([la.weights for la in layers]).astype(np.float64)
    right = np.flatnonzero(V[:, 0] <= 0)
    sample = V - N * np.where(extremity, 0.002, 0.007)[:, None]
    distance, nearest = cKDTree(P).query(sample[right], k=BENEATH, workers=parallel.cores())
    share = 1 / np.maximum(distance, 1e-4) ** 2
    share /= share.sum(axis=1, keepdims=True)
    W = np.zeros((len(V), len(skeleton.names)))
    np.add.at(W, (np.repeat(right, BENEATH * 4), J[nearest].ravel()), (share[:, :, None] * Wt[nearest]).ravel())
    left = np.flatnonzero(V[:, 0] > 0)
    W[left] = W[mirror[left]][:, skeleton.mirror]
    midline = np.flatnonzero(mirror == np.arange(len(V)))
    W[midline] = (W[midline] + W[midline][:, skeleton.mirror]) / 2
    shoulder = skeleton.positions[skeleton.index("upper_arm_r")]
    both = np.column_stack((-np.abs(V[:, 0]), V[:, 1:]))
    near = np.clip((0.3 - np.linalg.norm(both - shoulder, axis=1)) / 0.1, 0, 1)
    width = np.where(extremity, 0.005, 0.014) * (1 - near) + 0.032 * near
    for _ in range(2):
        W = _diffuse(V, F, W, width / np.sqrt(2))
    return W


def raised(m, V, F, W, thick, *besides):
    """The skin (V, F) of weights W laid over every arm that shows its armpit (outline.Raised)."""

    def one(spec):
        return outline.Raised(m, spec, V, F, W, thick, *besides)

    return parallel.tmap(one, unfold.poses())


def _made(cut, log):
    """The skin of `cut` (cover_skin.py) with its armpit evened out, its weights W, the metres `thick` that skin and fat
    are to be at each point, and what is `laid` over raised arms where the last search for the weights takes it too."""
    m, V, F = model.build(log), cut.V, cut.F
    mirror, N = _symmetric(V, F)
    W = _beneath(V, F, N, mirror, m, cut.limb_end)
    thick = _wanted(V, F, cut.segment, cut.fine, m.skeleton).sum(axis=0)
    laid = raised(m, V, F, W, thick)
    W = drape.fitted(V, F, W, _diffuse(V, F, W, drape.REACH), mirror, m, cut.free, log, laid=laid, thick=thick)
    V = unfold.evened(V, F, W, mirror, m, _Beneath(m).room, THIN_SKIN + MIN_FAT + FINE_MARGIN, log)
    return SimpleNamespace(V=V, W=W, thick=thick, laid=None if breast.spec() else laid)
