"""The rays of `rays.looks` on an NVIDIA graphics card, for the checks (ADR 4.5).

The steps are those of `rays._crossings` and `rays._nearest`, in the same precision and order, every face by itself: it
writes itself on the lines that go through it, and on each line the least of depth, front before back and number stays.
So the rays come out as they do there, one by one and in the same order (tests/test_gpu.py).

Only the checks ask here. What the build makes with rays (the lighter model, the cover) is made in NumPy on every
machine, so that no file of a release depends on a card.

The card is used where Warp (the dependency group `gpu`, which uv installs on Windows) finds one. Without it, with
PIPELINE_GPU=0 and from the moment the card fails, everything runs in NumPy.
"""

import os
import sys
import threading

import numpy as np

from . import rays, trace

NONE = np.iinfo(np.int64).max  # on a line that meets no face
_turn = threading.Lock()  # the card casts for one thread at a time, while the others pose their next frames
_failed = []  # why the card is no longer asked
_laid = []  # [(faces that nobody writes to, those on the card)] of the last meshes: every frame of one has the same


@trace.once
def _card():
    """(Warp, the card, the kernel that lays the lines through the faces), or None without a card. Made once: whoever
    casts on the card is recorded as having used this code, the kernel in it included, which runs outside Python."""
    if os.environ.get("PIPELINE_GPU") == "0":
        return None
    try:
        import warp as wp
    except ImportError:
        return None
    wp.config.log_level = wp.LOG_WARNING
    wp.config.verify_cuda = True  # a launch that fails raises, instead of leaving its lines empty
    if not wp.is_cuda_available():
        return None
    # a product and a sum are rounded each by itself, as in NumPy, but in `project`
    wp.set_module_options({"fuse_fp": False, "enable_backward": False})
    f64, i64 = wp.float64, wp.int64
    rim, whole = f64(-1e-9), f64(1.0 + 1e-9)  # made here: sums of plain numbers in a kernel are single precision

    @wp.func_native("return fma(x, y, z);")
    def fused(x: wp.float64, y: wp.float64, z: wp.float64) -> wp.float64: ...

    @wp.func
    def project(across: wp.mat33d, p: wp.vec3d):
        """The matrix product, rounded as the BLAS under NumPy does: products and sums fused, from the first on. A ray
        along an edge meets both its faces at one depth, and the last bit says which of them it is."""
        q = wp.vec3d()
        for r in range(3):
            q[r] = fused(across[r, 2], p[2], fused(across[r, 1], p[1], across[r, 0] * p[0]))
        return q

    @wp.kernel
    def cross(
        V: wp.array(dtype=wp.vec3d),
        F: wp.array(dtype=wp.vec3i),
        across: wp.array(dtype=wp.mat33d),  # by direction: rays._crossings' two axes across the lines and the one along
        low: wp.array(dtype=wp.vec2i),  # by direction: the first line both ways
        wide: wp.array(dtype=wp.int32),  # by direction: how many lines lie side by side the second way
        bits: wp.int64,
        best: wp.array3d(dtype=wp.int64),  # by direction, for it and its opposite: the least key on every line
    ):
        d, n = wp.tid()
        a = project(across[d], V[F[n][0]])
        b = project(across[d], V[F[n][1]])
        c = project(across[d], V[F[n][2]])
        i0 = int(wp.ceil(wp.min(wp.min(a[0], b[0]), c[0])))
        i1 = int(wp.floor(wp.max(wp.max(a[0], b[0]), c[0])))
        j0 = int(wp.ceil(wp.min(wp.min(a[1], b[1]), c[1])))
        j1 = int(wp.floor(wp.max(wp.max(a[1], b[1]), c[1])))
        e0u = b[0] - a[0]
        e0w = b[1] - a[1]
        e1u = c[0] - a[0]
        e1w = c[1] - a[1]
        area = e0u * e1w - e0w * e1u
        if wp.abs(area) <= f64(1e-12):
            return
        behind = i64(0)
        if area > f64(0.0):
            behind = i64(1)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                qu = f64(i) - a[0]
                qw = f64(j) - a[1]
                b1 = (qu * e1w - qw * e1u) / area
                b2 = (e0u * qw - e0w * qu) / area
                if b1 >= rim and b2 >= rim and b1 + b2 <= whole:
                    depth = i64(wp.rint((a[2] + b1 * (b[2] - a[2]) + b2 * (c[2] - a[2])) * f64(1e7)))
                    line = (i - low[d][0]) * wide[d] + (j - low[d][1])
                    wp.atomic_min(best, d, 0, line, ((depth * i64(2) + behind) << bits) + i64(n))
                    wp.atomic_min(best, d, 1, line, ((-depth * i64(2) + i64(1) - behind) << bits) + i64(n))

    return wp, wp.get_device("cuda:0"), cross


def card():
    """The name of the graphics card that casts the rays, or None where NumPy does."""
    with _turn:
        found = None if _failed else _card()
    return found and found[1].name


def looks(V, F, directions, step):
    """`rays.looks`, on the graphics card where there is one."""
    if card() is None or not len(F):
        return rays.looks(V, F, directions, step)
    V = np.ascontiguousarray(V, np.float64)
    asked = _asked(V, directions, step)
    try:
        with _turn:
            return _cast(V, F, *asked)
    except RuntimeError as why:  # its memory is full, its driver was started anew
        if not _failed:
            print(f"the graphics card failed, the rays go on in NumPy: {why}", file=sys.stderr, flush=True)
        _failed.append(why)
        return rays.looks(V, F, directions, step)


def _asked(V, directions, step):
    """(for each direction which lines it takes and whether from their other end, as rays.looks shares them between two
    opposite ones; the axes of those lines; the first of them and how many there are, both ways)."""
    takes, axes = _lines(tuple(map(tuple, np.asarray(directions, float).tolist())), step)
    # axis by axis: asked for all three at once, NumPy goes through the points one by one, twenty times as slow
    ends = np.array([[V[:, a].min() for a in range(3)], [V[:, a].max() for a in range(3)]])
    corners = np.stack(np.meshgrid(*ends.T), axis=-1).reshape(-1, 3)  # of the box round the figure
    reach = (axes[:, :2] @ corners.T).astype(float)
    low, high = np.floor(reach.min(axis=2)).astype(np.int32), np.ceil(reach.max(axis=2)).astype(np.int32)
    return takes, axes, low, high - low + 1


@trace.once
def _lines(directions, step):
    """What `_asked` says of the directions themselves, whatever they look at."""
    takes, axes, open_ = [], [], {}
    for d in directions:
        if (opposite := tuple(-x for x in d)) in open_:
            takes.append((open_.pop(opposite), 1))
            continue
        open_[d] = len(axes)
        takes.append((len(axes), 0))
        d = np.asarray(d) / np.linalg.norm(d)  # the axes as in rays._crossings
        t = np.cross(d, (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0))
        t /= np.linalg.norm(t)
        axes.append(np.stack([t / step, np.cross(d, t) / step, d]))
    return takes, np.array(axes)


def _faces(F):
    """The faces on the card, laid there once where nobody can write to them."""
    wp, device, _ = _card()
    for given, there in _laid:
        if given is F:
            return there
    there = wp.array(np.ascontiguousarray(F, np.int32), dtype=wp.vec3i, device=device)
    if not F.flags.writeable:
        _laid.append((F, there))
        del _laid[:-4]
    return there


def _cast(V, F, takes, axes, low, count):
    """[(face, whether from behind) of the rays that meet one] for each of `takes`."""
    wp, device, cross = _card()
    bits = int(len(F) - 1).bit_length()
    best = wp.full((len(axes), 2, int(count.prod(axis=1).max())), int(NONE), dtype=wp.int64, device=device)
    points, across, first, wide = (
        wp.array(values, dtype=dtype, device=device)
        for values, dtype in ((V, wp.vec3d), (axes, wp.mat33d), (low, wp.vec2i), (count[:, 1], wp.int32))
    )
    wp.launch(cross, (len(axes), len(F)), [points, _faces(F), across, first, wide, bits, best], device=device)
    found, out = best.numpy(), []
    for lines, end in takes:
        keys = found[lines, end]
        keys = keys[keys != NONE]
        out.append((keys & ((1 << bits) - 1), (keys >> bits) & 1 == 1))
    return out
