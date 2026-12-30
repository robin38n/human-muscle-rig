import numpy as np

from . import voxel

BRIDGE, ARCH = 4, 8


def _within(mask, reach):
    return voxel.distance(mask, reach + 1) <= reach


def _closed(mask, reach):
    pad = int(reach) + 2
    room = np.pad(mask, ((pad, 0), (pad, pad), (pad, pad)))
    return ~_within(~_within(room, reach), reach)[pad:, pad:-pad, pad:-pad]


def bridged(occ):
    middle = len(occ) // 2
    slab = slice(max(middle - 2 * ARCH, 0), middle + 2 * ARCH)
    closed = np.zeros_like(occ)
    closed[slab] = _closed(occ[slab], ARCH)
    closed[: middle - BRIDGE], closed[middle + BRIDGE :] = False, False
    return occ | closed
