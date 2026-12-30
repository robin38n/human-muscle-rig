import numpy as np
from scipy import ndimage

from . import native, parallel, voxel

ROOM = 0.0036
REACH = 0.018
ENDS = 0.25, 0.32
WHERE = 0.18, 0.75
ASIDE = -0.08, 0.10
BONE = 0.008
EVEN = 0.006
WIDE = 0.005
ROUNDS = 6
TURNS = 6
ARM = (
    "humerus",
    "triceps_long",
    "triceps_lateral",
    "triceps_medial",
    "biceps_brachii_long",
    "biceps_brachii_short",
    "brachialis",
    "coracobrachialis",
    "deltoid_anterior",
    "deltoid_lateral",
    "deltoid_posterior",
)


def _ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class _Sheet:
    def __init__(self, arm, trunk, gives, h, wanted):
        to = [voxel.distance(side) * h for side in (arm, trunk)]
        aside = voxel.smoothed((to[0] - to[1]) / 2, EVEN / h, "nearest")
        midway = np.abs(aside) < 0.65 * h
        off = voxel.distance(midway) * h
        self.h, self.gives = h, gives
        self.depth = voxel.smoothed(np.where(aside > 0, off, -off), 0.002 / h, "nearest")
        way = np.stack(np.gradient(self.depth, h))
        self.way = way / np.maximum(np.linalg.norm(way, axis=0), 1e-9)
        size, self.lack = round(2 * WIDE / h) | 1, []
        for metres in to:
            missing = np.where(midway, wanted[None] - metres, 0).max(axis=0)
            missing = ndimage.maximum_filter(np.clip(missing, 0, None), size)
            self.lack.append(np.minimum(ndimage.gaussian_filter(missing, WIDE / h, mode="nearest"), wanted))

    def move(self, points, trunk):
        depth, gives = (ndimage.map_coordinates(a, points.T, order=1, mode="nearest") for a in (self.depth, self.gives))
        lack = ndimage.map_coordinates(self.lack[trunk], points.T[1:], order=1, mode="nearest")
        way = np.stack([ndimage.map_coordinates(a, points.T, order=1, mode="nearest") for a in self.way], axis=1)
        return (1 if trunk else -1) * self._much(depth, gives, lack, trunk)[:, None] * way

    def _much(self, depth, gives, lack, trunk):
        return lack * gives * np.clip(1 - np.maximum(depth if trunk else -depth, 0) / REACH, 0, 1) ** 2

    def _came(self, at, trunk):
        source = at.copy()
        if in_c := _in_c():
            fields = self.depth, self.gives, self.lack[trunk], self.way
            in_c(len(at), at, TURNS, 1 if trunk else -1, REACH, self.h, np.array(self.depth.shape), *fields, source)
            return source
        for _ in range(TURNS):
            source = at - self.move(source, trunk) / self.h
        return source

    def moved(self, label, own, trunk):
        lack = np.broadcast_to(self.lack[trunk], self.depth.shape)
        moves = np.abs(self.depth) < REACH + ROOM
        moves[moves] = self._much(self.depth[moves], self.gives[moves], lack[moves], trunk) > 0
        at = np.argwhere(moves).astype(np.float64, order="C")
        source = np.concatenate(parallel.tmap(lambda part: self._came(at[part], trunk), parallel.runs(len(at), 50_000)))
        source = np.clip(np.rint(source).astype(int), 0, np.array(label.shape) - 1)
        out = np.where(own, label, 0)
        came = tuple(source.T)
        out[tuple(at.astype(int).T)] = np.where(own[came], label[came], 0)
        return out


def _in_c():
    whole, real, reals = native.WHOLE, native.REAL, native.REALS
    return native.compiled("carried", "came", whole, reals, whole, real, real, real, native.WHOLES, *[reals] * 5)


def _giving(bone, h):
    return _ramp(voxel.distance(bone, BONE / h + 1) * h / BONE)


class Parted:
    def __init__(self, body, shoulder, elbow):
        g, h = body.grid, body.grid.h
        x, y, z = (g.centers(a) for a in range(3))
        length = shoulder[1] - elbow[1]
        across = slice(*np.searchsorted(x, shoulder[0] + np.array(ASIDE)))
        along = slice(*np.searchsorted(y, shoulder[1] - length * np.array(WHERE[::-1])))
        block = across, along, slice(0, len(z))
        self.first, self.last = (np.array([x[across][end], y[along][end], z[end]]) for end in (0, -1))
        below = (shoulder[1] - y[along]) / length
        begins, ends = _ramp((below - ENDS[0]) / (ENDS[1] - ENDS[0])), _ramp((WHERE[1] - below) / 0.1)
        wanted = np.repeat((ROOM * begins * ends)[:, None], len(z), axis=1)
        arms, soft = [body.index[sid] for sid in ARM], ~(body.part[block] > 0)
        gives = _giving(~soft, h)
        self.h, self.bones, self.sheets = h, {sid for sid, _ in body.parts}, []

        def between(label):
            arm = np.isin(label, arms)
            return arm, _Sheet(arm, (label > 0) & ~arm, gives, h, wanted)

        for _ in range(ROUNDS):
            label = body.label[block]
            arm, sheet = between(label)
            sides = [sheet.moved(label, own & soft, k == 1) for k, own in enumerate((arm, (label > 0) & ~arm))]
            body.label[block] = np.where(soft, np.where(sides[0] > 0, sides[0], sides[1]), label)
            self.sheets.append(sheet)
        self.lack = [[lack.max() for lack in sheet.lack] for sheet in (self.sheets[0], between(body.label[block])[1])]

    def moved(self, meshes, log=print):
        most, out = 0.0, {sid: list(parts) for sid, parts in meshes.items()}
        for sid, parts in out.items():
            for k, (key, V, F) in enumerate(parts if sid not in self.bones else ()):
                V = V.copy()
                for sheet in self.sheets:
                    near = ((V > self.first) & (V < self.last)).all(axis=1)
                    if near.any():
                        carried = sheet.move((V[near] - self.first) / self.h, sid not in ARM)
                        most = max(most, np.linalg.norm(carried, axis=1).max())
                        V[near] += carried
                parts[k] = key, V, F
        before, after = (max(lack) * 1000 for lack in self.lack)
        log(
            f"arm and flank parted: at most {most * 1000:.1f} mm a turn; short of {ROOM * 1000:.1f} mm by "
            f"{before:.1f} mm before, {after:.1f} after"
        )
        return out
