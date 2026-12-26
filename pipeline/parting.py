"""Room for the skin between the hanging arm and the flank (ADR 44).

The source lay with its arms against its body: under them triceps, biceps and coracobrachialis touch latissimus dorsi as
far down as 150 mm below the shoulder's centre, and of what lies between them in a body, the skin of both with its fat,
nothing is left. The skin could part arm and trunk only below that, twice as low as an armpit lies, and a raised arm
spread it like a web. Here the two give way to each other as far as their skins need it: what lies at the sheet midway
between them moves until it is ROOM away, what lies deeper moves less, nothing from REACH on, and no bone. At the
armpit's fold and above it they stay together, as the tendons do that run from the one to the other.
"""

import numpy as np
from scipy import ndimage

from . import parallel, voxel

ROOM = 0.0036  # metres from the sheet midway to the structures of either side, which cover.py asks for
REACH = 0.018  # metres from the sheet from which on nothing moves
ENDS = 0.25, 0.32  # shares of the way from shoulder to elbow between which the room begins
WHERE = 0.18, 0.75  # and those between which the two are looked at
ASIDE = -0.08, 0.10  # metres across, from the shoulder
BONE = 0.008  # metres from a bone up to which less of the move is left, none at it
EVEN = 0.006  # metres over which the sheet is evened out
WIDE = 0.005  # and the moves along it
ROUNDS = 6  # of measuring and moving: evened out, the sheet cuts corners of what it parts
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
    """The sheet midway between the arm and the trunk of a labelled block, and how far each has to move off it.
    `gives`: how much of the move is left at every cell (`_giving`)."""

    def __init__(self, arm, trunk, gives, h, wanted):
        to = [voxel.distance(side) * h for side in (arm, trunk)]
        aside = voxel.smoothed((to[0] - to[1]) / 2, EVEN / h, "nearest")
        midway = np.abs(aside) < 0.65 * h
        off = voxel.distance(midway) * h
        self.h, self.gives = h, gives
        self.depth = voxel.smoothed(np.where(aside > 0, off, -off), 0.002 / h, "nearest")  # + in the trunk
        way = np.stack(np.gradient(self.depth, h))
        self.way = way / np.maximum(np.linalg.norm(way, axis=0), 1e-9)
        size, self.lack = round(2 * WIDE / h) | 1, []
        for metres in to:  # by height and depth
            missing = np.where(midway, wanted[None] - metres, 0).max(axis=0)
            missing = ndimage.maximum_filter(np.clip(missing, 0, None), size)
            self.lack.append(np.minimum(ndimage.gaussian_filter(missing, WIDE / h, mode="nearest"), wanted))

    def move(self, points, trunk):
        """Metres that points (n, 3), in cells of the block, are carried by, of a structure of the trunk or the arm."""
        depth, gives = (ndimage.map_coordinates(a, points.T, order=1, mode="nearest") for a in (self.depth, self.gives))
        lack = ndimage.map_coordinates(self.lack[trunk], points.T[1:], order=1, mode="nearest")
        way = np.stack([ndimage.map_coordinates(a, points.T, order=1, mode="nearest") for a in self.way], axis=1)
        return (1 if trunk else -1) * self._much(depth, gives, lack, trunk)[:, None] * way

    def _much(self, depth, gives, lack, trunk):
        return lack * gives * np.clip(1 - np.maximum(depth if trunk else -depth, 0) / REACH, 0, 1) ** 2

    def moved(self, label, own, trunk):
        """The labels of one side (`own`, its cells) after the move, 0 where it is no longer."""
        lack = np.broadcast_to(self.lack[trunk], self.depth.shape)
        moves = np.abs(self.depth) < REACH + ROOM
        moves[moves] = self._much(self.depth[moves], self.gives[moves], lack[moves], trunk) > 0  # the others stay
        at = np.argwhere(moves).astype(np.float64)

        def came_from(part):
            source = at[part]
            for _ in range(6):  # where what comes to lie here came from
                source = at[part] - self.move(source, trunk) / self.h
            return source

        source = np.concatenate(parallel.tmap(came_from, parallel.runs(len(at), 50_000)))
        source = np.clip(np.rint(source).astype(int), 0, np.array(label.shape) - 1)
        out = np.where(own, label, 0)
        came = tuple(source.T)
        out[tuple(at.astype(int).T)] = np.where(own[came], label[came], 0)
        return out


def _giving(bone, h):
    """How much of a move is left at every cell of a block, near its bones."""
    return _ramp(voxel.distance(bone, BONE / h + 1) * h / BONE)


def part(body, meshes, shoulder, elbow, log=print):
    """Move the soft structures of `meshes` {id: [(key, V, F)]} and the labels of `body` (both of the right side) apart
    under the arm; returns the meshes. `shoulder`, `elbow`: the joints' centres."""
    g, h = body.grid, body.grid.h
    x, y, z = (g.centers(a) for a in range(3))
    length = shoulder[1] - elbow[1]
    across = slice(*np.searchsorted(x, shoulder[0] + np.array(ASIDE)))
    along = slice(*np.searchsorted(y, shoulder[1] - length * np.array(WHERE[::-1])))
    block = across, along, slice(0, len(z))
    first, last = np.array([x[across][0], y[along][0], z[0]]), np.array([x[across][-1], y[along][-1], z[-1]])
    below = (shoulder[1] - y[along]) / length
    begins, ends = _ramp((below - ENDS[0]) / (ENDS[1] - ENDS[0])), _ramp((WHERE[1] - below) / 0.1)
    wanted = np.repeat((ROOM * begins * ends)[:, None], len(z), axis=1)
    arms = [body.index[sid] for sid in ARM]
    bone = body.part[block] > 0
    gives = _giving(bone, h)
    before, most = None, 0.0
    meshes = {sid: list(parts) for sid, parts in meshes.items()}
    bones = {sid for sid, _ in body.parts}
    for _ in range(ROUNDS):
        label = body.label[block]
        arm = np.isin(label, arms)
        sheet = _Sheet(arm, (label > 0) & ~arm, gives, h, wanted)
        before = before or [lack.max() for lack in sheet.lack]
        for sid, parts in meshes.items():
            if sid in bones:
                continue
            for k, (key, V, F) in enumerate(parts):
                near = ((V > first) & (V < last)).all(axis=1)
                if near.any():
                    carried = sheet.move((V[near] - first) / h, sid not in ARM)
                    most = max(most, np.linalg.norm(carried, axis=1).max())
                    V = V.copy()
                    V[near] += carried
                    parts[k] = key, V, F
        soft = ~bone
        sides = [sheet.moved(label, own & soft, k == 1) for k, own in enumerate((arm, (label > 0) & ~arm))]
        body.label[block] = np.where(soft, np.where(sides[0] > 0, sides[0], sides[1]), label)
    arm = np.isin(body.label[block], arms)
    after = _Sheet(arm, (body.label[block] > 0) & ~arm, gives, h, wanted).lack
    log(
        f"arm and flank parted for their skin: at most {most * 1000:.1f} mm a turn; short of {ROOM * 1000:.1f} mm by "
        f"{max(before) * 1000:.1f} mm before, {max(lack.max() for lack in after) * 1000:.1f} after"
    )
    return meshes
