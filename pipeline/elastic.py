"""The skin as an elastic sheet: what a raised arm costs its faces, and where they pull their points (ADR 44).

Held by its edges alone a narrow face is drawn across to many times its width for next to nothing, and points spread
evenly in space draw the small faces of the closed armpit to the size of those round them. So each face is taken as a
whole: how often its length it is drawn along the direction in which it is drawn most, and across that. Skin is under
tension, gives easily up to a third of its length and then less and less; pushed together it takes up what is left over,
but no face is to turn over.
"""

import numpy as np
from scipy.sparse import csr_matrix

REST = 0.9  # share of its length at rest that skin has without load
FREE, STIFF, MOST = 0.35, 6.0, 2.5  # stretched beyond FREE its cost grows by STIFF times the square of that, up to MOST
LEAST, FIRM = 0.5, 6.0  # share of its length under which a face resists so much more firmly
TURNED = 10.0  # times that a face counts more that lies inside out: small ones stayed so, a lap at the armpit's end
THIN = 0.0004  # metres that a face counts as high at least: at rest some in the closed armpit are next to nothing


def _cost(times):
    """What a face costs that is drawn to so many times its length, by its slope and by how steep that grows at most."""
    over, tight = np.clip(times - 1 - FREE, 0, MOST), np.maximum(LEAST - times, 0)
    off, grows = times - REST, (over > 0) & (over < MOST)
    slope = 2 * (1 + STIFF * over**2) * off + 2 * STIFF * over * grows * off**2 - 2 * FIRM * tight
    return slope, 1 + STIFF * over**2 + 4 * STIFF * over * grows * off + STIFF * grows * off**2 + FIRM * (tight > 0)


class Sheet:
    """The faces F of points V at rest."""

    def __init__(self, V, F):
        a, b = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        long = np.linalg.norm(a, axis=1)
        along, normal = a / np.maximum(long, 1e-9)[:, None], np.cross(a, b)
        double = np.linalg.norm(normal, axis=1)
        across = np.cross(normal / np.maximum(double, 1e-15)[:, None], along)
        aside, high = (b * along).sum(axis=1), np.maximum((b * across).sum(axis=1), THIN)
        long = np.maximum(long, THIN)
        self.area = np.maximum(long * high, double) / 2
        # how the place of a point of the face changes along its first edge and across it, by the places of its corners
        first = np.stack([-1 / long, 1 / long, 0 * long], axis=1)
        second = np.stack([(aside / long - 1) / high, -aside / long / high, 1 / high], axis=1)
        rows = np.repeat(np.arange(2 * len(F)), 3)
        columns = np.repeat(F[:, None], 2, axis=1).ravel()
        shape = 2 * len(F), len(V)
        self.slopes = csr_matrix((np.stack([first, second], axis=1).ravel(), (rows, columns)), shape=shape)

    def asked(self, slopes, out=None):
        """For the slopes (2 faces, 3) of points posed: how firm each face is, and the slopes it would have if it went
        where its cost falls. `out`: a way out of the skin at each face, by which one is known that lies inside out."""
        J = slopes.reshape(-1, 2, 3)
        a, b, c = ((J[:, i] * J[:, j]).sum(axis=1) for i, j in ((0, 0), (0, 1), (1, 1)))
        mean, half = (a + c) / 2, np.hypot((a - c) / 2, b)
        times = [np.sqrt(np.maximum(mean + sign * half, 1e-18)) for sign in (1, -1)]
        if out is not None:
            times[1] = np.where((np.cross(J[:, 0], J[:, 1]) * out).sum(axis=1) < 0, -times[1], times[1])
        turn = np.arctan2(2 * b, a - c) / 2
        ways = np.stack([np.cos(turn), np.sin(turn)], axis=1), np.stack([-np.sin(turn), np.cos(turn)], axis=1)
        costs = [_cost(t) for t in times]
        firm = np.maximum(costs[0][1], costs[1][1])
        counts = np.where(times[1] < 0, TURNED, 1)
        goes = 0
        for t, (slope, _), way in zip(times, costs, ways):
            share = (t - slope / (2 * firm)) / np.where(np.abs(t) < 1e-6, np.where(t < 0, -1e-6, 1e-6), t)
            goes = goes + share[:, None, None] * way[:, :, None] * way[:, None, :]
        return counts * firm, (goes @ J).reshape(-1, 3)
