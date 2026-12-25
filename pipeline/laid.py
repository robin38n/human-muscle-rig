"""Muscles laid over what is beneath them in every position of their joint (`laid` under `binding` in rig/joints.yaml,
ADR 9): the broad ones round the shoulder, and tensor fasciae latae.

A muscle strung between its ends (strung.py) runs in a straight line, and what lies on the way pushes a real one aside.
Taken point by point, each as far along its line as it stays above the ribs, the latissimus followed the angle of the
shoulder blade out to the side and stood off the back like a wing. Here the weights of all its points are found
together, as the skin's are (drape.py): over a set of poses the muscle is a sheet, held at the bones of its ends, that
stretches as evenly as it can, keeps its volume, neither sinks into what is beneath it nor stands off it, and moves
smoothly from point to point. Held to the distances to its other side instead, it did not tell a muscle from one turned
inside out: of the deltoid's back 0.12 was left with the arm 130 degrees behind the body, of its middle part 0.39 with
the arms spread overhead.
"""

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import drape, meshops, parallel, strung, voxel

H = 0.004  # metres between the points of the lattice on which what is beneath is taken
ROOM = 0.05  # metres of it round the muscle in all poses
SHORT = 0.35  # share of the cost of stretching that shortening has: a muscle thickens
# how much it costs beside stretching that the muscle is thinner, and thicker, than what keeps its volume at a point,
# for a sheet without a `volume` of its own: where it is stretched it has to be thinner, drawn together thicker
VOLUME = 6.0, 2.0
ASLANT = 0.5  # and that a point and its other side come apart or together otherwise
TOGETHER = 2.0  # and that points of two parts that touch do
# per square metre: the cost of sinking into what is beneath, and of standing off it, for a sheet without a `contact` of
# its own. With a hundredth of the first the ribs came through latissimus in a hang, in 8 % of it beside the spine
CONTACT = 2e6, 1.2e4
# how much it costs beside stretching that a point moves this many metres out of line, for a sheet without a `fair` of
# its own
FAIR, OUT = 3.0, 0.004
LEAST, MOST, SLACK = 0.0005, 0.0015, 0.001  # metres that its inner side keeps from what is beneath: at least, at most
# where it lies closer at rest, and how much more than at rest
OUTSIDE = 0.6, 0.003  # share of its distance at rest that its outer side keeps, up to so many metres
TOUCH = 0.0025  # metres between points of two parts that hold together
BESIDE = 0.010  # and between points of a sheet and of one laid before it that it keeps to (`beside`)
LIES = 0.004  # metres off what is beneath up to which a sheet that turns to its end (`begins`) lies on it
ACROSS = 0.03  # metres through the muscle up to which its other side is looked for
FACING = -0.2  # cosine to the way out of what is beneath under which a point is on the inner side
MOVES = 0.85  # share of its weight on the joints of an end from which a point near its bones is held
STEPS = (300, (6, 4), 150)  # with all joints; the joints a point keeps from turn to turn; in each of them
# of the search, each from what the last found: a rib still came through latissimus after one, and beside the blade of
# an arm raised sideways his back stood open by 3.4 cm2 after two and hers by 2.8 after four, both by 0.8 after five
ROUNDS = 5
PACE = (0.02, 0.012)  # how far a step goes, with all joints and with fewer


class Beneath:
    """How far points lie outside of what a muscle lies on in each pose: the structures' posed surfaces, gaps up to
    twice `closed` metres between them bridged and, with `trunk`, the body closed level by level, as signed distances on
    one lattice. The meshes are right halves; both arms move alike, so the left is their mirror image."""

    def __init__(self, meshes, matrices, lo, hi, closed, trunk):
        V, F = meshops.merge([(P, faces) for P, faces, _ in meshes])
        W = sparse.csr_matrix(np.concatenate([W for *_, W in meshes]))
        lo, hi = np.array(lo, float), np.array(hi, float)
        if trunk:
            lo[0], hi[0] = min(lo[0], V[:, 0].min() - 2 * H), 0.0
        self.grid = voxel.Grid.around(lo, hi, H, pad=0)
        if trunk:  # up to the midline, on which the lattice has a face
            self.grid = voxel.Grid(self.grid.lo, (-self.grid.lo[0], *self.grid.shape[1:]), H)

        def field(M):
            occupied = voxel.surface(posed(V, W, M), F, self.grid)
            if trunk:
                occupied = np.concatenate([occupied, occupied[::-1]])
            shut = voxel.within(occupied, closed, H)
            if trunk:
                shut = voxel.filled(shut)
            solid = ~voxel.within(~shut, closed, H)
            return voxel.sdf(solid, H)[: self.grid.shape[0] + 1 if trunk else None]

        self.fields = np.stack(parallel.tmap(field, matrices))

    def __call__(self, x, part=slice(None)):
        """Metres outside (n, poses) of points (n, poses, 3) in the poses `part`, and the way out (n, poses, 3)."""
        fields = self.fields[part]
        poses, *shape = fields.shape
        at = [np.clip(axis, 0, size - 1.001) for axis, size in zip(np.moveaxis(self.grid.index(x), -1, 0), shape)]
        cell = [axis.astype(np.int64) for axis in at]
        u, v, w = (axis - whole for axis, whole in zip(at, cell))
        across = shape[1] * shape[2], shape[2], 1
        first = np.arange(poses) * (shape[0] * across[0]) + sum(whole * step for whole, step in zip(cell, across))
        read = fields.reshape(-1).take

        def between(corner):
            """Along x from one corner of the cells on: the value there and its slope."""
            begin = read(corner)
            rise = read(corner + across[0]) - begin
            return begin + u * rise, rise

        (a, ax), (b, bx) = between(first), between(first + across[1])
        (c, cx), (d, dx) = between(first + 1), between(first + across[1] + 1)
        near, far = a + v * (b - a), c + v * (d - c)
        slope = np.empty(x.shape)
        slope[..., 0] = (1 - w) * (ax + v * (bx - ax)) + w * (cx + v * (dx - cx))
        slope[..., 1] = (1 - w) * (b - a) + w * (d - c)
        slope[..., 2] = far - near
        return near + w * (far - near), slope / H


def posed(V, W, M):
    """Points V (n, 3) with weights W (n, J) under the skin matrices of a pose."""
    W = sparse.csr_matrix(W).tocoo()
    moved = np.einsum("nij,nj->ni", M[W.col, :3, :3], V[W.row]) + M[W.col, :3, 3]
    return np.stack([np.bincount(W.row, W.data * moved[:, a], minlength=len(V)) for a in range(3)], axis=1)


class Sheet:
    """A muscle's surface as springs: along its edges, through it to its other side, and between parts that touch."""

    def __init__(self, parts):
        self.V, self.F = V, F = meshops.merge(parts)
        n = len(V)
        self.normals = meshops.vertex_normals(V, F)
        part = np.repeat(np.arange(len(parts)), [len(P) for P, _ in parts])
        faces = meshops.face_areas(V, F)
        self.area = np.bincount(F.ravel(), np.repeat(faces / 3, 3), n)
        edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        edges, back = np.unique(edges, axis=0, return_inverse=True)
        along = np.bincount(back.ravel(), np.tile(faces / 3, 3))
        tree = cKDTree(V)
        beside = tree.query_pairs(TOUCH, output_type="ndarray")
        beside = beside[part[beside[:, 0]] != part[beside[:, 1]]]
        self.through = through = self._through(tree)
        rows, k = np.arange(len(through)), len(through)
        # the way from the other side to each such point, and a third of the faces round it, by the area it has at rest
        self.across = sparse.csr_matrix(
            (np.repeat([1.0, -1.0], k), (np.tile(rows, 2), through.T.ravel())), shape=(k, n)
        )
        fan = sparse.csr_matrix((np.ones(3 * len(F)), (F.ravel(), np.repeat(np.arange(len(F)), 3))), shape=(n, len(F)))
        fan = fan[through[:, 0]]
        size = np.linalg.norm(fan @ np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        self.fan = sparse.diags(1 / np.maximum(size, 1e-12)) @ fan
        self.thick = self.thickness(V[:, None])[0]
        self.stiff = self.area[through[:, 0]][:, None] / np.maximum(self.thick, 0.003) ** 2

        def spring(pairs, area, least):
            length = np.linalg.norm(V[pairs[:, 0]] - V[pairs[:, 1]], axis=1)
            return length, area / np.maximum(length, least) ** 2

        first = lambda pairs: self.area[pairs[:, 0]]  # noqa: E731
        kinds = [
            (edges, *spring(edges, along, 0.002), SHORT),
            (through, *spring(through, ASLANT * first(through), 0.003), 1.0),
            (beside, spring(beside, 0, 1)[0], TOGETHER * first(beside) / OUT**2, 1.0),
        ]
        self.pairs = np.concatenate([pairs for pairs, *_ in kinds])
        self.length = np.concatenate([length for _, length, *_ in kinds])
        self.cost = np.concatenate([cost for _, _, cost, _ in kinds])
        self.short = np.concatenate([np.full(len(pairs), short) for pairs, *_, short in kinds])
        m = len(self.pairs)
        rows = np.tile(np.arange(m), 2)
        self.step = sparse.csr_matrix((np.repeat([1.0, -1.0], m), (rows, self.pairs.T.ravel())), shape=(m, n))
        # held against what is beneath are its points and the middles of its faces, each with a share of the area
        rows, corners = np.repeat(np.arange(len(F)), 3), F.ravel()
        middles = sparse.csr_matrix((np.full(3 * len(F), 1 / 3), (rows, corners)), shape=(len(F), n))
        self.places = sparse.vstack([sparse.identity(n), middles]).tocsr()
        self.shares = np.r_[self.area, faces] / 2
        facing = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.facing = np.concatenate(
            [self.normals, facing / np.maximum(np.linalg.norm(facing, axis=1), 1e-12)[:, None]]
        )
        i, j = np.concatenate([edges, beside]).T
        graph = sparse.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        self.mean = sparse.diags(1 / np.maximum(np.asarray(graph.sum(axis=1)).ravel(), 1)) @ graph
        # and each the other way: what springs, places, thicknesses and means ask of the points
        self.back = {name: getattr(self, name).T.tocsr() for name in ("step", "places", "across", "mean")}

    def thickness(self, x):
        """How thick the muscle posed at x (n, poses, 3) is at the points with another side, times how much its surface
        is stretched there, which its volume keeps the same; and the way out by which it is taken."""
        a, b, c = (x[self.F[:, k]] for k in range(3))
        faces = np.cross(b - a, c - a)
        out = (self.fan @ faces.reshape(len(faces), -1)).reshape(-1, *x.shape[1:])
        way = (self.across @ x.reshape(len(x), -1)).reshape(out.shape)
        return np.einsum("npk,npk->np", way, out), out

    def _through(self, tree):
        """Every point with the nearest that looks the other way."""
        distance, near = tree.query(self.V, k=min(24, len(self.V)), distance_upper_bound=ACROSS)
        a, b = np.nonzero(np.isfinite(distance))
        other = near[a, b]
        facing = np.einsum("ij,ij->i", self.normals[a], self.normals[other]) < -0.4
        a, first = np.unique(a[facing], return_index=True)
        return np.c_[a, other[facing][first]]


class Fit:
    """The search for a sheet's weights: `W` (n, joints) those it begins with, by the `joints` that may carry it;
    `contact`: what sinking and standing off cost; `volume`: and being thinner and thicker; `fair`: and moving out of
    line; `beside`: which of its points keep to others, where those lie (points, poses, 3), and the metres between the
    two at rest."""

    def __init__(self, sheet, beneath, matrices, W, joints, held, beside=None, *, contact, volume, fair):
        self.sheet, self.beneath, self.moves, self.beside = sheet, beneath, ~held, beside
        self.contact, self.volume, self.fair = contact, volume, fair
        self.start = W[:, joints] / W[:, joints].sum(axis=1, keepdims=True)
        n, self.poses, k = len(sheet.V), len(matrices), len(joints)
        point = np.c_[sheet.V, np.ones(n)]
        # where each joint alone takes a point: a row for each pose and axis, a column for each joint
        self.places = np.einsum("pjab,nb->npaj", np.asarray(matrices)[:, joints, :3], point).reshape(n, -1, k)
        self.alike = self.places.transpose(0, 2, 1) @ self.places / self.poses  # how the places go together
        still = np.repeat((sheet.places @ sheet.V)[:, None], self.poses, axis=1)
        off, out = beneath(still)
        off, out = off[:, 0], out[:, 0]  # the first pose is the rest
        out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        self.inner = np.einsum("ij,ij->i", sheet.facing, out) < FACING
        least = np.where(self.inner, np.minimum(off, LEAST), np.minimum(OUTSIDE[0] * off, OUTSIDE[1]))
        self.least, self.most = least[:, None], (np.maximum(off, MOST) + SLACK)[:, None]
        # the poses that are worked out at once, of three numbers for each spring or place
        self.parts = parallel.runs(self.poses, max(parallel.BLOCK // (3 * max(sheet.step.shape[0], len(still))), 1))

    def at(self, w):
        """The points (n, poses, 3) with the weights w."""
        return (self.places @ w[:, :, None]).reshape(len(w), self.poses, 3)

    def _pulled(self, x, part):
        """The slope of what points x (n, poses, 3) cost in the poses `part`, by each of them: that the springs are
        longer or shorter than at rest, that the sheet sinks into what is beneath it or stands off it, and that it is
        thinner or thicker than what keeps its volume, each squared."""
        sheet = self.sheet

        def at(matrix, values):
            return (matrix @ values.reshape(len(values), -1)).reshape(-1, *values.shape[1:])

        way = at(sheet.step, x)
        now = np.sqrt((way * way).sum(axis=2) + 1e-12)
        change = now - sheet.length[:, None]
        rate = sheet.cost[:, None] * np.where(change > 0, 1.0, sheet.short[:, None])
        slope = at(sheet.back["step"], (2 * rate * change / now)[..., None] * way)
        off, out = self.beneath(at(sheet.places, x), part)
        sunk = np.maximum(self.least - off, 0)
        stands = np.where(self.inner[:, None], np.maximum(off - self.most, 0), 0)
        sink, lift = self.contact
        slope += at(sheet.back["places"], (2 * sheet.shares[:, None] * (lift * stands - sink * sunk))[..., None] * out)
        if self.beside:
            own, theirs, length = self.beside
            way = x[own] - theirs[:, part]
            now = np.sqrt((way * way).sum(axis=2) + 1e-12)
            rate = TOGETHER / OUT**2 * sheet.area[own][:, None]
            slope[own] += (2 * rate * (now - length[:, None]) / now)[..., None] * way
        thick, out = sheet.thickness(x)  # its way out counts as given
        change = thick - sheet.thick
        rate = sheet.stiff * np.where(change < 0, *self.volume)
        return slope + at(sheet.back["across"], (2 * rate * change)[..., None] * out)

    def slope(self, w, each=map):
        """The slope of what the weights w cost over the poses, by each of them; `each(fn, parts)` runs a function over
        parts of the poses."""
        sheet, x = self.sheet, self.at(w)
        slope = np.concatenate(list(each(lambda part: self._pulled(x[:, part], part), self.parts)), axis=1)
        by = (self.places.transpose(0, 2, 1) @ slope.reshape(len(x), -1, 1))[..., 0] / self.poses
        apart = w - sheet.mean @ w  # how far a point's weights are from those round it, by where that takes it
        pulled = self.fair / OUT**2 * sheet.area[:, None] * np.einsum("nkl,nl->nk", self.alike, apart)
        return by + 2 * (pulled - sheet.back["mean"] @ pulled)

    def descend(self, w, steps, pace, may):
        """The weights after so many steps from w, those not in `may` none."""
        first, second = np.zeros_like(w), np.zeros((len(w), 1))
        w = w.copy()
        with parallel.threads() as pool:
            for k in range(1, steps + 1):
                slope = self.slope(w, pool.map)
                first = 0.9 * first + 0.1 * slope
                second = 0.99 * second + 0.01 * (slope**2).mean(axis=1, keepdims=True)
                rate = pace * (1 - 0.92 * k / steps) / (1 - 0.9**k)
                new = w - rate * first / (np.sqrt(second / (1 - 0.99**k)) + 1e-10)
                w[self.moves] = drape._simplex(np.where(may, new, -1e3))[self.moves]
        return w

    def fitted(self):
        """The weights with four joints to a point, chosen together with those of the points round it."""
        first, keeps, steps = STEPS
        w = self.descend(self.start, first, PACE[0], np.ones(self.start.shape, bool))
        own = np.einsum("nkk->nk", self.alike)  # and how far each joint takes a point from where the others do
        size = np.sqrt(np.maximum(own + own.mean(axis=1, keepdims=True) - 2 * self.alike.mean(axis=1), 0))
        for keep in keeps:
            much = w * size
            for _ in range(6):
                much = (much + self.sheet.mean @ much) / 2
            much = np.where(w > 1e-4, much + 1e-9, much)
            order = np.argsort(-much, axis=1, kind="stable")[:, :keep]
            may = np.zeros(w.shape, bool)
            np.put_along_axis(may, order, True, axis=1)
            w = np.where(self.moves[:, None], drape._simplex(np.where(may, w, -1e3)), self.start)
            w = self.descend(w, steps, PACE[1], may)
        return w


def turned(V, W, lies, there, ends, by):
    """Weights to begin with of a sheet that goes round a joint on its way to its last end. Where it `lies` on what is
    beneath it (points of that) it has the weights W but for the joints of that end; from there to the points `there` at
    the end it turns by the joints `by` one after the other. `ends`: the joints of its first end and of its last."""
    off = np.maximum(cKDTree(lies).query(V)[0] - LIES, 0)
    share = np.where(there, 1.0, off / (off + cKDTree(V[there]).query(V)[0] + 1e-9))
    each, (first, last) = np.eye(W.shape[1]), ends

    def only(joints, other):
        """The weights W by these joints alone, or another joint where they have next to none."""
        own = W * np.isin(np.arange(W.shape[1]), joints)
        much = own.sum(axis=1, keepdims=True)
        return np.where(much > 0.05, own / np.maximum(much, 1e-9), each[other])

    steps = [only(np.setdiff1d(np.arange(W.shape[1]), [*last, *by]), first[-1]), *each[by], only(last, last[0])]
    at = share * (len(steps) - 1)
    begin = sum(np.maximum(1 - np.abs(at - k), 0)[:, None] * step for k, step in enumerate(steps))
    return np.where(there[:, None], W, begin)


def weights(skeleton, spec, parts, W, under, bones, matrices, beside=()):
    """Weights (n, J) of a muscle laid over what is beneath it, by its entry `spec` of `laid`, at most four joints to a
    point. `parts`: its meshes [(V, F)], whose points come one after the other; `W` the weights it begins with; `under`:
    the meshes it lies on with their weights [(V, F, W)]; `bones`: {id: [(key, V, F)]}; `matrices`: the skin matrices of
    the poses, the rest pose first; `beside`: meshes as in `under` that its points which touch them keep to. All are
    right sides."""
    sheet = Sheet(parts)
    index = lambda names: [skeleton.index(skeleton.joints(name)[0]) for name in names]  # noqa: E731
    joints = index(spec["joints"])
    joints += [int(j) for j in np.flatnonzero(W.max(axis=0) > 1e-3) if j not in joints]
    held = np.abs(sheet.V[:, 0]) < spec.get("midline", 0.0)
    for end in spec["ends"]:
        on = index(end["joints"])
        there = (strung._near(sheet.V, bones, end["bones"]) < end["within"]) & (W[:, on].sum(axis=1) > MOVES)
        held |= there
    if not held.any():
        raise ValueError("laid: a muscle that nothing holds: no point of it lies on the bones of its ends")
    if begins := spec.get("begins"):
        lies = [meshops.surface_points(P, F, strung.SAMPLING)[0] for sid in begins["from"] for _, P, F in bones[sid]]
        ends = [index(spec["ends"][k]["joints"]) for k in (0, -1)]
        W = turned(sheet.V, W, np.concatenate(lies), there, ends, index(begins["by"]))
    reach = np.concatenate([posed(sheet.V, W, M) for M in matrices])
    lo, hi = reach.min(axis=0) - ROOM, reach.max(axis=0) + ROOM
    beneath = Beneath(under, matrices, lo, hi, spec["closed"], spec.get("trunk", False))
    given, costs = W, {"contact": CONTACT, "volume": VOLUME, "fair": FAIR}
    costs |= {name: spec[name] for name in costs if name in spec}
    keeps = None
    if beside:
        P, by = np.concatenate([V for V, *_ in beside]), np.concatenate([own for *_, own in beside])
        length, nearest = cKDTree(P).query(sheet.V)
        own = np.flatnonzero(length < BESIDE)
        P, by = P[nearest[own]], by[nearest[own]]
        keeps = own, np.stack([posed(P, by, M) for M in matrices], axis=1), length[own]
    for _ in range(ROUNDS):
        found = np.zeros_like(W)
        found[:, joints] = Fit(sheet, beneath, matrices, W, joints, held, keeps, **costs).fitted()
        found[held] = given[held]
        W = found
    return W
