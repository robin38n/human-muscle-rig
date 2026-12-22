"""Equipment: named setups of simple props in the world the figure stands in.

A prop is a box, a cylinder along one of the model axes, a ring that hangs on a strap from a point overhead, or a band
from a point of a prop to an anchor of the body (ADR 40). Words beside its shape say how it looks (ADR 10): `finish`,
what it is made of, `edge`, how round its edges are, and `bend`, a bar that turns down into its legs. Positions are in
metres, y up, the floor at y = 0. The figure's GLB and USDZ do not hold them: each setup is a small file of its own
(dist/human-muscle-rig.setup.<setup>.glb and .usdz), and the metadata lists the props and names the files.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import yaml

from . import meshops
from .paths import NAME, RIG

FLOOR = "floor"  # held like a prop and there in every setup: the plane y = 0
AXES = "xyz"
# faces of a box by where they look, seen from the figure: (model axis, sign)
FACES = {"top": (1, 1), "bottom": (1, -1), "left": (0, 1), "right": (0, -1), "front": (2, 1), "back": (2, -1)}
RING_GRIPS = ("palm", "false_grip", "palm_heel")  # the anchors a ring is held by: a hand's on a bar (ADR 30)
STRAP = (0.038, 0.003)  # metres: a ring's strap as drawn, its width and thickness
WORDS = {  # of each kind: the words beside its shape that say how it looks
    "box": ("finish", "edge"),
    "cylinder": ("finish", "edge", "bend"),
    "ring": ("finish",),
    "band": ("finish",),
}
# what a prop can be made of; how each looks: rig/finishes.yaml
FINISHES = ("steel", "wood", "concrete", "padding", "foam", "rubber", "textile", "tape")
UNSEEN = "none"  # the finish of a prop that only marks a place for a hold: it is not drawn
PLAIN = "plain"  # the look of a prop without a finish
# what a finish adds to the shape (docs/INTEGRATION.md, "Equipment"), metres
PANEL, JOINT = (0.9, 1.3), 0.006  # concrete: panels no wider and no higher, so far apart over a core as far back
# wood: a box whose left and right sides are at least so wide, and from so high to so high, has a hand slot in them: how
# long and high it is, how far its middle lies under the top, and how far before the side it is drawn
CRATE, SLOT = (0.2, 0.3, 1.0), (0.12, 0.034, 0.1, 0.0004)
TAPE = 0.03  # tape: a flat strip so wide, its top along the cylinder's axis


class Target(NamedTuple):
    """Where a place on the body is held: on a point, on a line it may slide along, or on a plane."""

    kind: str  # point | line | plane
    point: np.ndarray  # a point of it, metres
    direction: np.ndarray | None = None  # unit axis of the line, unit normal of the plane
    tilt: float | None = None  # on a ring: degrees it leans off its strap (ADR 40); None elsewhere

    @property
    def fixes(self):
        """(3, 3) projector onto the directions in which the target holds a point."""
        if self.kind == "point":
            return np.eye(3)
        along = np.outer(self.direction, self.direction)
        return along if self.kind == "plane" else np.eye(3) - along

    def miss(self, P):
        """Metres by which the point P is off the target."""
        return float(np.linalg.norm(self.fixes @ (np.asarray(P, float) - self.point)))


@dataclass(frozen=True)
class Prop:
    id: str
    kind: str  # box | cylinder | ring
    at: tuple  # its centre; a ring's: the point overhead its strap hangs from
    size: tuple = ()  # box: extent along x, y and z
    axis: str = ""  # cylinder: the model axis it lies along
    radius: float = 0.0  # cylinder; ring: of the middle of its tube
    length: float = 0.0
    strap: float = 0.0  # ring: the strap's length, from `at` down to the ring
    tube: float = 0.0  # ring: the radius of its tube
    anchor: str = ""  # band: the anchor of the body its other end is tied to (its fixed end: `at`)
    longest: float = 0.0  # band: the most it may be stretched to (`length`: at rest; `radius`: at rest)
    finish: str = ""  # what it is made of: one of FINISHES, or UNSEEN; without, the plain colour
    edge: float = 0.0  # box, cylinder: how far its edges are rounded; as far as its radius, a cylinder ends in domes
    bend: float = 0.0  # cylinder: a bar whose ends turn down in a quarter circle of this radius, and each of its legs

    @property
    def direction(self):
        """Unit vector along a cylinder."""
        return np.eye(3)[AXES.index(self.axis)]

    @property
    def bent(self):
        """Whether it is a bar whose ends turn down; its legs have `bend` too, and stand upright."""
        return self.bend > 0 and self.axis != "y"

    @property
    def half(self):
        """Half the extent of the prop along x, y and z (a ring's as it hangs, about the middle of `bounds`)."""
        if self.kind == "box":
            return np.array(self.size) / 2
        if self.kind in ("ring", "band"):
            low, high = self.bounds()
            return (high - low) / 2
        straight = self.length / 2 - (self.bend / 2 if self.axis == "y" else self.bend)
        return np.where(self.direction > 0, straight, self.radius)

    @property
    def middle(self):
        """The middle of the prop's straight part: `at`, but of a leg, whose top makes room for the bar's curve."""
        return np.array(self.at, float) - ([0.0, self.bend / 2, 0.0] if self.axis == "y" else 0.0)

    def bounds(self):
        """Corners (low, high) of the box round the prop; a ring's as it hangs when nothing holds it; a band's at its
        fixed end."""
        if self.kind == "band":
            return np.array(self.at, float), np.array(self.at, float)
        if self.kind != "ring":
            low, high = self.middle - self.half, self.middle + self.half
            if self.bent:  # its ends point down on its legs
                out = (self.bend + self.radius) * self.direction
                low, high = low - out - [0.0, self.bend - self.radius, 0.0], high + out
            return low, high
        across = max(self.tube, STRAP[1] / 2), max(self.radius + self.tube, STRAP[0] / 2)
        low = [-across[0], -(self.strap + 2 * self.radius + self.tube), -across[1]]
        return np.array(self.at) + low, np.array(self.at) + [across[0], 0.0, across[1]]

    def distance(self, P):
        """Metres from points (n, 3) to the surface of the prop; negative inside it. A ring as it hangs."""
        if self.kind == "ring":
            return self.hanging().distance(P)
        if self.kind == "band":  # judged by the check "bands", not as a solid the body sinks into
            return np.full(len(np.asarray(P, float).reshape(-1, 3)), np.inf)
        local = np.abs(np.asarray(P, float) - self.middle)
        if self.kind == "box":
            out = local - self.half
        else:
            along = local @ self.direction
            across = np.linalg.norm(local - np.outer(along, self.direction), axis=1)
            out = np.stack([across - self.radius, along - self.half @ self.direction], axis=1)
        to = np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(axis=1), 0)
        return np.minimum(to, self._to_curves(P)) if self.bent else to

    def _to_curves(self, P):
        """Metres from points to the quarter circles in which a bent bar's ends turn down; negative inside."""
        local = np.asarray(P, float) - self.at
        q = np.stack([np.abs(local @ self.direction) - self.half @ self.direction, local[:, 1] + self.bend], axis=1)
        ends = [np.linalg.norm(q - end, axis=1) for end in ([0.0, self.bend], [self.bend, 0.0])]
        flat = np.where((q >= 0).all(axis=1), np.abs(np.linalg.norm(q, axis=1) - self.bend), np.minimum(*ends))
        return np.hypot(flat, local @ np.cross(self.direction, [0.0, 1.0, 0.0])) - self.radius

    def cores(self):
        """The solid as lines: [(points (k, 3) of a line through it, metres of solid round it)], so that a prop thinner
        than the gaps between the body's points is seen where it passes through the body (ADR 42). A cylinder its
        axis and radius, a bent bar's axis with its curves, a box its twelve edges, a ring as it hangs
        (`RingPose.cores`); a band none, as the check "bands" judges it."""
        if self.kind == "ring":
            return self.hanging().cores()
        if self.kind == "band":
            return []
        if self.kind == "cylinder":
            if self.bent:
                along, up, _ = _curved(self.length, self.bend)
                return [(self.at + np.outer(along, self.direction) + np.outer(up, [0.0, 1.0, 0.0]), float(self.radius))]
            return [(self.middle + np.outer([-1, 1], self.half * self.direction), float(self.radius))]
        return _edges(np.array(self.at, float), np.eye(3), self.half)

    def target(self, face=None, at=None, swing=None, tilt=None):
        """Where the prop holds a place on the body.

        A cylinder holds it on its axis, free to slide along, or `at` metres from its middle. A box holds it
        on the plane of one of its faces (the top unless another is named). A ring holds it at a point: where the
        ring is held when its strap is taut (`grip`).
        """
        centre = np.array(self.at, float)
        if self.kind == "band":
            raise ValueError(f"{self.id} is a band: it holds nothing, and its end is its own `anchor`")
        if self.kind == "ring":
            if face is not None or at is not None:
                raise ValueError(f"{self.id} is a ring: a hold on it takes `swing` and `tilt`")
            return Target("point", self.grip(swing, tilt))
        if swing is not None or tilt is not None:
            raise ValueError(f"{self.id} is a {self.kind}: `swing` and `tilt` belong to a ring")
        if self.kind == "cylinder":
            if face is not None:
                raise ValueError(f"{self.id} is a cylinder and has no face {face!r}")
            if at is None:
                return Target("line", centre, self.direction)
            return Target("point", centre + float(at) * self.direction)
        if at is not None:
            raise ValueError(f"{self.id} is a box: `at` only places a hold along a cylinder")
        if (face or "top") not in FACES:
            raise ValueError(f"{self.id} has no face {face!r}; a box has {', '.join(FACES)}")
        axis, sign = FACES[face or "top"]
        normal = sign * np.eye(3)[axis]
        return Target("plane", centre + normal * self.half[axis], normal)

    def carries(self, target, P, margin=0.0):
        """Whether a point held on `target` lies on the prop itself, not on the line or plane beyond its end."""
        if target.kind == "point":
            return True
        beyond = np.abs(np.asarray(P, float) - self.middle) - self.half - margin
        if target.kind == "plane":  # the distance from the plane is the hold's business
            beyond = beyond[np.abs(target.direction) < 0.5]
        else:
            beyond = beyond[np.abs(target.direction) > 0.5]
        return bool((beyond <= 0).all())

    @property
    def material(self):
        """What it is drawn in: a key of `materials()`."""
        return self.finish or PLAIN

    def surfaces(self, segments=32):
        """What is drawn of a box or a cylinder, about its `at`: [(V, F, N, material)], triangles outward oriented with
        the normals of their corners; nothing of one that is not drawn (`UNSEEN`)."""
        if self.finish == UNSEEN:
            return []
        if self.kind == "box":
            return self._box()
        if self.finish == "tape":
            half = np.where(self.direction > 0, self.length, [TAPE, self.radius, TAPE]) / 2
            V, F, N = _rounded_box(half, 0.0)
            return [(V - [0.0, half[1], 0.0], F, N, self.material)]
        if self.bent:
            V, F, N = _bow(self.radius, self.length, self.bend)
        else:
            stands = self.axis == "y" and self.at[1] - self.length / 2 <= 1e-6  # an end on the floor stays flat
            length = 2 * self.half[AXES.index(self.axis)]
            V, F, N = _cylinder(self.radius, length, segments, 0.0 if stands else self.edge, self.edge)
        # built along x, turned about y or z onto its axis
        turn = {"x": np.eye(3), "y": np.eye(3)[[1, 2, 0]], "z": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]}[self.axis]
        return [(V @ turn + self.middle - self.at, F, N @ turn, self.material)]

    def _box(self):
        """A box as its finish draws it: concrete in panels over a core, a wooden crate with a hand slot in its side."""
        size = np.array(self.size)
        if self.finish == "concrete":
            across = 0 if size[0] >= size[2] else 2
            count = np.ones(3, int)
            count[[across, 1]] = np.ceil(size[[across, 1]] / PANEL - 1e-9)
            panel = (size - (count - 1) * JOINT) / count
            each = _rounded_box(panel / 2, self.edge)
            at = [(np.array(k) - (count - 1) / 2) * (panel + JOINT) for k in np.ndindex(*count)]
            panels = joined([(each[0] + a, *each[1:]) for a in at])
            core = [(*_rounded_box(size / 2 - JOINT, 0.0), f"{self.finish}_deep")] if count.max() > 1 else []
            return [(*panels, self.finish), *core]
        out = [(*_rounded_box(size / 2, self.edge), self.material)]
        if self.finish == "wood" and size[2] >= CRATE[0] and CRATE[1] <= size[1] <= CRATE[2]:
            out.append((*joined([_slot(size / 2, side) for side in (1.0, -1.0)]), f"{self.finish}_deep"))
        return out

    def drawn(self, segments=32):
        """What is drawn of it in the world: [(V, F, material)]. A ring with its strap as it hangs; a band nothing, as
        it is drawn only between its ends (`stretched`)."""
        if self.kind == "ring":
            return self.hanging().drawn()
        if self.kind == "band":
            return []
        return [(V + self.at, F, material) for V, F, _, material in self.surfaces(segments)]

    def mesh(self, segments=32):
        """Triangles (V, F) of all that is drawn of it (`drawn`)."""
        return joined([(V, F) for V, F, _ in self.drawn(segments)])

    def describe(self):
        """The prop as the metadata lists it."""
        out = {"id": self.id, "kind": self.kind, "at": _numbers(self.at)}
        if self.kind == "box":
            out |= {"size": _numbers(self.size)}
        elif self.kind == "ring":
            out |= {"strap": float(self.strap), "radius": float(self.radius), "tube": float(self.tube)}
        elif self.kind == "band":
            sizes = {"length": float(self.length), "longest": float(self.longest), "radius": float(self.radius)}
            out |= {"anchor": self.anchor, **sizes}
        else:
            out |= {"axis": self.axis, "radius": float(self.radius), "length": float(self.length)}
        return out | {word: getattr(self, word) for word in WORDS[self.kind] if getattr(self, word)}

    def grip(self, swing=None, tilt=None):
        """Where a ring is held when its strap is taut: the middle of its tube opposite the strap, `swing` (metres
        along x and z) from straight below `at`, as far from `at` as the strap and the ring reach when the ring leans
        `tilt` degrees off its strap's line (`held`)."""
        x, z = (float(v) for v in (swing if swing is not None else (0.0, 0.0)))
        phi = np.radians(float(tilt or 0.0))
        side = self.strap**2 - (2 * self.radius * np.sin(phi)) ** 2
        if not abs(phi) < np.pi / 2 or side <= 0:
            raise ValueError(f"{self.id}: a ring leans less than 90 degrees, and less than its strap allows")
        reach = 2 * self.radius * np.cos(phi) + np.sqrt(side)
        if x * x + z * z >= reach * reach:
            raise ValueError(f"{self.id}: swung up to its strap's top; a strap holds a ring only below it")
        return np.array(self.at, float) + [x, -np.sqrt(reach * reach - x * x - z * z), z]

    def stretched(self, end):
        """A band from `at` to `end` (world): a round strand that keeps its volume, its radius
        `radius · √(length / its length now)`."""
        return BandPose(self, np.array(self.at, float), np.asarray(end, float))

    def hanging(self):
        """A ring as it hangs when nothing holds it: plumb below `at`, in the plane of y and z."""
        top = np.array(self.at, float)
        down = np.array([0.0, self.strap, 0.0])
        return RingPose(self, top - down - [0.0, self.radius, 0.0], np.eye(3), top, top - down, np.eye(3))

    def held(self, grip, along, back, tilt=0.0):
        """A ring held at `grip` (world, the middle of its tube there) by a hand whose line a bar lies along is
        `along` and the back of which faces `back` (unit vectors, world).

        The ring's tube there lies along the hand's line made square to the line from the grip to `at`, in the plane
        of the two; it leans `tilt` degrees off that line, about its tube, towards the back of the hand. The strap runs
        from `at` to the ring's point opposite the grip, square to the tube there.
        """
        top = np.array(self.at, float)
        to_top = top - np.asarray(grip, float)
        s = to_top / np.linalg.norm(to_top)
        tangent = np.asarray(along, float) - (np.asarray(along, float) @ s) * s
        if np.linalg.norm(tangent) < 1e-6:
            raise ValueError(f"{self.id}: the hand's line runs along the strap; the ring would run through the hand")
        tangent /= np.linalg.norm(tangent)
        k = np.cross(s, tangent)
        k = -k if k @ np.asarray(back, float) < 0 else k
        phi = np.radians(float(tilt))
        up = np.cos(phi) * s + np.sin(phi) * k  # from the grip to the ring's middle
        end = np.asarray(grip, float) + 2 * self.radius * up
        along_strap = (top - end) / np.linalg.norm(top - end)
        turn = np.column_stack([np.cross(up, tangent), up, tangent])
        strap = np.column_stack([np.cross(along_strap, tangent), along_strap, tangent])
        return RingPose(self, np.asarray(grip, float) + self.radius * up, turn, top, end, strap)


@dataclass(frozen=True)
class RingPose:
    """A ring and its strap as drawn. turn: columns the ring's own x (its axis), y (from where it is held, or from its
    bottom, to its middle) and z (its tube's direction there); strap: columns the strap's own x, y (up along it) and z
    (across it, the ring's tube). The strap runs from `top` to `end`."""

    ring: Prop
    centre: np.ndarray
    turn: np.ndarray
    top: np.ndarray
    end: np.ndarray
    strap: np.ndarray

    @property
    def length(self):
        """The strap's length as drawn, metres."""
        return float(np.linalg.norm(self.top - self.end))

    def distance(self, P):
        """Metres from points (n, 3) to the surface of the ring or its strap; negative inside."""
        P = np.asarray(P, float).reshape(-1, 3)
        q = (P - self.centre) @ self.turn
        across = np.linalg.norm(q[:, 1:], axis=1) - self.ring.radius
        ring = np.sqrt(across**2 + q[:, 0] ** 2) - self.ring.tube
        local = np.abs((P - self.top) @ self.strap + [0.0, self.length / 2, 0.0])
        out = local - [STRAP[1] / 2, self.length / 2, STRAP[0] / 2]
        strap = np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(axis=1), 0)
        return np.minimum(ring, strap)

    def cores(self, around=64):
        """The solid as lines (`Prop.cores`): the middle of the ring's tube, `around` straight pieces, with the tube's
        radius, and the strap's edges."""
        a = 2 * np.pi * np.arange(around + 1) / around
        circle = self.centre + self.ring.radius * (
            np.outer(np.cos(a), self.turn[:, 1]) + np.outer(np.sin(a), self.turn[:, 2])
        )
        half = np.array([STRAP[1], self.length, STRAP[0]]) / 2
        return [
            (circle, float(self.ring.tube)),
            *_edges(self.top - self.strap[:, 1] * self.length / 2, self.strap, half),
        ]

    def parts(self):
        """[(name, translation from `top`, turn, scale along y)] of the ring and the strap, as a runtime sets the
        nodes `ring` and `strap` of the setup files."""
        stretch = self.length / self.ring.strap
        return [("ring", self.centre - self.top, self.turn, 1.0), ("strap", np.zeros(3), self.strap, stretch)]

    def drawn(self):
        """The ring and its strap in the world: [(V, F, material)], triangles outward oriented."""
        meshes = zip(self.parts(), _ring_meshes(self.ring), ring_materials(self.ring))
        return [
            ((V * [1.0, stretch, 1.0]) @ turn.T + self.top + at, F, material)
            for (_, at, turn, stretch), (V, F), material in meshes
        ]

    def mesh(self):
        """Triangles (V, F) of the ring and its strap (`drawn`)."""
        return joined([(V, F) for V, F, _ in self.drawn()])


@dataclass(frozen=True)
class BandPose:
    """A band as drawn: a round strand from `start` (its prop's `at`) to `end`."""

    band: Prop
    start: np.ndarray
    end: np.ndarray

    @property
    def length(self):
        return float(np.linalg.norm(self.end - self.start))

    @property
    def radius(self):
        """Its radius as drawn, thinned as it stretches; at rest where its ends meet."""
        return self.band.radius * np.sqrt(self.band.length / max(self.length, 1e-9))

    @property
    def taut(self):
        """Whether it is drawn: neither slack nor stretched past its longest."""
        return self.band.length <= self.length <= self.band.longest

    def drawn(self):
        """The strand in the world: [(V, F, material)]; nothing where it is not taut."""
        if not self.taut:
            return []
        V, F, _ = _cylinder(self.radius, self.length, 16)
        x = (self.end - self.start) / self.length
        y = np.cross(x, [0.0, 0.0, 1.0] if abs(x[2]) < 0.9 else [1.0, 0.0, 0.0])
        y /= np.linalg.norm(y)
        V = (V + [self.length / 2, 0.0, 0.0]) @ np.stack([x, y, np.cross(x, y)]) + self.start
        return [(V, F, self.band.material)]

    def mesh(self):
        """Triangles (V, F) of the strand (`drawn`)."""
        return joined([(V, F) for V, F, _ in self.drawn()])


def ring_materials(ring):
    """What a ring and its strap are drawn in: a strap is a textile, unless the ring has the plain colour."""
    return ring.material, "textile" if ring.finish else PLAIN


def _ring_meshes(ring, around=48, across=16):
    """(V, F) of a ring about its own middle, its axis along x, and of its strap hanging from its own origin along -y,
    as the setup files hold them."""
    a = 2 * np.pi * np.arange(around) / around
    b = 2 * np.pi * np.arange(across) / across
    radial = np.stack([np.zeros(around), np.cos(a), np.sin(a)], axis=1)
    tube = np.cos(b)[None, :, None] * radial[:, None, :] + np.sin(b)[None, :, None] * np.array([1.0, 0.0, 0.0])
    V = (ring.radius * radial[:, None, :] + ring.tube * tube).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(around), np.arange(across), indexing="ij")
    k = lambda i, j: (i % around) * across + j % across  # noqa: E731
    F = np.concatenate(
        [np.stack([k(i, j), k(i + 1, j), k(i + 1, j + 1)], -1), np.stack([k(i, j), k(i + 1, j + 1), k(i, j + 1)], -1)]
    ).reshape(-1, 3)
    strap_V, strap_F, _ = _rounded_box(np.array([STRAP[1], ring.strap, STRAP[0]]) / 2, 0.0)
    return [(V, F), (strap_V - [0.0, ring.strap / 2, 0.0], strap_F)]


def _edges(centre, axes, half):
    """The twelve edges of a box, its centre, axes (columns) and half its extent along them, as [(ends (2, 3), 0.0)]."""
    out = []
    for k in range(3):
        u, v = (k + 1) % 3, (k + 2) % 3
        for su in (-1.0, 1.0):
            for sv in (-1.0, 1.0):
                local = np.zeros((2, 3))
                local[:, k], local[:, u], local[:, v] = [-half[k], half[k]], su * half[u], sv * half[v]
                out.append((centre + local @ np.asarray(axes, float).T, 0.0))
    return out


def _numbers(values):
    return [float(v) for v in values]


def joined(parts):
    """One mesh, (V, F) or (V, F, N), of several."""
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    first = np.cumsum([0, *(len(part[0]) for part in parts)])
    V, F = np.concatenate([part[0] for part in parts]), np.concatenate([part[1] + k for part, k in zip(parts, first)])
    return V, F, *(np.concatenate(N) for N in zip(*(part[2:] for part in parts)))


def _patch(V, N):
    """(V, F, N) of a net of corners (rows, columns, 3) with their normals, its triangles facing the way from column to
    column crossed with the way from row to row; none where corners meet, in the middle of a cap or on top of a dome."""
    rows, columns = V.shape[:2]
    a = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
    b, c, d = a + 1, a + columns + 1, a + columns
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    V, N = V.reshape(-1, 3), np.broadcast_to(N, V.shape).reshape(-1, 3)
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return V, F[area > 1e-12], N


def _rounded_box(half, edge):
    """(V, F, N) of a box half as large as `half` along its axes, its edges rounded by `edge` in two steps."""
    side, slope = ([-1.0, -1.0, 1.0, 1.0], [-1.0, 0.0, 0.0, 1.0]) if edge else ([-1.0, 1.0], [0.0, 0.0])
    faces = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            u, v = ((axis + 2) % 3, (axis + 1) % 3)[:: int(sign)]  # rows along u and columns along v face `sign`
            corner, N = np.zeros((2, len(side), len(side), 3))
            corner[..., axis] = N[..., axis] = sign
            corner[..., u], corner[..., v] = np.meshgrid(side, side, indexing="ij")
            N[..., u], N[..., v] = np.meshgrid(slope, slope, indexing="ij")
            N /= np.linalg.norm(N, axis=-1, keepdims=True)
            faces.append(_patch(corner * (half - edge) + edge * N, N))
    return joined(faces)


def _round(middle, out, across, radius, around):
    """The net of a round surface: circles of `radius` (one for each row) about the points `middle`, their first corner
    towards `out`, a quarter turn on towards `across` (unit vectors): (V, the unit vectors from the middle)."""
    turn = 2 * np.pi * np.arange(around + 1) / around
    away = np.cos(turn)[None, :, None] * out[:, None] + np.sin(turn)[None, :, None] * np.asarray(across)
    return middle[:, None] + np.asarray(radius)[:, None, None] * away, away


def _cylinder(radius, length, around, low=0.0, high=0.0):
    """(V, F, N) of a cylinder along x: a smooth side and two flat caps, the rims of its low and its high end rounded by
    so much, in two steps, a dome in six."""

    def rim(end, edge):
        """Rows [(x, radius, how far the normal leans from the side to the cap)]."""
        lean = np.linspace(0, np.pi / 2, (6 if edge > 0.01 else 2) + 1) if edge else [0.0]
        return [(end * (length / 2 - edge * (1 - np.sin(t))), radius - edge * (1 - np.cos(t)), end * t) for t in lean]

    x, up = np.eye(3)[:2]
    rows = [[*reversed(rim(-1, low)), *rim(1, high)]]
    for end, edge in ((-1, low), (1, high)):
        if edge < radius:
            cap = [(end * length / 2, r, end * np.pi / 2) for r in (radius - edge, 0.0)]
            rows.append(cap[::end])
    out = []
    for at, r, lean in (np.transpose(row) for row in rows):
        V, away = _round(at[:, None] * x, np.tile(up, (len(at), 1)), np.cross(x, up), r, around)
        out.append(_patch(V, np.cos(lean)[:, None, None] * away + np.sin(lean)[:, None, None] * x))
    return joined(out)


def _curved(length, bend, steps=8):
    """The middle of a bent bar from leg to leg: how far its points lie along the bar and up from its middle, and the
    angle by which the outside of the bend leans from straight up there."""
    turn = np.linspace(0, np.pi / 2, steps + 1)
    side, lean = np.repeat([-1.0, 1.0], steps + 1), np.concatenate([turn[::-1], turn])
    return side * (length / 2 - bend + bend * np.sin(lean)), bend * (np.cos(lean) - 1), side * lean


def _bow(radius, length, bend, around=16):
    """(V, F, N) of a bent bar along x from leg to leg, its two ends closed where it meets them."""
    along, up, lean = _curved(length, bend)
    middle = np.stack([along, up, np.zeros(len(along))], axis=1)
    out = np.stack([np.sin(lean), np.cos(lean), np.zeros(len(lean))], axis=1)
    parts = [_patch(*_round(middle, out, [0.0, 0.0, 1.0], np.full(len(middle), radius), around))]
    for row, step in ((0, 1), (-1, -1)):
        V, _ = _round(middle[[row, row]], out[[row, row]], [0.0, 0.0, 1.0], [0.0, radius][::step], around)
        parts.append(_patch(V, np.array([0.0, -1.0, 0.0])))
    return joined(parts)


def _slot(half, side, steps=6):
    """(V, F, N) of the hand slot in the side of a crate that looks along x by `side`: a flat oblong just before it."""
    long, high, under, before = SLOT
    turn = np.linspace(-np.pi / 2, np.pi / 2, steps + 1)
    end = np.stack([np.zeros(len(turn)), np.sin(turn), np.cos(turn)], axis=1) * high / 2 + [0, 0, (long - high) / 2]
    rim = np.concatenate([end, end * [1, -1, -1], end[:1]])
    net = np.stack([np.zeros(rim.shape), rim][:: int(side)]) + [side * (half[0] + before), half[1] - under, 0.0]
    return _patch(net, np.array([side, 0.0, 0.0]))


def files(setup):
    """Paths in dist/ of the files of a setup."""
    return {"glb": f"{NAME}.setup.{setup}.glb", "usdz": f"{NAME}.setup.{setup}.usdz"}


def finishes():
    """What equipment is made of, {finish: its look}, as rig/finishes.yaml has it and the metadata lists it."""
    return yaml.safe_load(open(RIG / "finishes.yaml", encoding="utf-8"))


def materials():
    """{material: {"color" (sRGB, 0-255), "metalness", "roughness"}} of all a prop is drawn in: each finish, and what
    lies deep in one (`<finish>_deep`: a joint, a slot)."""
    out = {}
    for name, look in finishes().items():
        out[name] = {k: look[k] for k in ("color", "metalness", "roughness")}
        if "deep" in look:
            out[f"{name}_deep"] = {**out[name], "color": look["deep"]}
    return out


def static_meshes(setup):
    """The props of a setup, {id: Prop}, for the setup files: each with its `surfaces` about its own centre, or with
    `children`: a ring's, the ring and its strap as they hang; of a band, and of a prop that is not drawn, none."""
    out = []
    for prop in setup.values():
        node = {"name": prop.id, "at": prop.at}  # a prop sits where its `at` says: a node translation in the files
        if prop.kind == "ring":  # a runtime moves the two
            node["children"] = [
                {"name": name, "at": tuple(at), "surfaces": [(V, F, meshops.vertex_normals(V, F), material)]}
                for (name, at, _, _), (V, F), material in zip(
                    prop.hanging().parts(), _ring_meshes(prop), ring_materials(prop)
                )
            ]
        elif prop.kind == "band" or prop.finish == UNSEEN:  # a runtime draws a band's strand between its ends
            node["children"] = []
        else:
            node["surfaces"] = prop.surfaces()
        out.append(node)
    return out


def _unfit(prop, spec):
    """What is wrong with the words of a prop as written (`spec`), or None."""
    if "finish" in spec and prop.finish not in (*FINISHES, UNSEEN):
        return f"finish must be one of {', '.join(FINISHES)}, or {UNSEEN} for a prop that is not drawn"
    thin = min(prop.size) / 2 if prop.kind == "box" else min(prop.radius, prop.length / 2)
    if "edge" in spec and not 0 < prop.edge <= thin:
        return "an edge is rounded by more than 0, and by no more than the prop is thin"
    if prop.finish == "tape" and prop.axis not in ("x", "z"):
        return "tape is a level cylinder, the line it runs along"
    room = prop.length if prop.axis == "y" else min(prop.length / 2, prop.at[1])
    if "bend" in spec and not prop.radius < prop.bend < room:
        return "a bend is wider than the bar is thick, and has room between the bar's legs and above the floor"
    return None


def floor():
    return Target("plane", np.zeros(3), np.array([0.0, 1.0, 0.0]))


def load(setups):
    """{setup name: {prop id: Prop}} from the `setups` of rig/motion/, checked."""
    out = {}
    for name, setup in setups.items():
        props = {}
        for spec in setup.get("props", ()):
            spec = dict(spec)
            where = f"setup {name}: prop {spec.get('id')!r}"
            if not spec.get("id") or spec["id"] == FLOOR or spec["id"] in props:
                raise ValueError(f"{where} needs an id of its own (`{FLOOR}` is taken)")
            wanted = {
                "box": {"id", "kind", "at", "size"},
                "cylinder": {"id", "kind", "at", "axis", "radius", "length"},
                "ring": {"id", "kind", "at", "strap", "radius", "tube"},
                "band": {"id", "kind", "at", "anchor", "length", "longest", "radius"},
            }
            if spec.get("kind") not in wanted:
                raise ValueError(f"{where} must be a box, a cylinder, a ring or a band")
            words = WORDS[spec["kind"]]
            if set(spec) - set(words) != wanted[spec["kind"]]:
                raise ValueError(
                    f"{where}: a {spec['kind']} has {', '.join(sorted(wanted[spec['kind']]))}, and may have "
                    f"{', '.join(words)}"
                )
            if spec["kind"] == "cylinder" and spec["axis"] not in AXES:
                raise ValueError(f"{where}: axis must be x, y or z")
            sizes = {
                "box": spec.get("size"),
                "cylinder": [spec.get("radius"), spec.get("length")],
                "band": [spec.get("length"), spec.get("longest"), spec.get("radius")],
            }.get(spec["kind"], [spec.get("strap"), spec.get("radius"), spec.get("tube")])
            if len(spec["at"]) != 3 or len(sizes) != (2 if spec["kind"] == "cylinder" else 3) or min(sizes) <= 0:
                raise ValueError(f"{where}: sizes must be positive and positions have three numbers")
            if spec["kind"] == "ring" and spec["tube"] >= spec["radius"]:
                raise ValueError(f"{where}: a ring's tube is thinner than the ring is wide (tube < radius)")
            if spec["kind"] == "band" and (spec["longest"] <= spec["length"] or not isinstance(spec["anchor"], str)):
                raise ValueError(f"{where}: a band stretches (longest > length) and ends at an anchor of the body")
            for key in ("at", "size"):
                if key in spec:
                    spec[key] = tuple(float(v) for v in spec[key])
            props[spec["id"]] = prop = Prop(**spec)
            if problem := _unfit(prop, spec):
                raise ValueError(f"{where}: {problem}")
        for band in (p for p in props.values() if p.kind == "band"):
            solid = [p for p in props.values() if p.kind in ("box", "cylinder")]
            if abs(band.at[1]) > 0.01 and not any(p.distance([band.at])[0] <= 0.01 for p in solid):
                raise ValueError(f"setup {name}: band {band.id} is tied to a box, a cylinder or the floor: `at` on one")
        out[name] = props
    return out
