"""Equipment: named setups of simple props in the world the figure stands in.

A prop is a box, a cylinder along one of the model axes, a ring that hangs on a strap from a point overhead, or a band
from a point of a prop to an anchor of the body (DESIGN §40). Positions are in metres, y up, the floor at y = 0. The
figure's GLB and USDZ do not hold them: each setup is a small file of its own (dist/human-muscle-rig.setup.<setup>.glb
and .usdz), and the metadata lists the props and names the files.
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
RING_GRIPS = ("palm", "false_grip", "palm_heel")  # the anchors a ring is held by: a hand's on a bar (DESIGN §30)
STRAP = (0.038, 0.003)  # metres: a ring's strap as drawn, its width and thickness


class Target(NamedTuple):
    """Where a place on the body is held: on a point, on a line it may slide along, or on a plane."""

    kind: str  # point | line | plane
    point: np.ndarray  # a point of it, metres
    direction: np.ndarray | None = None  # unit axis of the line, unit normal of the plane
    tilt: float | None = None  # on a ring: degrees it leans off its strap (DESIGN §40); None elsewhere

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

    @property
    def direction(self):
        """Unit vector along a cylinder."""
        return np.eye(3)[AXES.index(self.axis)]

    @property
    def half(self):
        """Half the extent of the prop along x, y and z (a ring's as it hangs, about the middle of `bounds`)."""
        if self.kind == "box":
            return np.array(self.size) / 2
        if self.kind in ("ring", "band"):
            low, high = self.bounds()
            return (high - low) / 2
        return np.where(self.direction > 0, self.length / 2, self.radius)

    def bounds(self):
        """Corners (low, high) of the box round the prop; a ring's as it hangs when nothing holds it; a band's at its
        fixed end."""
        if self.kind == "band":
            return np.array(self.at, float), np.array(self.at, float)
        if self.kind != "ring":
            return np.array(self.at) - self.half, np.array(self.at) + self.half
        across = max(self.tube, STRAP[1] / 2), max(self.radius + self.tube, STRAP[0] / 2)
        low = [-across[0], -(self.strap + 2 * self.radius + self.tube), -across[1]]
        return np.array(self.at) + low, np.array(self.at) + [across[0], 0.0, across[1]]

    def distance(self, P):
        """Metres from points (n, 3) to the surface of the prop; negative inside it. A ring as it hangs."""
        if self.kind == "ring":
            return self.hanging().distance(P)
        if self.kind == "band":  # judged by the check "bands", not as a solid the body sinks into
            return np.full(len(np.asarray(P, float).reshape(-1, 3)), np.inf)
        local = np.abs(np.asarray(P, float) - self.at)
        if self.kind == "box":
            out = local - self.half
        else:
            along = local @ self.direction
            across = np.linalg.norm(local - np.outer(along, self.direction), axis=1)
            out = np.stack([across - self.radius, along - self.length / 2], axis=1)
        return np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(axis=1), 0)

    def cores(self):
        """The solid as lines: [(points (k, 3) of a line through it, metres of solid round it)], so that a prop thinner
        than the gaps between the body's points is seen where it passes through the body (DESIGN §42). A cylinder its
        axis and radius, a box its twelve edges, a ring as it hangs (`RingPose.cores`); a band none, as the check
        "bands" judges it."""
        if self.kind == "ring":
            return self.hanging().cores()
        if self.kind == "band":
            return []
        if self.kind == "cylinder":
            return [(np.array(self.at) + np.outer([-0.5, 0.5], self.length * self.direction), float(self.radius))]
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
        beyond = np.abs(np.asarray(P, float) - self.at) - self.half - margin
        if target.kind == "plane":  # the distance from the plane is the hold's business
            beyond = beyond[np.abs(target.direction) < 0.5]
        else:
            beyond = beyond[np.abs(target.direction) > 0.5]
        return bool((beyond <= 0).all())

    def mesh(self, segments=32):
        """Triangles (V, F) of its surface, outward oriented. Edges are split, so smooth shading keeps faces flat.
        A ring with its strap as it hangs."""
        if self.kind == "ring":
            return self.hanging().mesh()
        if self.kind == "band":  # drawn only between its ends (`stretched`)
            return np.zeros((0, 3)), np.zeros((0, 3), int)
        if self.kind == "box":
            V, F = _box(self.half)
        else:
            V, F = _cylinder(self.radius, self.length, segments)
            V = np.roll(V, AXES.index(self.axis), axis=1)  # built along x; an even permutation keeps the winding
        return V + self.at, F

    def describe(self):
        """The prop as the metadata lists it."""
        out = {"id": self.id, "kind": self.kind, "at": _numbers(self.at)}
        if self.kind == "box":
            return {**out, "size": _numbers(self.size)}
        if self.kind == "ring":
            return {**out, "strap": float(self.strap), "radius": float(self.radius), "tube": float(self.tube)}
        if self.kind == "band":
            sizes = {"length": float(self.length), "longest": float(self.longest), "radius": float(self.radius)}
            return {**out, "anchor": self.anchor, **sizes}
        return {**out, "axis": self.axis, "radius": float(self.radius), "length": float(self.length)}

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

    def mesh(self):
        """Triangles (V, F) of the ring and its strap in the world, outward oriented."""
        out_V, out_F = [], []
        for (_, at, turn, stretch), (V, F) in zip(self.parts(), _ring_meshes(self.ring)):
            out_F.append(F + sum(len(v) for v in out_V))
            out_V.append((V * [1.0, stretch, 1.0]) @ turn.T + self.top + at)
        return np.concatenate(out_V), np.concatenate(out_F)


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

    def mesh(self):
        """Triangles (V, F) of the strand in the world; none where it is not taut."""
        if not self.taut:
            return np.zeros((0, 3)), np.zeros((0, 3), int)
        V, F = _cylinder(self.radius, self.length, 16)
        x = (self.end - self.start) / self.length
        y = np.cross(x, [0.0, 0.0, 1.0] if abs(x[2]) < 0.9 else [1.0, 0.0, 0.0])
        y /= np.linalg.norm(y)
        return (V + [self.length / 2, 0.0, 0.0]) @ np.stack([x, y, np.cross(x, y)]) + self.start, F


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
    strap_V, strap_F = _box(np.array([STRAP[1], ring.strap, STRAP[0]]) / 2)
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


def _box(half):
    V, F = [], []
    for axis in range(3):
        u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
        for sign in (1.0, -1.0):
            n = sign * np.eye(3)[axis]
            corners = [n - u - v, n + u - v, n + u + v, n - u + v]
            base = len(V)
            V += [c * half for c in corners]
            F += (
                [[base, base + 1, base + 2], [base, base + 2, base + 3]]
                if sign > 0
                else [
                    [base, base + 2, base + 1],
                    [base, base + 3, base + 2],
                ]
            )
    return np.array(V), np.array(F)


def _cylinder(radius, length, segments):
    """Along x: a smooth side and two flat caps with vertices of their own."""
    angle = 2 * np.pi * np.arange(segments) / segments
    ring = np.stack([np.zeros(segments), radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    low, high = ring - [length / 2, 0, 0], ring + [length / 2, 0, 0]
    V = np.concatenate([low, high, low, [[-length / 2, 0, 0]], high, [[length / 2, 0, 0]]])
    k = np.arange(segments)
    n = (k + 1) % segments
    side = np.concatenate([np.stack([k, n, n + segments], 1), np.stack([k, n + segments, k + segments], 1)])
    cap_low = np.stack([np.full(segments, 3 * segments), 2 * segments + n, 2 * segments + k], 1)
    cap_high = np.stack([np.full(segments, 4 * segments + 1), 3 * segments + 1 + k, 3 * segments + 1 + n], 1)
    return V, np.concatenate([side, cap_low, cap_high])


def files(setup):
    """Paths in dist/ of the files of a setup."""
    return {"glb": f"{NAME}.setup.{setup}.glb", "usdz": f"{NAME}.setup.{setup}.usdz"}


def color():
    """The colour props are drawn in (sRGB, 0-255), as in the reference renders."""
    return tuple(yaml.safe_load(open(RIG / "shots.yaml", encoding="utf-8"))["prop_color"])


def static_meshes(setup):
    """The props of a setup, {id: Prop}, for the setup files: each as a mesh about its own centre, with normals; a ring
    as a node with `children`, the ring and its strap as they hang."""
    out = []
    for prop in setup.values():
        if prop.kind == "band":  # an empty node: a runtime draws the strand between its ends
            out.append({"name": prop.id, "at": prop.at, "children": []})
            continue
        if prop.kind == "ring":  # a node at `at` holding the ring and the strap as they hang, which a runtime moves
            hanging = prop.hanging().parts()
            children = [
                {"name": name, "at": tuple(at), "V": V, "F": F, "N": meshops.vertex_normals(V, F)}
                for (name, at, _, _), (V, F) in zip(hanging, _ring_meshes(prop))
            ]
            out.append({"name": prop.id, "at": prop.at, "children": children})
            continue
        V, F = prop.mesh()
        V = V - np.array(prop.at)  # a prop sits where its `at` says: a node translation in the files
        out.append({"name": prop.id, "at": prop.at, "V": V, "F": F, "N": meshops.vertex_normals(V, F)})
    return out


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
            if set(spec) != wanted[spec["kind"]]:
                raise ValueError(f"{where}: a {spec['kind']} has {', '.join(sorted(wanted[spec['kind']]))}")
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
            props[spec["id"]] = Prop(**spec)
        for band in (p for p in props.values() if p.kind == "band"):
            solid = [p for p in props.values() if p.kind in ("box", "cylinder")]
            if abs(band.at[1]) > 0.01 and not any(p.distance([band.at])[0] <= 0.01 for p in solid):
                raise ValueError(f"setup {name}: band {band.id} is tied to a box, a cylinder or the floor: `at` on one")
        out[name] = props
    return out
