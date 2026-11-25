"""Equipment: named setups of simple props in the world the figure stands in.

A prop is a box, or a cylinder along one of the model axes. Positions are in metres, y up, the floor at
y = 0. The figure's GLB and USDZ do not hold them: each setup is a small file of its own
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


class Target(NamedTuple):
    """Where a place on the body is held: on a point, on a line it may slide along, or on a plane."""

    kind: str  # point | line | plane
    point: np.ndarray  # a point of it, metres
    direction: np.ndarray | None = None  # unit axis of the line, unit normal of the plane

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
    kind: str  # box | cylinder
    at: tuple  # its centre
    size: tuple = ()  # box: extent along x, y and z
    axis: str = ""  # cylinder: the model axis it lies along
    radius: float = 0.0
    length: float = 0.0

    @property
    def direction(self):
        """Unit vector along a cylinder."""
        return np.eye(3)[AXES.index(self.axis)]

    @property
    def half(self):
        """Half the extent of the prop along x, y and z."""
        if self.kind == "box":
            return np.array(self.size) / 2
        return np.where(self.direction > 0, self.length / 2, self.radius)

    def distance(self, P):
        """Metres from points (n, 3) to the surface of the prop; negative inside it."""
        local = np.abs(np.asarray(P, float) - self.at)
        if self.kind == "box":
            out = local - self.half
        else:
            along = local @ self.direction
            across = np.linalg.norm(local - np.outer(along, self.direction), axis=1)
            out = np.stack([across - self.radius, along - self.length / 2], axis=1)
        return np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(axis=1), 0)

    def target(self, face=None, at=None):
        """Where the prop holds a place on the body.

        A cylinder holds it on its axis, free to slide along, or `at` metres from its middle. A box holds it
        on the plane of one of its faces (the top unless another is named).
        """
        centre = np.array(self.at, float)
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
        beyond = np.abs(np.asarray(P, float) - self.at) - self.half - margin
        if target.kind == "plane":  # the distance from the plane is the hold's business
            beyond = beyond[np.abs(target.direction) < 0.5]
        elif target.kind == "line":
            beyond = beyond[np.abs(target.direction) > 0.5]
        else:
            return True
        return bool((beyond <= 0).all())

    def mesh(self, segments=32):
        """Triangles (V, F) of its surface, outward oriented. Edges are split, so smooth shading keeps faces flat."""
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
        return {**out, "axis": self.axis, "radius": float(self.radius), "length": float(self.length)}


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
    """The props of a setup, {id: Prop}, for the setup files: each as a mesh about its own centre, with normals."""
    out = []
    for prop in setup.values():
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
            wanted = {"box": {"id", "kind", "at", "size"}, "cylinder": {"id", "kind", "at", "axis", "radius", "length"}}
            if spec.get("kind") not in wanted:
                raise ValueError(f"{where} must be a box or a cylinder")
            if set(spec) != wanted[spec["kind"]]:
                raise ValueError(f"{where}: a {spec['kind']} has {', '.join(sorted(wanted[spec['kind']]))}")
            if spec["kind"] == "cylinder" and spec["axis"] not in AXES:
                raise ValueError(f"{where}: axis must be x, y or z")
            sizes = spec["size"] if spec["kind"] == "box" else [spec["radius"], spec["length"]]
            if len(spec["at"]) != 3 or len(sizes) != (3 if spec["kind"] == "box" else 2) or min(sizes) <= 0:
                raise ValueError(f"{where}: sizes must be positive and positions have three numbers")
            for key in ("at", "size"):
                if key in spec:
                    spec[key] = tuple(float(v) for v in spec[key])
            props[spec["id"]] = Prop(**spec)
        out[name] = props
    return out
