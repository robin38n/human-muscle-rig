"""Anchors: places on the body that equipment or the floor holds, and the root translation that keeps them there."""

from dataclasses import dataclass

import numpy as np

from . import pose

PIN = "pin"  # in place of a target: the anchor stays where it was when its hold began


@dataclass(frozen=True)
class Anchor:
    """A place on the body: a point that moves with a joint, a region of the surface, or both.

    A point is held on a point, a line or a plane. A region alone rests on a plane with whatever part of it
    reaches furthest. Around a point the region is the tissue that lies against the prop.
    """

    name: str
    joint: int | None = None  # the joint a point moves with
    offset: tuple = (0.0, 0.0, 0.0)  # metres from that joint in the rest pose
    region: tuple = ()  # joints: the region is what is bound mostly to them

    def surface(self, skeleton, layers, world, step=3):
        """Posed positions (n, 3) of every `step`-th vertex of the region."""
        matrices = pose.skin_matrices(skeleton, world)
        parts = []
        for layer in layers.values():
            own = bound_to(layer, self.region, step)
            V, joints, weights = layer.V[::step][own], layer.joints[::step][own], layer.weights[::step][own]
            parts.append(pose.skin(V.astype(np.float64), joints, weights, matrices))
        return np.concatenate(parts)

    def at(self, skeleton, layers, world, target=None):
        """Where the anchor is for joint world matrices: its point, or the part of its region lowest on a plane."""
        if self.joint is not None:
            return world[self.joint, :3, :3] @ np.asarray(self.offset, float) + world[self.joint, :3, 3]
        if target is None or target.kind != "plane":
            raise ValueError(f"anchor {self.name} is a region: it can only rest on a plane")
        P = self.surface(skeleton, layers, world)
        return P[np.argmin(P @ target.direction)]


def bound_to(layer, joints, step=1):
    """Which of every `step`-th vertex of a layer follow the given joints with more than half their weight."""
    share = (layer.weights[::step] * np.isin(layer.joints[::step], joints)).sum(axis=1)
    return share > 0.5


def roots(skeleton, layers, rotations, lift, timeline=()):
    """Root translation (F, 3) of every frame of a clip.

    timeline: [(first frame, {Anchor: Target or PIN})], the holds of the clip in order of time; each lasts
    until the next begins. A pin keeps its anchor where it was at that first frame: where the hold before
    had put it or, in the first hold, where the other targets put it (the floor, if there are none).
    Without a timeline every frame is set on the floor by itself, `lift[f]` metres above it.
    """
    if not timeline:
        return np.array([pose.placement(skeleton, layers, q, h) for q, h in zip(rotations, lift)])
    begins = dict(timeline)
    out = np.empty((len(rotations), 3))
    held, pins, near = [], {}, np.zeros(3)
    for f, q in enumerate(rotations):
        if f in begins:
            hold = begins[f]
            before = held if f else [(anchor, target) for anchor, target in hold.items() if target is not PIN]
            world = pose.world_matrices(skeleton, q, pose.placement(skeleton, layers, q, held=before, near=near))
            pins = {
                anchor: pins.get(anchor) or pose.Target("point", anchor.at(skeleton, layers, world))
                for anchor, target in hold.items()
                if target is PIN
            }
            held = [(anchor, pins.get(anchor, target)) for anchor, target in hold.items()]
        out[f] = near = pose.placement(skeleton, layers, q, held=held, near=near)
    return out


def misses(skeleton, layers, local_q, root, held):
    """{anchor name: metres by which it is off its target} for a placed pose."""
    world = pose.world_matrices(skeleton, local_q, root)
    return {anchor.name: target.miss(anchor.at(skeleton, layers, world, target)) for anchor, target in held}
