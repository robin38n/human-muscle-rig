from typing import NamedTuple

import numpy as np

from . import pose

REACH_MISS = 0.005
REACH_TURN = 3.0


def most():
    return REACH_MISS, REACH_TURN


class Limb(NamedTuple):
    joints: tuple
    held: tuple
    keep: tuple = ()
    level: tuple = ()
    girdle: tuple = ()
    knee: int | None = None


def leg_joints(skeleton, thigh):
    shin = skeleton.child(thigh)
    return thigh, shin, skeleton.child(shin)


def across(skeleton, heel, ball):
    along = (skeleton.positions[ball.joint] + ball.offset) - (skeleton.positions[heel.joint] + heel.offset)
    out = np.cross([0.0, 1.0, 0.0], along * [1.0, 0.0, 1.0])
    return out / np.linalg.norm(out)


class Bending:
    def __init__(self, skeleton, q, limb, ranges):
        carried = pose.IDENTITY
        for joint in limb.girdle:
            carried = pose.qmul(carried, q[joint])
        self.names, authored = [], []
        for joint in limb.joints:
            axes = skeleton.axes[skeleton.names[joint]]
            own = pose.qmul(carried, q[joint]) if joint == limb.joints[0] else q[joint]
            given = pose.decompose(axes, own)
            self.names += [(joint, name) for name in axes]
            authored += [given.get(name, 0.0) for name in axes]
        self.authored = np.array(authored)
