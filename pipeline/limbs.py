import numpy as np

REACH_MISS = 0.005
REACH_TURN = 3.0


def most():
    return REACH_MISS, REACH_TURN


def leg_joints(skeleton, thigh):
    shin = skeleton.child(thigh)
    return thigh, shin, skeleton.child(shin)


def across(skeleton, heel, ball):
    along = (skeleton.positions[ball.joint] + ball.offset) - (skeleton.positions[heel.joint] + heel.offset)
    out = np.cross([0.0, 1.0, 0.0], along * [1.0, 0.0, 1.0])
    return out / np.linalg.norm(out)
