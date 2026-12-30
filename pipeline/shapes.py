import numpy as np

from . import native, props

FLOOR, BOX, CYLINDER, BENT, RING = range(5)
NUMBERS = 30


def numbers(shape):
    shape = shape.hanging() if isinstance(shape, props.Prop) and shape.kind == "ring" else shape
    if shape is None:
        parts = [FLOOR]
    elif isinstance(shape, props.RingPose):
        half = np.array([props.STRAP[1], shape.length, props.STRAP[0]]) / 2
        ring = shape.ring.radius, shape.ring.tube
        parts = [RING, shape.centre, shape.turn, *ring, shape.top, shape.strap, half]
    elif shape.kind == "box":
        parts = [BOX, shape.middle, shape.half]
    else:
        axis = props.AXES.index(shape.axis)
        straight = shape.middle, axis, shape.half[axis], shape.radius
        parts = [BENT, *straight, shape.at, shape.bend] if shape.bent else [CYLINDER, *straight]
    flat = np.concatenate([np.ravel(np.asarray(part, float)) for part in parts])
    return np.pad(flat, (0, NUMBERS - len(flat)))


def distances(shape, P):
    P = np.ascontiguousarray(P, np.float64).reshape(-1, 3)
    out = np.empty(len(P))
    native.compiled("shaped", "distances")(numbers(shape), P, out)
    return out


def ways_out(shape, P):
    P = np.ascontiguousarray(P, np.float64).reshape(-1, 3)
    out = np.empty(P.shape)
    native.compiled("shaped", "ways_out")(numbers(shape), P, out)
    return out


def within(points, p):
    way = np.empty(2)
    off = native.compiled("shaped", "within")(np.array(points, np.float64, order="C").reshape(-1, 2), p, way)
    return off, way if way.any() else None
