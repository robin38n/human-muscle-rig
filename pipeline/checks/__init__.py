import math

import numpy as np

LOWER_WORSE = {"volume_low", "stretch_low", "balance", "balance_held"}
TIED = 1e-9


def worse(held, value, *place):
    return (value, *place) if value > held[0] + TIED else (max(value, held[0]), *held[1:])


def first_worst(values, axis=None):
    return np.argmax(values >= np.max(values, axis=axis) - TIED, axis=axis)


def keep_worst(values, example, measure, value):
    if values is None or value is None or not math.isfinite(value):
        return
    entry = values.setdefault(example, {})
    if measure not in entry or (value < entry[measure] if measure in LOWER_WORSE else value > entry[measure]):
        entry[measure] = float(value)
