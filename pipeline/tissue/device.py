import functools
import os
from contextlib import contextmanager, nullcontext

import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING
UNROLLED = {False: 5, True: 1}
SMALL, ON_CARD = 800, 2
_chosen = []


@functools.cache
def _best():
    allowed = os.environ.get("PIPELINE_GPU") != "0"
    return wp.get_device("cuda:0" if allowed and wp.is_cuda_available() else "cpu")


def here():
    return _chosen[-1] if _chosen else _best()


@contextmanager
def on(name):
    _chosen.append(wp.get_device(name))
    try:
        yield
    finally:
        _chosen.pop()


def on_card(workers):
    return min(workers, ON_CARD) if _best().is_cuda else 0


def without_card():
    os.environ["PIPELINE_GPU"] = "0"


def fit_for(cubes):
    return on("cpu") if cubes < SMALL else nullcontext()


def kernel(function):
    made = functools.partial(wp.kernel, function, enable_backward=False, module="unique")
    return {kind: made(module_options={"max_unroll": most}) for kind, most in UNROLLED.items()}


def run(kernel, many, *given, block=128, record=False):
    if np.all(many):
        there = here()
        return wp.launch(kernel[there.is_cuda], many, given, device=there, block_dim=block, record_cmd=record)


def zeros(shape, kind):
    return wp.zeros(shape, dtype=kind, device=here())


def empty(shape, kind):
    return wp.empty(shape, dtype=kind, device=here())


def given(array, kind):
    return wp.array(array, dtype=kind, device=here())


def number(array):
    return array.numpy()[0].item()


def cut(array, first, end):
    return array[first:end] if end > first else empty((0, *array.shape[1:]), array.dtype)


class Mirror:
    def __init__(self):
        self.held = {}

    def __call__(self, name, array, kind):
        key = name, here().alias
        held = self.held.get(key)
        if held is None or held[0] is not array:
            held = self.held[key] = array, given(array, kind)
            array.flags.writeable = False
        return held[1]

    def __reduce__(self):
        return Mirror, ()


class Sent:
    @functools.cached_property
    def sent(self):
        return Mirror()
