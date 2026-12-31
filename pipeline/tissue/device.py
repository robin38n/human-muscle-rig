import functools
import os
from contextlib import contextmanager

import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING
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


def kernel(function):
    options = {"max_unroll": 1 if _best().is_cuda else 5}
    return wp.kernel(function, enable_backward=False, module="unique", module_options=options)


def run(kernel, many, *given):
    if np.all(many):
        wp.launch(kernel, many, given, device=here(), block_dim=128)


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
