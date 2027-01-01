import functools
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import numpy as np
import warp as wp

from .. import parallel

wp.config.log_level = wp.LOG_WARNING
OPTIONS = {False: {"max_unroll": 5, "optimization_level": 3}, True: {"max_unroll": 1}}
SMALL, ON_CARD = 800, 3
FEW, FINER = 500, 2
_chosen, _loaded, _loading = [], set(), threading.Lock()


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


def workers(jobs):
    return min(jobs, ON_CARD) if _best().is_cuda else jobs


def threads(cores, poses):
    return 1 if _best().is_cuda else max(cores // poses, 1)


def fit_for(cubes):
    return on("cpu") if cubes < SMALL else nullcontext()


@dataclass(frozen=True)
class Kernel:
    on_card: wp.Kernel
    on_cores: wp.Kernel
    shared: bool
    listing: bool


def kernel(function, shared=False, listing=False):
    made = functools.partial(wp.kernel, function, enable_backward=False, module="unique")
    return Kernel(*(made(module_options=OPTIONS[card]) for card in (True, False)), shared, listing)


shared, listing = functools.partial(kernel, shared=True), functools.partial(kernel, listing=True)


def _ready(kernel):
    if here().is_cuda:
        return kernel.on_card
    if kernel not in _loaded:
        with _loading:
            wp.force_load("cpu", [kernel.on_cores.module])
            _loaded.add(kernel)
    return kernel.on_cores


@functools.cache
def _helpers(many):
    return ThreadPoolExecutor(many)


def share(work, parts):
    parts = list(parts)
    left, many = iter(parts), min(parallel.cores(), len(parts)) - 1

    def some():
        for part in left:
            work(part)

    helpers = [_helpers(many).submit(some) for _ in range(many)]
    try:
        some()
    finally:
        for helper in helpers:
            helper.cancel() or helper.result()


def climb(above, work):
    left, counting = np.bincount(above[above >= 0], minlength=len(above)).tolist(), threading.Lock()

    def up(k):
        work(k)
        while (k := above[k]) >= 0:
            with counting:
                left[k] -= 1
                if left[k]:
                    return
            work(k)

    share(up, [k for k, waits in enumerate(left) if not waits])


def _ranges(many, owner=None):
    count = FINER * parallel.cores() if many >= FEW and parallel.cores() > 1 else 1
    cuts = np.arange(count + 1) * many // count
    if owner is not None and count > 1:
        own = owner()
        cuts[:-1] = np.searchsorted(own, own[cuts[:-1]])
    return [slice(a, b) for a, b in zip(cuts, cuts[1:]) if a < b]


def run(kernel, many, *given, block=128, record=False, whole=False, owner=None):
    if not np.all(many):
        return None
    there, own = here(), _ready(kernel)
    if there.is_cuda or whole or not kernel.shared:
        given = (0, *given) if kernel.shared or kernel.listing else given
        return wp.launch(own, many, given, device=there, block_dim=block, record_cmd=record)

    def some(part):
        wp.launch(own, part.stop - part.start, (part.start, *given), device=there)

    share(some, _ranges(many, owner))


def listed(kernel, many, *given, count, lists=(), spare=1):
    there = here()
    parts = [] if there.is_cuda else _ranges(many)
    if len(parts) < 2:
        return run(kernel, many, *given, count, *lists)
    own, told = _ready(kernel), np.repeat(count.numpy()[None], len(parts), axis=0)
    counts, lacks = wp.array(told, dtype=count.dtype, device=there, copy=False), 0
    rooms = [[slice(len(one) * p.start // many, len(one) * p.stop // many) for one in lists] for p in parts]

    def some(k):
        part, its = parts[k], [cut(one, r.start, r.stop) for one, r in zip(lists, rooms[k])]
        wp.launch(own, part.stop - part.start, (part.start, *given, counts[k], *its), device=there)

    share(some, range(len(parts)))
    ends = np.cumsum([0, *told[:, -1].astype(int)]).tolist()
    for part, room, at, end in zip(parts, rooms, ends, ends[1:]):
        for one, r in zip(lists, room):
            if spare * (end - at) > r.stop - r.start:
                lacks = max(lacks, (end - at) * many // (part.stop - part.start) + 1, len(one) // spare + 1)
            if not lacks:
                one.numpy()[at:end] = one.numpy()[r.start : r.start + end - at]
    count.numpy()[:] = [*told[:, :-1].min(axis=0), lacks or ends[-1]]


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
