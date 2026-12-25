"""The steps in which a cover is made (ADR 4.5), each kept with all that its process used: an edit makes its own step
anew and those after it whose input that changes.

A step is a module of its own, which imports none of a later step: what importing a module runs, its constants among
that, counts as used by every step whose process imports it (trace.py).
"""

import pickle

from . import kept
from .paths import BODY, build_of

STEPS = ("skin", "weights", "fat", "light")  # and at last the layers with the hair (cover.py)


def _path(step, body=BODY):
    return build_of(body) / "kept" / "cover" / f"{step}.pkl"


def _asked(step, log, body):
    kept.apart(f"cover/{step}", f"cover_{step}._store", [_path(step, body)], log, body)


def taken(step, log=print):
    """What a step left, for one after it."""
    _asked(step, log, BODY)
    return pickle.loads(_path(step).read_bytes())


def leave(step, value):
    path = _path(step)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))


def run(log=print, body=BODY):
    """Make anew what does not stand of a body's cover, step by step; returns its files (`files`)."""
    for step in STEPS:
        _asked(step, log, body)
    kept.apart("cover", "cover._store", files(body), log, body)
    return files(body)


def files(body=BODY):
    """The files of a finished cover: its layers, the head without a face and the surface of its skin."""
    folder = build_of(body)
    return [folder / "cover.pkl", folder / "head.pkl", _path("surface", body)]
