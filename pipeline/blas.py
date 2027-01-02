import contextlib
import ctypes
import functools
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_counting = threading.Lock()
_within = []


def _provider(library):
    for before, after in (("scipy_", "_64_"), ("", "_64_"), ("scipy_", "_"), ("", "_")):
        try:
            names = ("dpotrf", "dtrsm", "dsyrk", "dgemm", "dtrsv", "dgemv")
            addresses = {
                key: ctypes.cast(getattr(library, before + key + after), ctypes.c_void_p).value for key in names
            }
        except AttributeError:
            continue
        wide = after == "_64_"
        for end in ("64_", "_64_") if wide else ("", "_"):
            get = getattr(library, before + "openblas_get_num_threads" + end, None)
            put = getattr(library, before + "openblas_set_num_threads" + end, None)
            if get and put:
                put.argtypes, put.restype = [ctypes.c_int], None
                return SimpleNamespace(library=library, wide=wide, addresses=addresses, get=get, put=put)
        return SimpleNamespace(library=library, wide=wide, addresses=addresses, get=None, put=None)
    return None


@functools.cache
def provider():
    root = Path(np.__file__).resolve().parent
    for folder in (root.parent / "numpy.libs", root / ".dylibs", root / ".libs", root / "linalg"):
        for pattern in ("*openblas*", "_umath_linalg*.so"):
            for path in sorted(folder.glob(pattern)):
                with contextlib.suppress(OSError):
                    if choice := _provider(ctypes.CDLL(str(path))):
                        return choice
    return None


@functools.cache
def addresses(*keys):
    held = provider().addresses
    return tuple(held[key] for key in keys)


@contextlib.contextmanager
def undivided():
    api = provider()
    if not api or not api.get:
        yield
        return
    with _counting:
        _within.append(_within[0] if _within else api.get())
        api.put(1)
    try:
        yield
    finally:
        with _counting:
            before = _within.pop()
            if not _within:
                api.put(before)
