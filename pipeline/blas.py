import contextlib
import ctypes
import functools
from pathlib import Path
from types import SimpleNamespace

import numpy as np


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
    before = api.get() if api and api.get else 1
    if before != 1:
        api.put(1)
    try:
        yield
    finally:
        if before != 1:
            api.put(before)
