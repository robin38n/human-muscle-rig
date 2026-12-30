import ctypes
import sys
import threading

INSTRUCTIONS_THEN_CYCLES = 1

_counts = getattr(ctypes.CDLL(None), "thread_selfcounts", None) if sys.platform == "darwin" else None
_lock = threading.Lock()
_mine = threading.local()


def _own():
    held = (ctypes.c_uint64 * 2)()
    if _counts:
        _counts(INSTRUCTIONS_THEN_CYCLES, held, ctypes.sizeof(held))
    return held[0]


def _account():
    if not hasattr(_mine, "accounts"):
        _mine.accounts, _mine.settled = [[0, 0]], 0
    now, account = _own(), _mine.accounts[-1]
    add((now - _mine.settled, 0), account)
    _mine.settled = now
    return account


def add(spent, account=None):
    account = _account() if account is None else account
    with _lock:
        account[0] += spent[0]
        account[1] += spent[1]


def units(count):
    add((0, count))


def handed():
    account = _account()
    with _lock:
        spent = tuple(account)
        account[:] = 0, 0
    return spent


def on_average(count, *spent):
    instructions, units = map(sum, zip(*filter(None, spent)))
    return instructions * count // max(units, 1), count


class spending:
    def __enter__(self):
        _account()
        _mine.accounts.append([0, 0])
        return self

    def __exit__(self, *_):
        self.spent = tuple(_account())
        _mine.accounts.pop()


def helping(work):
    asked = _account()

    def helped(*given, **named):
        own = spending()
        try:
            with own:
                return work(*given, **named)
        finally:
            add(own.spent, asked)

    return helped
