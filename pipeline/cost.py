import ctypes
import os
import sys
import threading

RUSAGE_INFO, INSTRUCTIONS = 4, 31
INSTRUCTIONS_THEN_CYCLES = 1

_macos = ctypes.CDLL(None) if sys.platform == "darwin" else None
_lock = threading.Lock()
_mine = threading.local()
_told = [0]


def _of_process():
    held = (ctypes.c_uint64 * 64)()
    if _macos:
        _macos.proc_pid_rusage(os.getpid(), RUSAGE_INFO, held)
    return held[INSTRUCTIONS]


def _of_thread():
    held = (ctypes.c_uint64 * 2)()
    if _macos:
        _macos.thread_selfcounts(INSTRUCTIONS_THEN_CYCLES, held, ctypes.sizeof(held))
    return held[0]


def counted():
    return _of_thread() > 0


def _account():
    if not hasattr(_mine, "accounts"):
        _mine.accounts, _mine.settled = [[0, 0, 0]], 0
    now, account = _of_thread(), _mine.accounts[-1]
    _add(account, now - _mine.settled)
    _mine.settled = now
    return account


def _add(account, own=0, handed=0, units=0):
    with _lock:
        for k, more in enumerate((own, handed, units)):
            account[k] += more


def add(spent):
    instructions, units = spent
    _add(_account(), handed=instructions, units=units)


def units(count):
    add((0, count))


def handed():
    account, now = _account(), _of_process()
    with _lock:
        _, of_others, units = account
        spent = now - _told[0] + of_others, units
        account[:], _told[0] = (0, 0, 0), now
    return spent


def on_average(count, *spent):
    instructions, units = map(sum, zip(*filter(None, spent)))
    return instructions * count // max(units, 1), count


class _part:
    def __enter__(self):
        _account()
        _mine.accounts.append([0, 0, 0])
        return self

    def __exit__(self, *_):
        self.account = _account()
        _mine.accounts.pop()


class spending(_part):
    def __exit__(self, *_):
        super().__exit__()
        own, of_others, units = self.account
        self.spent = own + of_others, units
        with _lock:
            _told[0] += own


def helping(work):
    asked = _account()

    def helped(*given, **named):
        own = _part()
        try:
            with own:
                return work(*given, **named)
        finally:
            _add(asked, *own.account)

    return helped
