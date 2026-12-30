import ctypes
import os
import sys
import threading

RUSAGE_INFO, INSTRUCTIONS = 4, 31

_lock = threading.Lock()
_open = []
_more = [0, 0]


def _own():
    if sys.platform != "darwin":
        return 0
    held = (ctypes.c_uint64 * 64)()
    ctypes.CDLL(None).proc_pid_rusage(os.getpid(), RUSAGE_INFO, held)
    return held[INSTRUCTIONS]


def _untold():
    return _own() + _more[0], _more[1]


def _tell(spent):
    _more[0] -= spent[0]
    _more[1] -= spent[1]


def add(spent):
    with _lock:
        _more[0] += spent[0]
        _more[1] += spent[1]


def units(count):
    add((0, count))


def handed():
    with _lock:
        spent = _untold()
        _tell(spent)
    return spent


class spending:
    def __enter__(self):
        self.thread, self.spent = threading.get_ident(), None
        with _lock:
            beside = [other for other in _open if other.thread != self.thread]
            for one in (self, *beside):
                one.alone = not beside
            _open.append(self)
            self.before = _untold()
        return self

    def __exit__(self, *_):
        with _lock:
            _open.remove(self)
            if self.alone:
                self.spent = tuple(now - before for now, before in zip(_untold(), self.before))
                _tell(self.spent)
