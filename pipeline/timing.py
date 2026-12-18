"""Wall time, CPU time and peak memory of the steps of a run, for the table `pipeline` prints at its end.

CPU is that of the thread that ran the step and of the child processes that ended while it ran (worker pools, node,
Swift, Blender): steps that overlap in time share their children. Peak memory is the largest resident size so far,
of this process and of its largest child. Every row is also written to build/timing/<stage>.json.
"""

import json
import sys
import threading
import time
from contextlib import contextmanager

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _psapi = ctypes.windll.psapi
    _kernel32 = ctypes.windll.kernel32
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MemoryCounters), wintypes.DWORD]
    _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    _SELF, _CHILDREN = 0, 1
else:
    import resource

    _SELF, _CHILDREN = resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN

rows = []
_lock = threading.Lock()
_SCALE = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, kibibytes elsewhere


def _children():
    if sys.platform == "win32":
        return 0.0
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    return used.ru_utime + used.ru_stime


def _peak(who):
    if sys.platform == "win32":
        if who != _SELF:
            return 0.0
        counters = _MemoryCounters(cb=ctypes.sizeof(_MemoryCounters))
        if _psapi.GetProcessMemoryInfo(_kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / 1e6
        return 0.0
    return resource.getrusage(who).ru_maxrss * _SCALE / 1e6


def _own_cpu():
    if sys.platform == "win32":
        return time.process_time()
    own = resource.getrusage(resource.RUSAGE_SELF)
    return own.ru_utime + own.ru_stime


@contextmanager
def step(name):
    """Time the block as the step `name`; nested steps name their parent first ("build: exports")."""
    start, cpu, children = time.monotonic(), time.thread_time(), _children()
    try:
        yield
    finally:
        row = {
            "step": name,
            "start": start,
            "wall": time.monotonic() - start,
            "cpu": time.thread_time() - cpu,
            "children": _children() - children,
            "peak_mb": _peak(_SELF),
            "children_peak_mb": _peak(_CHILDREN),
        }
        with _lock:
            rows.append(row)


def timed(name, work, *args, **kwargs):
    """`work(*args, **kwargs)` timed as the step `name`."""
    with step(name):
        return work(*args, **kwargs)


def table(least=0.0):
    """The rows in the order they started, those that took at least `least` seconds of wall or CPU time."""
    shown = [r for r in sorted(rows, key=lambda r: r["start"]) if max(r["wall"], r["cpu"] + r["children"]) >= least]
    lines = [f"{'step':48s} {'wall s':>8s} {'cpu s':>8s} {'+child s':>8s} {'peak MB':>8s} {'child MB':>8s}"]
    for r in shown:
        lines.append(
            f"{r['step'][:48]:48s} {r['wall']:8.2f} {r['cpu']:8.2f} {r['children']:8.2f} "
            f"{r['peak_mb']:8.0f} {r['children_peak_mb']:8.0f}"
        )
    return lines


def write(path):
    """All rows as JSON, with the process's own and its children's CPU time and peak memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    total = {
        "cpu": _own_cpu(),
        "children": _children(),
        "peak_mb": _peak(_SELF),
        "children_peak_mb": _peak(_CHILDREN),
    }
    ordered = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "start"}
               for r in sorted(rows, key=lambda r: r["start"])]  # fmt: skip
    path.write_text(json.dumps({"total": total, "steps": ordered}, indent=1) + "\n")
    return total
