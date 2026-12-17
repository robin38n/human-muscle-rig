"""Range of motion of the joints, from rig/limits.yaml."""

from pathlib import Path

import yaml

from . import trace
from .paths import RIG

_yaml_cache = {}  # str(path): ((mtime_ns, size), parsed dict)
_loaded_cache = {}  # (id(skeleton), str(path), mtime_ns, size): limits dict


def _raw(path):
    path = Path(path)
    st = path.stat()
    sig = (st.st_mtime_ns, st.st_size)
    key = str(path)
    hit = _yaml_cache.get(key)
    if hit and hit[0] == sig:
        trace.read(path)
        return hit[1], sig
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)["limits"]
    _yaml_cache[key] = (sig, data)
    return data, sig


def load(skeleton, path=RIG / "limits.yaml"):
    """{joint name: {rotation name: {"limit": [low, high], "easy": [low, high]}}}, twins and chains spelled out."""
    raw, sig = _raw(path)
    key = (id(skeleton), tuple(skeleton.names), str(path), sig)
    if key in _loaded_cache:
        return _loaded_cache[key]
    out = {}
    for target, rotations in raw.items():
        for joint in skeleton.joints(target):
            for name, ranges in rotations.items():
                if name not in skeleton.axes[joint]:
                    raise ValueError(f"limits: {joint} has no rotation {name!r}")
                low, high = ranges["limit"]
                easy_low, easy_high = ranges["easy"]
                if not low <= easy_low <= 0 <= easy_high <= high:
                    raise ValueError(f"limits: {joint}.{name} needs limit <= easy <= 0 <= easy <= limit")
                out.setdefault(joint, {})[name] = {"limit": [low, high], "easy": [easy_low, easy_high]}
    if len(_loaded_cache) > 16:
        _loaded_cache.clear()
    _loaded_cache[key] = out
    return out
