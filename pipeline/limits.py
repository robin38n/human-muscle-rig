"""Range of motion of the joints, from rig/limits.yaml."""

import hashlib
from pathlib import Path

import yaml

from .paths import RIG

_yaml_cache = {}  # sha256 bytes: parsed dict
_loaded_cache = {}  # (skeleton sig, sha256 bytes): limits dict


def _raw(path):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).digest()
    hit = _yaml_cache.get(digest)
    if hit is not None:
        return hit, digest
    data = yaml.safe_load(raw.decode("utf-8"))["limits"]
    if len(_yaml_cache) > 16:
        _yaml_cache.clear()
    _yaml_cache[digest] = data
    return data, digest


def load(skeleton, path=RIG / "limits.yaml"):
    """{joint name: {rotation name: {"limit": [low, high], "easy": [low, high]}}}, twins and chains spelled out."""
    raw, digest = _raw(path)
    axes_sig = tuple((n, tuple(skeleton.axes.get(n, ()))) for n in skeleton.names)
    key = (axes_sig, digest)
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
