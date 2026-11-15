"""Range of motion of the joints, from rig/limits.yaml."""

import yaml

from .paths import RIG


def load(skeleton, path=RIG / "limits.yaml"):
    """{joint name: {rotation name: {"limit": [low, high], "easy": [low, high]}}}, twins and chains spelled out."""
    out = {}
    for target, rotations in yaml.safe_load(open(path, encoding="utf-8"))["limits"].items():
        for joint in skeleton.joints(target):
            for name, ranges in rotations.items():
                if name not in skeleton.axes[joint]:
                    raise ValueError(f"limits: {joint} has no rotation {name!r}")
                low, high = ranges["limit"]
                easy_low, easy_high = ranges["easy"]
                if not low <= easy_low <= 0 <= easy_high <= high:
                    raise ValueError(f"limits: {joint}.{name} needs limit <= easy <= 0 <= easy <= limit")
                out.setdefault(joint, {})[name] = {"limit": [low, high], "easy": [easy_low, easy_high]}
    return out
