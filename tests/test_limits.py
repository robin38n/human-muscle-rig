"""The range of motion of the joints (limits.py), read from rig/limits.yaml."""

import pytest

from pipeline import limits
from tests.shapes import armed_skeleton


def test_limits_load_invalidates_on_fast_same_size_rewrite(tmp_path):
    sk = armed_skeleton()
    path = tmp_path / "limits.yaml"
    for _ in range(20):
        path.write_text("limits:\n  arm:\n    flexion: {limit: [-60, 180], easy: [-40, 150]}\n", encoding="utf-8")
        assert limits.load(sk, path)["arm_r"]["flexion"]["easy"] == [-40, 150]
        path.write_text("limits:\n  arm:\n    flexion: {limit: [-60, 180], easy: [-70, 150]}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="limit <= easy"):
            limits.load(sk, path)
