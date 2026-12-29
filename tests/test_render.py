"""The reference renders (pipeline/render.py), without Blender."""

import json
from types import SimpleNamespace

import pytest

from pipeline import render


def test_a_run_that_draws_nothing_works_out_no_scene_where_no_render_lies(tmp_path, monkeypatch):
    """Every run without `--blender` posed and coloured all shots, forty seconds of work, to find no render of them."""
    asked = []
    monkeypatch.setattr(render, "BUILD", tmp_path)
    monkeypatch.setattr(render, "_matching", lambda *args: asked.append(args) or ([], [], 1))
    out = tmp_path / "renders" / "blender"
    assert render.run(draw=False) == [] and not asked and json.loads((out / "index.json").read_text()) == []
    (out / "front.png").write_bytes(b"png")  # one that is there may show an old scene
    assert render.run(draw=False) == [] and len(asked) == 1
    render.run(only="front")
    assert len(asked) == 2


def test_a_run_that_draws_nothing_does_not_wait_for_the_card(monkeypatch, tmp_path):
    """`space` may be drawing on it beside the run."""
    (tmp_path / "front.png").write_bytes(b"png")
    shot = {"name": "front", "view": {"azimuth": 0, "elevation": 0}, "frame": {"center": (0, 0, 0), "height": 1}}
    spec = {"shots": [shot], "lite": [], "size": (4, 4), "highlightColor": 0, "roleColors": 0, "xrayOpacity": 0}
    motion = SimpleNamespace(anchors={}, setups={})
    figure = SimpleNamespace(instances=[])
    release = SimpleNamespace(rigged=figure, lite=figure, patches={}, clips=[], model=lambda variant: variant)
    monkeypatch.setattr(render.blender, "drawing", lambda: pytest.fail("asked for the card"))
    monkeypatch.setattr(render.pose.Motion, "of", lambda rigged: motion)
    monkeypatch.setattr(render.fixtures, "shots", lambda *_, **__: spec)
    monkeypatch.setattr(render.fixtures, "shot_pose", lambda *_: (0, 0))
    monkeypatch.setattr(render, "shot_held", lambda *_: [])
    monkeypatch.setattr(render, "shot_layers", lambda *_: [])
    monkeypatch.setattr(render.kept, "result", lambda name, work, *_, **__: work())
    assert render._matching(tmp_path, None, release, False) == ([], [], 1)  # it shows an old scene, and goes
    assert not (tmp_path / "front.png").exists()


def test_the_scenes_are_those_of_the_release_given(monkeypatch, tmp_path):
    monkeypatch.setattr(render, "BUILD", tmp_path)
    monkeypatch.setattr(render.pose.Motion, "of", lambda rigged: pytest.fail(f"asked for {rigged}"))
    with pytest.raises(pytest.fail.Exception, match="asked for the rigged model"):
        render.run(release=type("Release", (), {"rigged": "the rigged model"}))
