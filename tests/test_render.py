"""The reference renders (pipeline/render.py), without Blender."""

import json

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


def test_the_scenes_are_those_of_the_release_given(monkeypatch, tmp_path):
    monkeypatch.setattr(render, "BUILD", tmp_path)
    monkeypatch.setattr(render.pose.Motion, "of", lambda rigged: pytest.fail(f"asked for {rigged}"))
    with pytest.raises(pytest.fail.Exception, match="asked for the rigged model"):
        render.run(release=type("Release", (), {"rigged": "the rigged model"}))
