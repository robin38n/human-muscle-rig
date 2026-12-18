"""`pipeline status`: what it reports as fresh or stale, and the command it names next."""

from pipeline import kept, sources, status


def test_status_collect_reports_body_and_items(monkeypatch):
    monkeypatch.setattr(kept, "overview", lambda: {"geometry": (1, 0, None), "renders": (3, 1, "code changed")})
    info = status.collect()
    assert info["body"] in ("male", "female")
    assert {"sources", "geometry", "renders", "build", "verify"} <= set(info["items"])
    assert info["items"]["geometry"] == {"status": "fresh", "kept": 1}
    assert info["items"]["renders"] == {"status": "stale", "kept": 3, "reason": "code changed"}
    assert isinstance(info["next"], str) and info["next"]


def test_status_reports_up_to_date_when_blender_verify_is_fresh(monkeypatch):
    monkeypatch.setattr(status, "_sources_status", lambda: {"status": "fresh"})
    monkeypatch.setattr(kept, "overview", lambda: {"geometry": (1, 0, None)})
    monkeypatch.setattr(status, "CARRIED", False)
    states = iter(
        [
            {"status": "fresh"},  # build
            {"status": "stale", "reason": "kept another way"},  # render
            {"status": "fresh"},  # render (blender)
            {"status": "fresh"},  # runtime
            {"status": "stale", "reason": "kept another way"},  # verify
            {"status": "fresh"},  # verify (blender)
        ]
    )
    monkeypatch.setattr(status, "_stage_status", lambda *_: next(states))
    assert status.collect()["next"] == "up to date"


def test_status_sends_every_stale_stage_to_all(monkeypatch):
    monkeypatch.setattr(status, "_sources_status", lambda: {"status": "fresh"})
    monkeypatch.setattr(kept, "overview", lambda: {"geometry": (1, 0, None)})
    monkeypatch.setattr(status, "CARRIED", False)
    fresh, stale = {"status": "fresh"}, {"status": "stale", "reason": "kept another way"}
    # build, render, render (blender), runtime, verify, verify (blender): only `all` keeps verify, either way
    states = iter([fresh, fresh, stale, fresh, stale, stale])
    monkeypatch.setattr(status, "_stage_status", lambda *_: next(states))
    assert status.collect()["next"] == "uv run python -m pipeline all"


def test_the_sources_are_found_where_fetch_keeps_them(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "CACHE", tmp_path)
    (tmp_path / "sources").mkdir()
    for spec in sources.SOURCES.values():
        (tmp_path / "sources" / spec["file"]).write_bytes(b"")
    assert status._sources_status() == {"status": "fresh"}
    (tmp_path / "sources" / sources.SOURCES["bp3d_elements"]["file"]).unlink()
    assert status._sources_status() == {"status": "missing", "reason": "missing bp3d_elements"}
