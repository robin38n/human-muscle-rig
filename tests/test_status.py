"""`pipeline status`: what it reports as fresh or stale, and the command it names next."""

from pipeline import status


def test_status_collect_reports_body_and_items():
    info = status.collect()
    assert info["body"] in ("male", "female")
    assert {"sources", "geometry", "model", "lite", "patched", "build", "verify"} <= set(info["items"])
    assert isinstance(info["next"], str) and info["next"]


def test_status_reports_up_to_date_when_blender_verify_is_fresh(monkeypatch):
    monkeypatch.setattr(status, "_sources_status", lambda: {"status": "fresh"})
    monkeypatch.setattr(status, "_kept_status", lambda *_: {"status": "fresh"})
    monkeypatch.setattr(status, "_attachments_status", lambda: {"status": "cached"})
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
    monkeypatch.setattr(status, "_kept_status", lambda *_: {"status": "fresh"})
    monkeypatch.setattr(status, "_attachments_status", lambda: {"status": "cached"})
    monkeypatch.setattr(status, "CARRIED", False)
    fresh, stale = {"status": "fresh"}, {"status": "stale", "reason": "kept another way"}
    # build, render, render (blender), runtime, verify, verify (blender): only `all` keeps verify, either way
    states = iter([fresh, fresh, stale, fresh, stale, stale])
    monkeypatch.setattr(status, "_stage_status", lambda *_: next(states))
    assert status.collect()["next"] == "uv run python -m pipeline all"
