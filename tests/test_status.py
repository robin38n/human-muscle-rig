"""`pipeline status`: what it reports as fresh or stale, and the command it names next."""

import subprocess
import sys

from pipeline import kept, runtime, sources, status

KEPT = {name: (1, 0, None) for name in ("geometry", *status.KEPT_BY_ALL[:2])} | {"runtime": (7, 0, None)}
ALL = "uv run python -m pipeline all" + ("" if status.COVERED else " --no-cover")  # as the tests themselves are run


def test_status_collect_reports_body_and_items(monkeypatch):
    monkeypatch.setattr(kept, "overview", lambda: {"geometry": (1, 0, None), "renders": (3, 1, "code changed")})
    info = status.collect()
    assert info["body"] in ("male", "female")
    assert {"sources", "geometry", "renders", *status.KEPT_BY_ALL} <= set(info["items"])
    assert info["items"]["geometry"] == {"status": "fresh", "kept": 1}
    assert info["items"]["renders"] == {"status": "stale", "kept": 3, "reason": "code changed"}
    assert info["items"]["verify"] == {"status": "stale", "reason": "never kept"}
    assert isinstance(info["next"], str) and info["next"]


def test_status_reports_up_to_date_when_every_stage_of_all_stands(monkeypatch):
    monkeypatch.setattr(status, "_sources_status", lambda: {"status": "fresh"})
    monkeypatch.setattr(status, "CARRIED", False)
    monkeypatch.setattr(kept, "overview", lambda: KEPT | {"verify": (1, 0, None)})
    stale = []
    monkeypatch.setattr(runtime, "stale", lambda: stale)
    assert status.collect()["next"] == "up to date"
    stale.append("web-shots")  # by a file it reads, which its record does not hold
    info = status.collect()
    assert info["items"]["runtime"] == {"status": "stale", "kept": 7, "reason": "to run again: web-shots"}
    assert info["next"] == ALL


def test_status_sends_a_stage_that_does_not_stand_or_was_never_kept_to_all(monkeypatch):
    monkeypatch.setattr(status, "_sources_status", lambda: {"status": "fresh"})
    monkeypatch.setattr(status, "CARRIED", False)
    monkeypatch.setattr(runtime, "stale", lambda: [])
    monkeypatch.setattr(kept, "overview", lambda: KEPT | {"verify": (1, 1, "file unreleased/dist/x.glb changed")})
    assert status.collect()["next"] == ALL
    monkeypatch.setattr(kept, "overview", lambda: KEPT)  # only `all` keeps the checks
    assert status.collect()["next"] == ALL


def test_status_loads_none_of_the_code_that_builds():
    """It is asked for before every other command: SciPy and the modules that build took two thirds of its time."""
    ask = "import sys; from pipeline import status; print(*sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", ask], capture_output=True, text=True, check=True, cwd=runtime.ROOT)
    assert not {"scipy", "pipeline.build", "pipeline.metadata", "pipeline.model"} & set(loaded.stdout.split())


def test_the_sources_are_found_where_fetch_keeps_them(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "CACHE", tmp_path)
    (tmp_path / "sources").mkdir()
    for spec in sources.SOURCES.values():
        (tmp_path / "sources" / spec["file"]).write_bytes(b"")
    assert status._sources_status() == {"status": "fresh"}
    (tmp_path / "sources" / sources.SOURCES["bp3d_elements"]["file"]).unlink()
    assert status._sources_status() == {"status": "missing", "reason": "missing bp3d_elements"}
