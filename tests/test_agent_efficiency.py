"""Tests for agent-efficiency caches, AST code keys, incremental per-frame/per-check reuse, status and test runner."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import build, cache, pose, rays, status, stretch, test_runner, trace, verify
from pipeline.checks import holds, lengths
from tests.shapes import armed_model, tiny_model


def test_code_key_ignores_comments_and_formatting_and_does_not_poison_recording(tmp_path, monkeypatch):
    pkg = tmp_path / "pipeline"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "uv.lock").write_text('version = 1\nrequires-python = "==3.13.*"\n', encoding="utf-8")
    mod = pkg / "sample.py"
    mod.write_text('"""doc"""\n\ndef add(a, b):\n    return a + b\n', encoding="utf-8")
    monkeypatch.setattr(cache, "PACKAGE", pkg)
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    monkeypatch.setattr(trace, "ROOT", tmp_path)
    monkeypatch.setattr(trace, "PACKAGE", pkg)
    monkeypatch.setattr(trace, "_parsed", {})

    with trace.recording() as used:
        k1 = cache.code_key("sample")
    rec = used.record()
    assert "pipeline/sample.py" not in rec["code"]

    # Comments, docstrings and blank lines leave the AST-normalized code key identical
    mod.write_text('"""updated doc"""\n# comment\n\ndef add(a, b):  # inline\n    return a + b\n', encoding="utf-8")
    k2 = cache.code_key("sample")
    assert k2 == k1

    # A real logic change changes the key
    mod.write_text('"""updated doc"""\n\ndef add(a, b):\n    return a - b\n', encoding="utf-8")
    k3 = cache.code_key("sample")
    assert k3 != k1


def test_rays_measured_caches_incrementally_per_posture(monkeypatch, tmp_path):
    m = armed_model()
    sk = m.skeleton

    def reach(degrees):
        q = np.tile(pose.IDENTITY, (len(sk.names), 1))
        q[sk.index("arm_r")] = pose.quat((1, 0, 0), degrees)
        return q

    measured, real_measure = [], rays._measure
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    monkeypatch.setattr(rays, "_measure", lambda item: measured.append(1) or real_measure(item))
    monkeypatch.setattr(rays, "BUILD", tmp_path)

    frames_a = {"rest": reach(0), "mid": reach(45)}
    rays.measured({"full": m, "lite": m}, frames_a, log=lambda *_: None)
    assert len(measured) == 4  # 2 models x 2 unique postures

    # Adding one new posture only raycasts the 1 new posture (2 models x 1), reusing the 4 cached ones
    frames_b = {**frames_a, "high": reach(75)}
    counts, _, _ = rays.measured({"full": m, "lite": m}, frames_b, log=lambda *_: None)
    assert len(measured) == 6
    assert set(counts["full"]) == {"rest", "mid", "high"}

    # Full cache hit measures 0 new postures
    rays.measured({"full": m, "lite": m}, frames_b, log=lambda *_: None)
    assert len(measured) == 6

    # --fresh bypasses the cache
    monkeypatch.setattr(cache, "enabled", False)
    rays.measured({"full": m, "lite": m}, frames_a, log=lambda *_: None)
    assert len(measured) == 10


def test_stretch_ratios_caches_incrementally_per_frame(monkeypatch, tmp_path):
    from tests.test_verify import bent, bent_path

    sk, points = bent_path()
    paths = {"m": points}
    computed = []
    real_ratios = lengths._stretch_ratios
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    monkeypatch.setattr(lengths, "BUILD", tmp_path)
    monkeypatch.setattr(lengths, "_stretch_ratios", lambda qs: computed.append(len(qs)) or real_ratios(qs))

    series_a = {"clip": np.array([bent(0), bent(30), bent(60)])}
    r1 = lengths.stretch_ratios(sk, paths, series_a, log=lambda *_: None)
    assert sum(computed) == 3

    # Adding 1 new frame only computes that 1 new frame
    series_b = {"clip": np.array([bent(0), bent(30), bent(60), bent(90)])}
    r2 = lengths.stretch_ratios(sk, paths, series_b, log=lambda *_: None)
    assert sum(computed) == 4
    assert np.allclose(r2["clip"][:3], r1["clip"])

    # Repeated call hits cache completely
    r3 = lengths.stretch_ratios(sk, paths, series_b, log=lambda *_: None)
    assert sum(computed) == 4
    assert np.allclose(r3["clip"], r2["clip"])


def test_cached_attachments_reuses_result_and_invalidates_on_change(monkeypatch, tmp_path):
    m = tiny_model()
    calls = []
    monkeypatch.setattr(stretch, "attachments", lambda mod: calls.append(1) or {"m": []})
    store = tmp_path / "attachments.pkl"

    first = stretch.cached_attachments(m, path=store)
    assert len(calls) == 1 and store.exists() and first == {"m": []}

    second = stretch.cached_attachments(m, path=store)
    assert len(calls) == 1 and second == first

    # Mutating geometry invalidates
    m.layers["muscles"].V = m.layers["muscles"].V + np.float32(0.01)
    stretch.cached_attachments(m, path=store)
    assert len(calls) == 2

    # --fresh recomputes
    monkeypatch.setattr(cache, "enabled", False)
    stretch.cached_attachments(m, path=store)
    assert len(calls) == 3


def test_build_artifact_cache_and_atomic_dist_sync(tmp_path):
    artifacts = tmp_path / "artifacts"
    dist = tmp_path / "dist"
    calls = []

    def write_v1(dst):
        calls.append("v1")
        dst.write_bytes(b"payload-1")

    f1, hit1 = build._cached_file("item.bin", "k1", write_v1, folder=artifacts)
    assert not hit1 and calls == ["v1"]
    build._install(f1, dist / "item.bin")
    mtime1 = (dist / "item.bin").stat().st_mtime_ns

    # Second call hits cache and _install leaves identical target untouched
    time.sleep(0.02)
    f2, hit2 = build._cached_file("item.bin", "k1", write_v1, folder=artifacts)
    assert hit2 and calls == ["v1"]
    build._install(f2, dist / "item.bin")
    assert (dist / "item.bin").stat().st_mtime_ns == mtime1

    # Obsolete file in dist/ is pruned by _sync_dist while expected files stay
    (dist / "old.bin").write_bytes(b"obsolete")
    build._sync_dist(dist, {"item.bin"})
    assert (dist / "item.bin").exists() and not (dist / "old.bin").exists()


def test_verify_only_list_and_per_check_cache(monkeypatch, tmp_path):
    m = tiny_model()
    rel = SimpleNamespace(rigged=m, full=m, lite=m, clips=[], patches={})
    monkeypatch.setattr(verify, "BUILD", tmp_path / "build")
    monkeypatch.setattr(verify, "DIST", tmp_path / "dist")
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / f"{verify.NAME}.json").write_text('{"patches": [], "setups": {}}\n', encoding="utf-8")

    calls = []

    def fake_closed(mod):
        calls.append(1)
        return True, "ok closed"

    monkeypatch.setattr(verify, "check_closed", fake_closed)

    # --list reports stale before running
    listed = verify.run(release=rel, log=lambda *_: None, only="closed 2-manifold", list_checks=True)
    assert listed == [{"name": "closed 2-manifold, lite", "status": "stale"}]
    assert calls == []

    # First run executes the check and caches it (and does not write report.json when filtered by --only)
    logs = []
    res1 = verify.run(release=rel, log=logs.append, only="closed 2-manifold")
    assert len(calls) == 1 and res1 == [{"name": "closed 2-manifold, lite", "ok": True, "detail": "ok closed"}]
    assert not (tmp_path / "build" / "verify" / "report.json").exists()

    # --list now reports cached
    listed2 = verify.run(release=rel, log=lambda *_: None, only="closed 2-manifold", list_checks=True)
    assert listed2 == [{"name": "closed 2-manifold, lite", "status": "cached"}]

    # Second run reuses cached result without executing check_closed again
    logs2 = []
    res2 = verify.run(release=rel, log=logs2.append, only="closed 2-manifold")
    assert len(calls) == 1 and res2 == res1
    assert any("[cached]" in line for line in logs2)

    # Non-matching --only filter raises cleanly
    with pytest.raises(SystemExit, match="no verification checks match"):
        verify.run(release=rel, log=lambda *_: None, only="nonexistent_check_xyz")


def test_status_collect_reports_body_and_items():
    info = status.collect()
    assert info["body"] in ("male", "female")
    assert {"sources", "geometry", "model", "lite", "patched", "build", "verify"} <= set(info["items"])
    assert isinstance(info["next"], str) and info["next"]


def test_affected_tests_maps_pipeline_and_docs_changes():
    assert test_runner.affected_tests([]) == []
    doc_tests = [p.name for p in test_runner.affected_tests(["README.md"])]
    assert "test_docs_refs.py" in doc_tests and "test_docs_overview.py" in doc_tests
    compact_tests = [p.name for p in test_runner.affected_tests(["pipeline/compact.py"])]
    assert "test_compact.py" in compact_tests and "test_cache.py" in compact_tests
    assert "test_shade.py" not in compact_tests and "test_timing.py" not in compact_tests


def test_per_example_grip_populates_per_example_bucket():
    m = tiny_model()
    per_g = {}
    worst_g, judged_g = holds.grip(m, {}, {}, [], [], per_example=per_g)
    assert judged_g == 0 and per_g == {}
    assert set(worst_g) == set(holds.GRIP_LIMITS)
