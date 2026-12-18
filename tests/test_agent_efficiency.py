"""Tests for agent-efficiency caches, AST code keys, incremental per-frame/per-check reuse and status."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import (
    build,
    cache,
    carry,
    limits,
    pose,
    rays,
    runtime,
    stages,
    status,
    stretch,
    trace,
    verify,
)
from pipeline.checks import holds, lengths
from tests.shapes import armed_model, armed_skeleton, tiny_model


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

    build._cached_file("item.bin", "k1", write_v1, folder=artifacts, out=dist)
    assert calls == ["v1"] and (dist / "item.bin").read_bytes() == b"payload-1"
    mtime1 = (dist / "item.bin").stat().st_mtime_ns

    # Second call hits cache and leaves the identical file in dist/ untouched
    time.sleep(0.02)
    build._cached_file("item.bin", "k1", write_v1, folder=artifacts, out=dist)
    assert calls == ["v1"] and (dist / "item.bin").stat().st_mtime_ns == mtime1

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


def test_per_example_grip_populates_per_example_bucket():
    m = tiny_model()
    per_g = {}
    worst_g, judged_g = holds.grip(m, {}, {}, [], [], per_example=per_g)
    assert judged_g == 0 and per_g == {}
    assert set(worst_g) == set(holds.GRIP_LIMITS)


def test_a_check_of_the_models_runs_again_after_any_change_to_what_it_reads(monkeypatch, tmp_path):
    m = tiny_model()
    m.skeleton.config = {"drivers": {"shoulder_rhythm": {"share": 0.36}}}
    rel = build.Release(m, m, m, [], {})
    rig, cat = tmp_path / "rig", tmp_path / "catalog"
    for folder in (rig, cat, tmp_path / "dist"):
        folder.mkdir()
    (rig / "limits.yaml").write_text("limits: {}\n", encoding="utf-8")
    (cat / "structures.yaml").write_text("structures: []\n", encoding="utf-8")
    for name, value in (("RIG", rig), ("CATALOG", cat), ("DIST", tmp_path / "dist"), ("BUILD", tmp_path / "build")):
        monkeypatch.setattr(verify, name, value)
    monkeypatch.setattr(pose.Motion, "of", classmethod(lambda *_: SimpleNamespace(poses={}, clips={})))
    monkeypatch.setattr(verify, "Limbs", lambda *_: None)
    ran = []
    monkeypatch.setattr(verify, "check_limits", lambda *_, **__: ran.append(1) or (True, "ok"))

    def checked():
        verify.run(release=rel, log=lambda *_: None, only="limits hold")
        return len(ran)

    assert checked() == 2  # the full and the lighter model
    assert checked() == 2  # nothing changed: both kept
    m.skeleton.config["drivers"]["shoulder_rhythm"]["share"] = 0.5  # rig/joints.yaml, as the models hold it
    assert checked() == 4
    (rig / "limits.yaml").write_text("limits: {arm: {}}\n", encoding="utf-8")
    assert checked() == 6
    (cat / "structures.yaml").write_text("structures: [a]\n", encoding="utf-8")
    assert checked() == 8


def test_a_listing_of_the_checks_reads_what_the_build_left_and_never_builds(monkeypatch, tmp_path):
    monkeypatch.setattr(verify, "BUILD", tmp_path / "build")
    monkeypatch.setattr(stages, "build", lambda: SimpleNamespace(stale=lambda: "code pipeline/skin.py changed"))
    monkeypatch.setattr(build, "models", lambda *_: pytest.fail("the listing built the models"))
    listed = verify.run(log=lambda *_: None, only="limits hold", list_checks=True)
    assert listed == [{"name": name, "status": "stale"} for name in ("limits hold", "limits hold, lite")]


def test_verify_include_runtime_and_needs_runtime():
    m = tiny_model()
    rel = SimpleNamespace(rigged=m, full=m, lite=m, clips=[], patches={})
    all_names = [c["name"] for c in verify.run(release=rel, log=lambda *_: None, list_checks=True)]
    no_rt = [c["name"] for c in verify.run(release=rel, log=lambda *_: None, list_checks=True, include_runtime=False)]
    assert tuple(n for n in all_names if n not in no_rt) == verify.RUNTIME_CHECKS
    assert verify.needs_runtime("balance") is False
    assert verify.needs_runtime("highlights") is True
    assert verify.needs_runtime("highlights", include_runtime=False) is False


def test_runtime_rk_files_outputs_and_thread_aside_isolation(monkeypatch, tmp_path):
    dist, bld = tmp_path / "dist", tmp_path / "build"
    (bld / "verify").mkdir(parents=True)
    dist.mkdir()
    meta = {
        "files": {"motion": "m.motion.json", "ports": "m.ports.json"},
        "clips": [{"name": "c1", "usdFile": "m.clip.c1.usdz", "dataFile": "m.clip.c1.bin"}],
        "setups": {"bar": {"files": {"glb": "m.setup.bar.glb", "usdz": "m.setup.bar.usdz"}}},
    }
    (dist / f"{runtime.NAME}.json").write_text(json.dumps(meta), encoding="utf-8")
    for fname in ("m.motion.json", "m.ports.json", "m.clip.c1.usdz", "m.clip.c1.bin", "m.setup.bar.usdz"):
        (dist / fname).write_bytes(b"x")
    (bld / "verify" / "shots.json").write_text(
        json.dumps({"shots": [{"name": "front"}], "lite": [{"name": "front_lite"}]}), encoding="utf-8"
    )
    monkeypatch.setattr(runtime, "DIST", dist)
    monkeypatch.setattr(runtime, "BUILD", bld)

    rk_names = {p.name for p in runtime._rk_release_files()}
    assert rk_names == {"m.motion.json", "m.ports.json", "m.clip.c1.usdz", "m.clip.c1.bin", "m.setup.bar.usdz"}
    rk_out = bld / "verify" / "realitykit"
    rk_out.mkdir()
    rk_json = rk_out / "rkcheck.json"
    rk_json.write_text('{"ok": true}\n', encoding="utf-8")
    pngs = runtime._shot_pngs(rk_out, ("shots",))
    assert [p.name for p in pngs] == ["front.png"]
    runtime._subtask_save("realitykit", "k1", "ok")
    assert runtime._subtask_hit("realitykit", "k1", [rk_json, *pngs], rk_json) is None  # missing PNG
    pngs[0].write_bytes(b"png")
    assert runtime._subtask_hit("realitykit", "k1", [rk_json, *pngs], rk_json) == "ok"

    # Worker threads inside _run_subtasks must stay hidden from an outer trace.recording() when called inside aside()
    monkeypatch.setattr(runtime, "_run", lambda cmd, log, env=None: (True, f"ok {cmd[0]}"))
    with trace.recording() as used:
        used.told = True  # ignore modules imported before the recording opened
        with trace.aside():
            ok = runtime._run_subtasks(
                [("t1", ["cmd1"], "k1", [rk_json], None), ("t2", ["cmd2"], "k2", [rk_json], None)],
                log=lambda *_: None,
                max_workers=2,
            )
    assert ok
    rec = used.record()
    assert "pipeline/runtime.py" not in rec["code"]
    assert not used.wrote and not rec["ran"]


def test_limits_load_invalidates_on_fast_same_size_rewrite(tmp_path):
    sk = armed_skeleton()
    path = tmp_path / "limits.yaml"
    for _ in range(20):
        path.write_text("limits:\n  arm:\n    flexion: {limit: [-60, 180], easy: [-40, 150]}\n", encoding="utf-8")
        assert limits.load(sk, path)["arm_r"]["flexion"]["easy"] == [-40, 150]
        path.write_text("limits:\n  arm:\n    flexion: {limit: [-60, 180], easy: [-70, 150]}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="limit <= easy"):
            limits.load(sk, path)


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


def test_carry_base_key_tracks_balance_yaml(monkeypatch, tmp_path):
    rig = tmp_path / "rig"
    rig.mkdir()
    for name in ("anchors.yaml", "limits.yaml", "balance.yaml"):
        (rig / name).write_text("v: 1\n", encoding="utf-8")
    monkeypatch.setattr(carry, "RIG", rig)
    monkeypatch.setattr(carry, "build_of", lambda b: tmp_path / f"b_{b}")
    k1 = carry._carry_base_key(1.65, False)
    (rig / "balance.yaml").write_text("v: 2\n", encoding="utf-8")
    k2 = carry._carry_base_key(1.65, False)
    assert k1 != k2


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


def test_the_code_a_store_is_kept_by_is_what_made_it_and_who_takes_the_store_counts_it_as_run():
    with trace.recording() as outer:
        outer.told = True  # leave out what this process imported before
        with trace.recording() as work:
            carry._alike({"a": {"thigh": {"flexion": 30}}})
        made = trace.code_of(work)
    assert {"_alike", trace.TOP} <= set(made["code"]["pipeline/carry.py"]) and not trace.changed(made)
    assert "_alike" in outer.record()["code"]["pipeline/carry.py"]  # the work around it is told

    with trace.recording() as taker:
        taker.told = True
        trace.ran(made["code"])
    assert "_alike" in taker.record()["code"]["pipeline/carry.py"]


def test_the_carried_groups_are_kept_while_the_code_that_worked_them_out_is(tmp_path):
    store = tmp_path / "carry-groups"
    store.mkdir()
    with trace.recording() as work:
        carry._alike({})
    made = trace.code_of(work)
    (store / "code.json").write_text(json.dumps(made), encoding="utf-8")
    (store / "group.json").write_text("{}", encoding="utf-8")
    assert carry._kept(store) == made

    made["code"]["pipeline/carry.py"]["_alike"] = "0" * 16  # the code changed since
    (store / "code.json").write_text(json.dumps(made), encoding="utf-8")
    assert carry._kept(store) is None and not store.exists()


def test_the_viewer_checks_kept_one_by_one_take_every_bodys_library_in(monkeypatch, tmp_path):
    library = tmp_path / "library"
    library.mkdir()
    (library / "a.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("VIEWER_LIBRARY", str(library))
    monkeypatch.setattr(runtime, "_node_version", lambda: "v0")
    keys = []
    monkeypatch.setattr(runtime, "_run_subtasks", lambda tasks, *_, **__: keys.append([t[2] for t in tasks]))
    runtime.web(log=lambda *_: None)
    (library / "a.json").write_text('{"poses": {}}', encoding="utf-8")
    runtime.web(log=lambda *_: None)
    assert len(keys[0]) == 5 and not set(keys[0]) & set(keys[1])  # the shots and the four skin checks
