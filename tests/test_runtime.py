"""The checks outside Python (runtime.py): what keeps each of them, and the files they read."""

import json
import os
import re
import sys
from types import SimpleNamespace

from pipeline import kept, runtime, trace, verify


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
    monkeypatch.setattr(kept, "build_of", lambda body: bld)
    ran = []
    monkeypatch.setattr(runtime, "_run", lambda cmd, log: ran.append(cmd[0]) or (True, f"ok {cmd[0]}"))
    task = ("realitykit", ["rk"], (dist / "m.motion.json",), [rk_json, *pngs])
    pngs[0].write_bytes(b"png")
    lines = []
    assert runtime._run_subtasks([task], lines.append) and runtime._run_subtasks([task], lines.append)
    assert ran == ["rk"] and lines == ["ok rk [cached]"]
    pngs[0].unlink()  # a file it wrote is gone: made anew
    assert runtime._run_subtasks([task], lines.append) and ran == ["rk", "rk"]

    # Worker threads inside _run_subtasks must stay hidden from an outer trace.recording() when called inside aside()
    with trace.recording() as used:
        used.told = True  # ignore modules imported before the recording opened
        with trace.aside():
            ok = runtime._run_subtasks(
                [("t1", ["cmd1"], ("k1",), [rk_json]), ("t2", ["cmd2"], ("k2",), [rk_json])],
                log=lambda *_: None,
                max_workers=2,
            )
    assert ok
    rec = used.record()
    assert not {"_run_subtasks", "_run"} & rec["code"]["pipeline/runtime.py"].keys()
    assert not used.wrote and not rec["ran"]


def test_where_realitykit_is_denied_none_of_it_runs_and_an_older_report_counts_for_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    (tmp_path / "verify" / "realitykit").mkdir(parents=True)
    (tmp_path / "verify" / "realitykit" / "rkcheck.json").write_text('{"ok": true, "checks": []}', encoding="utf-8")
    monkeypatch.setattr(verify, "BUILD", tmp_path)
    check = next(c for c in verify.RUN if not isinstance(c, str) and c.name == "RealityKit")
    given = []
    for denied, ok in (("", True), ("0", None)):
        monkeypatch.setenv("PIPELINE_REALITYKIT", denied)
        source = SimpleNamespace(lacking=lambda names: [], realitykit=runtime.has_realitykit(), ran=True)
        assert check.check(source, {})[0] is ok
        given.append(check.given(source))
    assert given[0] != given[1]  # nor is it kept as passed
    lines = []
    assert not runtime._realitykit() and runtime.realitykit(lines.append) is None and "skip" in lines[0]


def test_a_tool_that_fails_is_logged_with_all_it_printed(tmp_path):
    tool, lines = tmp_path / "tool.py", []
    tool.write_text("print('the page threw')\nprint('Node.js v0')\nraise SystemExit(1)\n")
    passed, line = runtime._run([sys.executable, tool], lines.append)
    assert not passed and line.startswith("FAIL") and line.endswith(": Node.js v0")
    assert lines == [f"{line}\nthe page threw\nNode.js v0"]


def test_a_library_the_viewer_bundles_takes_no_part_in_its_shots_and_skin_checks(monkeypatch, tmp_path):
    monkeypatch.setenv("VIEWER_LIBRARY", str(tmp_path))
    monkeypatch.setattr(runtime, "node_version", lambda: "v0")
    keys = []
    monkeypatch.setattr(runtime, "_run_subtasks", lambda tasks, *_, **__: keys.append([kept.key(*t[2]) for t in tasks]))
    runtime.web(log=lambda *_: None)
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    runtime.web(log=lambda *_: None)
    assert len(keys[0]) == 8 and keys[0] == keys[1]


def test_the_skin_checks_are_kept_by_all_they_run_of_the_viewer():
    """Node runs model.ts and what that imports but for types: a file that ENGINE does not name could change and leave
    the checks standing."""
    runs, new = set(), {"./model"}
    while new:
        runs |= new
        sources = [(runtime.ROOT / f"viewer/src/engine/{name}.ts").read_text(encoding="utf-8") for name in new]
        named = {n for s in sources for n in re.findall(r'^(?:im|ex)port (?!type )[^;]*?"(\.[^"]+)"', s, re.MULTILINE)}
        new = named - runs
    engine = [f for f in runtime.ENGINE if f.startswith("viewer/src/")]
    assert sorted(engine) == sorted(f"viewer/src/engine/{name[2:]}.ts" for name in runs)


def test_the_realitykit_checker_is_built_anew_when_its_build_script_is_newer(monkeypatch, tmp_path):
    folder = tmp_path / "tools" / "rkcheck"
    (folder / "Sources").mkdir(parents=True)
    for name, when in (("Sources/Main.swift", 1), ("rkcheck", 2), ("build.sh", 3)):
        (folder / name).write_text("")
        os.utime(folder / name, (when, when))
    for name, value in (("ROOT", tmp_path), ("DIST", tmp_path / "dist"), ("BUILD", tmp_path / "build")):
        monkeypatch.setattr(runtime, name, value)
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.delenv("PIPELINE_REALITYKIT", raising=False)
    built = []
    monkeypatch.setattr(runtime.subprocess, "run", lambda command, **_: built.append(command))
    monkeypatch.setattr(runtime, "_run_subtasks", lambda tasks, log, **options: options["prepare"]())
    runtime.realitykit(log=lambda *_: None)
    assert built == [[str(folder / "build.sh")]]
    os.utime(folder / "build.sh", (1, 1))  # older than the binary again: nothing to build
    runtime.realitykit(log=lambda *_: None)
    assert built == [[str(folder / "build.sh")]]


def test_the_viewer_checks_take_neither_the_viewers_unit_tests_nor_another_command_as_the_same(monkeypatch):
    root = runtime.ROOT
    listed = {"viewer/src": [root / "viewer/src/a.ts", root / "viewer/src/a.test.ts"]}
    monkeypatch.setattr(runtime.stages, "files", lambda *roots: [p for r in roots for p in listed.get(r, [])])
    assert runtime.viewer() == [root / "viewer/src/a.ts"]
    one, other = (runtime._task("t", ["node", "x.mjs", flag], (), []) for flag in ("--lite", "--meshopt"))
    assert kept.key(*one[2]) != kept.key(*other[2])
    shots = runtime._task("t", ["node", "x.mjs", "--out", root / "build" / "renders" / "web"], (), [])
    assert shots[2][0] == ["node", "x.mjs", "--out", "build/renders/web"]  # alike in every checkout
