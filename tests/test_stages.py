from pipeline import cache, stages


def test_a_stage_is_taken_as_it_is_while_its_inputs_and_its_outputs_are_those_it_stamped(tmp_path, monkeypatch):
    monkeypatch.setattr(stages, "ROOT", tmp_path)
    monkeypatch.setattr(stages, "STAMPS", tmp_path / "stages")
    source, made = tmp_path / "in.txt", tmp_path / "out.txt"
    source.write_text("a")
    made.write_text("made from a")

    def stage():
        return stages.Stage("s", [source, "flag"], lambda: [made])

    assert stage().stored() is None  # never done
    stage().done(lines=["PASS  something"])
    assert stage().stored() == {"lines": ["PASS  something"]}
    made.write_text("changed by hand")
    assert stage().stored() is None  # an output that is not what the stage wrote
    stage().done()
    source.write_text("b")
    assert stage().stored() is None  # an input changed
    stage().done()
    monkeypatch.setattr(cache, "enabled", False)
    assert stage().stored() is None  # --fresh


def test_the_runtime_stage_reads_the_code_that_runs_the_checks_outside_python_and_the_library_the_viewer_bundles(
    monkeypatch, tmp_path
):
    asked = []
    monkeypatch.setattr(stages, "files", lambda *roots: asked.extend(roots) or [])
    monkeypatch.setattr(stages, "built", lambda: [])
    monkeypatch.setattr(stages, "_tool_versions", lambda: [])
    monkeypatch.delenv("VIEWER_LIBRARY", raising=False)
    default = stages.runtime().key
    assert {"pipeline/runtime.py", "tools", "viewer/src", "build/library"} <= set(asked)
    asked.clear()
    elsewhere = f"{tmp_path / 'a'}{stages.os.pathsep}{tmp_path / 'b'}"
    monkeypatch.setenv("VIEWER_LIBRARY", elsewhere)
    assert stages.runtime().key != default
    assert {str(tmp_path / "a"), str(tmp_path / "b")} <= set(asked) and "build/library" not in asked
    monkeypatch.setenv("VIEWER_LIBRARY", "")  # none at all, as the README's pictures ask
    assert stages.runtime().key not in (default,) and stages.library() == []
