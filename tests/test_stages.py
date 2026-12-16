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
