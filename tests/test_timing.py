import json

from pipeline import timing


def test_steps_are_listed_in_the_order_they_started_and_written(tmp_path):
    timing.rows.clear()
    with timing.step("outer"):
        assert timing.timed("inner", sum, range(1000)) == 499500
    assert [line.split()[0] for line in timing.table()[1:]] == ["outer", "inner"]
    total = timing.write(tmp_path / "timing.json")
    steps = json.loads((tmp_path / "timing.json").read_text())["steps"]
    assert [s["step"] for s in steps] == ["outer", "inner"]
    assert steps[0]["wall"] >= steps[1]["wall"] >= 0 and total["cpu"] > 0 and total["peak_mb"] > 0
    timing.rows.clear()
