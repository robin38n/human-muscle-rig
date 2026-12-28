"""`pipeline test` (test_runner.py): every test file in a process of its own, and what they come to together."""

import json

import pytest

from pipeline import report
from pipeline import test_runner as runner


def test_the_files_that_took_longest_come_first_after_those_not_timed_yet(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    for name, size in (("quick", 30), ("slow", 10), ("new", 20), ("newest", 25)):
        (tmp_path / "tests" / f"test_{name}.py").write_text("#" * size)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "TIMES", tmp_path / "test.json")

    def order():
        return [p.stem.removeprefix("test_") for p in runner._every()]

    assert order() == ["quick", "newest", "new", "slow"]  # none timed: by size
    last = [{"step": "test_quick.py", "wall": 1.0}, {"step": "test_slow.py", "wall": 9.0}]
    (tmp_path / "test.json").write_text(json.dumps({"steps": last}))
    assert order() == ["newest", "new", "slow", "quick"]


@pytest.fixture(autouse=True)
def apart(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "FOUND", tmp_path / "found")  # not what the run that runs this test finds
    (tmp_path / "pytest.ini").write_text("[pytest]\n")  # its own root: else that of a checkout beside it, all of /tmp


def test_another_body_has_the_tests_run_that_are_named_after_it(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ITS_OWN", ("-k", "female"))
    his, both, lines = tmp_path / "test_his.py", tmp_path / "test_both.py", []
    his.write_text("def test_it():\n    assert False\n")
    both.write_text(
        "import os, pytest\n@pytest.mark.parametrize('body', ['male', 'female'])\ndef test_it(body):\n"
        "    assert body == 'female' and os.environ['PIPELINE_BODY'] == 'male'\n"
    )
    runner.run([his, both], log=lines.append)
    assert "PASS test_his.py: 1 deselected" in lines[0] + lines[1] and lines[-1].startswith("2 of 2 passed")


def test_a_file_that_fails_in_its_process_fails_the_run_and_says_why(tmp_path):
    good, bad, lines = tmp_path / "test_good.py", tmp_path / "test_bad.py", []
    good.write_text("def test_it():\n    pass\n")
    bad.write_text("def test_it():\n    assert False, 'broken'\n")
    runner.run([good], log=lines.append)
    assert [line.split()[:2] for line in lines[:-1]] == [["PASS", "test_good.py:"]]
    lines.clear()
    with pytest.raises(SystemExit) as stopped:
        runner.run([good, bad], log=lines.append)
    assert stopped.value.code == 1
    assert sorted(line.split()[0] for line in lines[:-1]) == ["FAIL", "PASS"] and lines[-1].startswith("1 of 2 passed")
    assert any("broken" in line for line in lines)
    assert "AssertionError: broken" in report.tests_of(tmp_path / "found")["test_bad.py::test_it"]
