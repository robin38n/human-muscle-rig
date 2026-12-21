"""`pipeline test` (test_runner.py): the test files over several workers, and what they come to together."""

import pytest

from pipeline import test_runner as runner


def test_a_file_that_fails_in_one_worker_fails_the_run(tmp_path):
    good, bad, lines = tmp_path / "test_good.py", tmp_path / "test_bad.py", []
    good.write_text("def test_it():\n    pass\n")
    bad.write_text("def test_it():\n    assert False, 'broken'\n")
    assert runner.run([good], jobs=2, log=lines.append) == 0
    lines.clear()
    with pytest.raises(SystemExit) as stopped:
        runner.run([good, bad], jobs=2, log=lines.append)
    assert stopped.value.code == 1
    assert sorted(line.split()[0] for line in lines if " worker " in line) == ["FAIL", "PASS"]
    assert any("broken" in line for line in lines)
