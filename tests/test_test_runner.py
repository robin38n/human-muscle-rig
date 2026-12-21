"""`pipeline test` (test_runner.py): every test file in a process of its own, and what they come to together."""

import pytest

from pipeline import test_runner as runner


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
