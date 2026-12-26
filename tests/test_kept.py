"""kept.py: a result is taken as it is while what made it is as it was, on the small repository of test_trace."""

import json
import os
import subprocess
import sys
import textwrap
import time
import zipfile
from dataclasses import dataclass

import numpy as np

from pipeline import kept
from tests.test_trace import edit, repo  # noqa: F401

WORK = """
from . import b, parallel
from .paths import ROOT


def size():
    print("made")
    return b.g(len((ROOT / "rig" / "data.yaml").read_text()))


def _one(x):
    return b.double(x) + len((ROOT / "rig" / "data.yaml").read_text())


def each(todo):
    print(f"measured {len(todo)}")
    return list(parallel.imap(_one, todo))
"""


def take(repo, work, **env):  # noqa: F811
    """`work` in a recording, in a process of its own with two worker processes: (the lines it printed, the record)."""
    (repo / "pipeline" / "measure.py").exists() or (repo / "pipeline" / "measure.py").write_text(WORK)
    script = "import json\nfrom pipeline import trace\nwith trace.recording() as used:\n    used.told = True\n"
    script += textwrap.indent(textwrap.dedent(work), "    ") + "\nprint(json.dumps(used.record()))\n"
    env = {**os.environ, "PIPELINE_JOBS": "2", **env}
    done = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True, env=env)
    assert not done.returncode, done.stderr
    *lines, record = done.stdout.splitlines()
    return lines, json.loads(record)


def test_a_result_stays_while_what_it_read_and_ran_is_as_it_was_and_the_taker_records_it(repo):  # noqa: F811
    work = 'from pipeline import kept, measure\nprint(kept.result("size", measure.size, 1))'
    lines, used = take(repo, work)
    assert lines == ["made", "6"]
    again, taker = take(repo, work)
    assert again == ["6"]
    assert taker["files"] == used["files"] and "rig/data.yaml" in taker["files"]
    assert taker["code"]["pipeline/b.py"] == used["code"]["pipeline/b.py"] and "g" in taker["code"]["pipeline/b.py"]
    edit(repo, "pipeline/b.py", "return x + 1", "return x + 1  # one more")
    assert take(repo, work)[0] == ["6"]
    edit(repo, "pipeline/b.py", "return x + 1", "return 1 + x")
    assert take(repo, work)[0] == ["made", "6"]
    (repo / "rig" / "data.yaml").write_text("x: 10\n")
    assert take(repo, work)[0] == ["made", "7"]
    assert take(repo, work.replace("size, 1", "size, 2"))[0] == ["made", "7"]  # other values given


def test_a_constant_that_a_result_takes_from_another_module_counts(repo):  # noqa: F811
    (repo / "pipeline" / "limits.py").write_text("HIGH = 7\n")
    (repo / "pipeline" / "measure.py").write_text("from . import limits\n\n\ndef high():\n    return limits.HIGH\n")
    work = 'from pipeline import kept, measure\nprint(kept.result("high", measure.high), kept.ran("high"))'
    assert take(repo, work)[0] == ["7 1"] and take(repo, work)[0] == ["7 0"]
    edit(repo, "pipeline/limits.py", "HIGH = 7", "HIGH = 10")  # another size: Python tells its bytecode by that
    assert take(repo, work)[0] == ["10 1"]


def test_values_kept_per_item_count_what_worker_processes_read_and_ran(repo):  # noqa: F811
    work = 'from pipeline import kept, measure\nprint(kept.each("twice", measure.each, {items}))'
    assert take(repo, work.format(items=[1, 2, 3]))[0] == ["measured 3", "[7, 9, 11]"]
    assert take(repo, work.format(items=[3, 1]))[0] == ["[11, 7]"]
    assert take(repo, work.format(items=[1, 2, 3, 4]))[0] == ["measured 1", "[7, 9, 11, 13]"]
    edit(repo, "pipeline/b.py", "return 2 * x", "return x * 2")  # ran in the workers only
    assert take(repo, work.format(items=[1, 2]))[0] == ["measured 2", "[7, 9]"]
    (repo / "rig" / "data.yaml").write_text("x: 10\n")
    assert take(repo, work.format(items=[1, 2]))[0] == ["measured 2", "[8, 10]"]


def test_the_last_ask_tells_how_much_it_made_and_fresh_makes_anew_what_was_kept_before_the_run(repo):  # noqa: F811
    work = 'from pipeline import kept, measure\nkept.result("size", measure.size, 1)\nprint(kept.ran("size"))'
    assert take(repo, work)[0] == ["made", "1"]
    assert take(repo, work)[0] == ["0"]
    each = 'from pipeline import kept, measure\nkept.each("twice", measure.each, {items})\nprint(kept.ran("twice"))'
    assert take(repo, each.format(items=[1, 2]))[0] == ["measured 2", "2"]
    assert take(repo, each.format(items=[1, 2, 3]))[0] == ["measured 1", "1"]
    since = str(time.time_ns())
    assert take(repo, work + "\n" + work, PIPELINE_FRESH=since)[0] == ["made", "1", "0"]  # what it made, it takes
    assert take(repo, work, PIPELINE_FRESH=since)[0] == ["0"]  # in another process of the same run too


@dataclass
class Shape:
    name: str
    points: np.ndarray
    tags: set


def test_key_changes_with_every_kind_of_value(tmp_path):
    path = tmp_path / "a.yaml"
    path.write_text("x: 1")
    shape = Shape("a", np.zeros(3), {"x", "y"})
    base = kept.key(path, np.zeros(3), {"b": [1, 2.0]}, shape)
    assert kept.key(path, np.zeros(3), {"b": [1, 2.0]}, Shape("a", np.zeros(3), {"y", "x"})) == base
    assert kept.key(path, np.zeros(3, np.float32), {"b": [1, 2.0]}, shape) != base
    assert kept.key(path, np.zeros(3), {"b": [1, 2.5]}, shape) != base
    assert kept.key(path, np.zeros(3), {"b": [1, 2.0]}, Shape("a", np.ones(3), {"x", "y"})) != base
    path.write_text("x: 20")  # longer too: written within one tick of the clock, only its size tells it apart
    assert kept.key(path, np.zeros(3), {"b": [1, 2.0]}, shape) != base


def test_values_that_only_read_alike_when_run_together_have_keys_of_their_own():
    assert kept.key(3, 58) != kept.key(35, 8)
    assert kept.key([1.12, 5.5]) != kept.key([1.1, 25.5])
    assert kept.key({"at": [1, 23]}) != kept.key({"at": [12, 3]})


def test_an_npz_of_the_same_arrays_holds_the_same_bytes_whenever_it_is_written(tmp_path):
    from pipeline import geometry

    arrays = {"a|V": np.arange(12.0).reshape(4, 3), "names": np.array(["x", "y"]), "h": 0.002}
    geometry.savez(tmp_path / "one.npz", arrays, compressed=True)
    geometry.savez(tmp_path / "two.npz", dict(arrays), compressed=True)
    assert (tmp_path / "one.npz").read_bytes() == (tmp_path / "two.npz").read_bytes()
    with zipfile.ZipFile(tmp_path / "one.npz") as archive:
        assert {entry.date_time for entry in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
    read = np.load(tmp_path / "one.npz")
    assert set(read.files) == set(arrays) and np.array_equal(read["a|V"], arrays["a|V"]) and read["h"] == 0.002
