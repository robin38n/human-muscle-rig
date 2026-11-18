import fcntl

import numpy as np
import pytest

from pipeline import parallel


def test_results_keep_their_order_in_workers(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "2")
    assert list(parallel.imap(abs, [-3, 1, -2, 5])) == [3, 1, 2, 5]


def test_one_job_runs_here_after_the_setup(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    calls = []
    assert list(parallel.imap(abs, [-1, -2], calls.append, ("setup",))) == [1, 2]
    assert calls == ["setup"]


def test_default_leaves_half_the_cores_free(monkeypatch):
    monkeypatch.delenv("PIPELINE_JOBS", raising=False)
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 8)
    assert parallel.jobs() == 4


def test_shared_arrays_come_back_read_only():
    a = np.arange(12).reshape(3, 4)
    with parallel.shared(a=a) as folder:
        mapped = parallel.attach(folder)["a"]
        assert np.array_equal(mapped, a) and not mapped.flags.writeable


def test_a_second_run_waits_while_the_first_holds_the_lock(tmp_path):
    path = tmp_path / "pipeline.lock"
    with parallel.one_run_at_a_time(path, "first run"):
        with open(path) as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert path.read_text() == "first run"
    with open(path) as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # free again once the run is over
