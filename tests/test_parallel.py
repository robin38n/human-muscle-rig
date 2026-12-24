import threading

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


def test_reusable_pool_runs_setup_once_across_phases(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    calls = []
    with parallel.Pool(calls.append, ("setup",)) as pool:
        assert list(pool.imap(abs, [-1, -2])) == [1, 2]
        assert list(pool.imap(abs, [-3, -4])) == [3, 4]
    assert calls == ["setup"]


def test_tmap_preserves_order(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "2")
    assert parallel.tmap(lambda x: x * x, [3, 1, 4, 2]) == [9, 1, 16, 4]


def test_work_that_threads_share_starts_no_threads_of_its_own(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "2")

    def who(_=None):
        return threading.get_ident()

    assert who() not in parallel.tmap(who, range(4))
    assert parallel.tmap(lambda _: set(parallel.tmap(who, range(4))) == {who()}, range(4)) == 4 * [True]


def test_runs_cut_a_count_into_parts_in_order():
    assert parallel.runs(7, 3) == [slice(0, 3), slice(3, 6), slice(6, 7)] and parallel.runs(0, 3) == []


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
        with open(path, "a+") as other, pytest.raises(BlockingIOError):
            parallel._try_lock(other)
        if parallel.sys.platform != "win32":
            assert path.read_text() == "first run"
    with open(path, "a+") as other:
        parallel._try_lock(other)  # free again once the run is over
        parallel._unlock(other)
    assert path.read_text() == "first run"
