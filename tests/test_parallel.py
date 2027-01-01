import multiprocessing
import subprocess
import sys
import threading

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pipeline import parallel
from pipeline.paths import ROOT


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


def test_a_search_takes_the_threads_it_may_and_finds_the_same_with_any_number(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "3")
    assert parallel.cores() == 3 and parallel.tmap(lambda _: parallel.cores(), range(4)) == 4 * [1]
    monkeypatch.setenv("PIPELINE_JOBS", "1")
    assert parallel.cores() == 1
    rng = np.random.default_rng(0)
    points, asked = (rng.integers(0, 20, (n, 3)).astype(float) for n in (4000, 9000))
    one, *others = (cKDTree(points).query(asked, k=8, workers=n) for n in (1, 3, -1))
    assert all(np.array_equal(a, b) for other in others for a, b in zip(one, other))


def test_no_search_takes_every_core_whatever_the_jobs():
    for path in (ROOT / "pipeline").rglob("*.py"):
        assert "workers=-1" not in path.read_text(encoding="utf-8"), path.name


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
        parallel._try_lock(other)
        parallel._unlock(other)
    assert path.read_text() == "first run"


def test_pooled_steps_share_their_threads_and_leave_none_behind(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "3")
    who = lambda _: threading.get_ident()  # noqa: E731
    with parallel.pooled():
        seen = {t for _ in range(20) for t in parallel.tmap(who, range(6))}
        assert len(seen) <= 3 and threading.get_ident() not in seen
        with parallel.pooled():
            assert set(parallel.tmap(who, range(6))) <= {t.ident for t in threading.enumerate()}
        assert parallel.tmap(lambda x: x * x, [3, 1, 2]) == [9, 1, 4]
    assert not seen & {t.ident for t in threading.enumerate()}


def start_method(_):
    return multiprocessing.get_start_method()


def test_workers_start_fresh_a_fork_of_blender_or_accelerate_is_unsafe(monkeypatch):
    monkeypatch.setenv("PIPELINE_JOBS", "2")
    assert list(parallel.imap(start_method, [1, 2])) == ["spawn", "spawn"]


def test_workers_end_with_the_process_that_began_them_however_it_ends():
    begun = "import os; from pipeline import parallel; print(parallel.Pool().call(abs, -3), flush=True); os._exit(0)"
    ended = subprocess.run([sys.executable, "-c", begun], cwd=ROOT, stdout=subprocess.PIPE, text=True, timeout=60)
    assert ended.stdout == "3\n"


def test_a_block_is_at_most_a_megabyte_of_doubles_windows_maps_larger_arrays_anew():
    assert parallel.BLOCK * np.float64().itemsize <= 1_000_000
