"""Tests of workers.SupervisedPool with real worker processes.

The tasks are the synthetic functions of fakes/worker_tasks.py. No JVM
starts. A crash is a real SIGSEGV of the worker process.
"""
import functools
import multiprocessing
import os
import time

import pytest

import workers
from fakes import worker_tasks


def context():
    if "forkserver" in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context("forkserver")
    return multiprocessing.get_context("spawn")


@pytest.fixture
def make_pool():
    pools = []

    def make(processes=2, **kwargs):
        logs = kwargs.pop("logs", None)
        if logs is not None:
            kwargs["log"] = logs.append
        pool = workers.SupervisedPool(context(), processes, **kwargs)
        pools.append(pool)
        return pool

    yield make
    for pool in pools:
        pool.terminate()
        pool.join()


def failure(item, message):
    return ("failed", item[1], message)


def ok(value):
    return ("ok", value, None)


def test_results_in_the_order_of_the_items(make_pool):
    pool = make_pool(3)
    items = [ok(v) for v in range(12)]
    assert list(pool.imap(worker_tasks.run, items)) == [
        v * 10 for v in range(12)]
    # the pool is used again for the next call
    assert list(pool.imap(worker_tasks.run, items[:2], chunksize=1)) == [
        0, 10]
    assert list(pool.imap(worker_tasks.run, [])) == []


def test_a_crash_is_sent_again_and_gives_the_result(make_pool, tmp_path):
    logs = []
    pool = make_pool(2, on_failure=failure, logs=logs)
    marker = str(tmp_path / "crashed")
    items = [ok(1), ("crash_once", 2, marker), ok(3), ok(4)]
    assert list(pool.imap(worker_tasks.run, items)) == [10, 20, 30, 40]
    assert os.path.exists(marker)
    assert len(logs) == 1
    assert "design 1: the worker stopped (signal SIGSEGV)" in logs[0]
    assert "retry 1 of 2" in logs[0]
    # a new worker replaced the dead one
    assert len(pool._workers) == 2
    assert all(w.process.is_alive() for w in pool._workers)


def test_a_design_that_always_crashes_is_a_failure(make_pool):
    logs = []
    pool = make_pool(2, retries=2, on_failure=failure, logs=logs)
    items = [ok(1), ("crash", 2, None), ok(3), ("exit", 4, None), ok(5)]
    results = list(pool.imap(worker_tasks.run, items))
    assert results[0] == 10 and results[2] == 30 and results[4] == 50
    assert results[1] == ("failed", 2,
                          "the worker stopped (signal SIGSEGV), 3 times")
    assert results[3] == ("failed", 4,
                          "the worker stopped (exit code 3), 3 times")
    # two retries and one failure line for each of the two designs
    assert len(logs) == 6
    assert sum("recorded as a failure" in line for line in logs) == 2


def test_no_retries(make_pool):
    pool = make_pool(1, retries=0, on_failure=failure)
    assert list(pool.imap(worker_tasks.run, [("crash", 7, None), ok(8)])) == [
        ("failed", 7, "the worker stopped (signal SIGSEGV), 1 times"), 80]


def test_without_on_failure_the_crash_raises(make_pool):
    pool = make_pool(1, retries=0, log=lambda message: None)
    with pytest.raises(workers.WorkerError, match="SIGSEGV"):
        list(pool.imap(worker_tasks.run, [("crash", 1, None)]))


def test_a_task_that_takes_too_long_is_stopped(make_pool):
    logs = []
    pool = make_pool(2, retries=1, timeout=1.0, on_failure=failure,
                     logs=logs)
    results = list(pool.imap(worker_tasks.run,
                             [("hang", 1, None), ok(2), ok(3)]))
    assert results[1:] == [20, 30]
    assert results[0] == (
        "failed", 1,
        "the design took more than 1 s and its worker was stopped, 2 times")
    assert len(logs) == 2


def test_an_exception_of_a_task_raises(make_pool):
    pool = make_pool(1)
    with pytest.raises(workers.WorkerError, match="synthetic task error"):
        list(pool.imap(worker_tasks.run, [("raise", 1, None)]))


def test_an_initializer_that_always_fails_raises(make_pool, capfd):
    pool = make_pool(1, initializer=worker_tasks.failing_initializer,
                     log=lambda message: None)
    with pytest.raises(workers.WorkerError,
                       match="3 workers in sequence stopped before"):
        list(pool.imap(worker_tasks.run, [ok(1)]))
    capfd.readouterr()


def test_a_worker_that_is_never_ready_is_stopped(make_pool, capfd):
    logs = []
    pool = make_pool(1, initializer=worker_tasks.hanging_initializer,
                     start_timeout=0.5, logs=logs)
    with pytest.raises(workers.WorkerError,
                       match="not ready after 0.5 s"):
        list(pool.imap(worker_tasks.run, [ok(1)]))
    capfd.readouterr()


def test_only_one_imap_call_at_a_time(make_pool):
    pool = make_pool(2)
    first = pool.imap(worker_tasks.run, [ok(1), ok(2)])
    with pytest.raises(ValueError, match="not finished"):
        pool.imap(worker_tasks.run, [ok(3)])
    assert list(first) == [10, 20]
    # a finished or closed generator frees the pool
    assert list(pool.imap(worker_tasks.run, [ok(3)])) == [30]
    second = pool.imap(worker_tasks.run, [ok(4)])
    second.close()
    assert list(pool.imap(worker_tasks.run, [ok(5)])) == [50]


def test_labels_name_the_designs_in_the_log(make_pool):
    logs = []
    pool = make_pool(1, retries=0, on_failure=failure, logs=logs)
    list(pool.imap(worker_tasks.run, [ok(1), ("crash", 2, None)],
                   labels=["7 (20 satellites)", "3 (9 satellites)"]))
    assert logs == ["design 3 (9 satellites): the worker stopped (signal "
                    "SIGSEGV), 1 times; it is recorded as a failure"]
    with pytest.raises(ValueError, match="one entry"):
        pool.imap(worker_tasks.run, [ok(1)], labels=[])


def test_join_has_one_time_limit_for_all_workers(make_pool):
    pool = make_pool(3, initializer=worker_tasks.hanging_initializer)
    # the workers sleep in the initializer and ignore nothing: join
    # without terminate must kill them all after one shared limit
    started = time.monotonic()
    pool.join(limit=1.0)
    assert time.monotonic() - started < 3.0


def test_initializer_runs_in_each_new_worker(make_pool, tmp_path):
    marker = tmp_path / "workers"
    # a partial can be pickled, so the forkserver worker gets the path
    initializer = functools.partial(worker_tasks.marker_initializer,
                                    str(marker))
    pool = make_pool(2, initializer=initializer,
                     maxtasksperchild=2)
    pids = list(pool.imap(worker_tasks.run, [("pid", 0, None)] * 6))
    started = marker.read_text().split()
    # each worker did 2 tasks at most, so 3 or more workers did the 6
    assert len(set(pids)) >= 3
    for pid in set(pids):
        assert pids.count(pid) <= 2
        assert str(pid) in started


def test_a_result_of_a_closed_call_is_not_used(make_pool):
    pool = make_pool(2)
    first = pool.imap(worker_tasks.run, [ok(1), ok(2), ok(3), ok(4)])
    assert next(first) == 10
    first.close()
    assert list(pool.imap(worker_tasks.run, [ok(5), ok(6)])) == [50, 60]


def test_terminate_stops_the_workers(make_pool):
    pool = make_pool(2)
    assert list(pool.imap(worker_tasks.run, [ok(1)])) == [10]
    processes = [w.process for w in pool._workers]
    pool.terminate()
    pool.join()
    assert not any(p.is_alive() for p in processes)
    with pytest.raises(ValueError, match="closed"):
        list(pool.imap(worker_tasks.run, [ok(1)]))


def test_describe_exit():
    assert workers.describe_exit(-11) == "signal SIGSEGV"
    assert workers.describe_exit(3) == "exit code 3"
    assert workers.describe_exit(None) == "no exit code"
    assert workers.describe_exit(-200) == "signal 200"
