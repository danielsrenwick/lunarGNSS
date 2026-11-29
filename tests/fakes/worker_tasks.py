"""Synthetic task functions for tests/test_workers.py (no JVM).

They run in real worker processes, so they are module-level functions that
the forkserver and spawn start methods can import. Each item is a tuple
(kind, value, path); path is a marker file for the tasks that must remember
an earlier try in another process.
"""
import os
import signal
import time


def run(item):
    kind, value, path = item
    if kind == "ok":
        return value * 10
    if kind == "pid":
        return os.getpid()
    if kind == "crash":
        os.kill(os.getpid(), signal.SIGSEGV)
    if kind == "crash_once":
        if not os.path.exists(path):
            with open(path, "w") as handle:
                handle.write("crashed")
            os.kill(os.getpid(), signal.SIGSEGV)
        return value * 10
    if kind == "exit":
        os._exit(3)
    if kind == "hang":
        time.sleep(600)
    if kind == "raise":
        raise ValueError("synthetic task error")
    raise AssertionError("unknown kind %r" % (kind,))


def hanging_initializer():
    time.sleep(600)


def failing_initializer():
    raise RuntimeError("synthetic initializer failure")


def marker_initializer(path):
    """Appends the pid of the new worker to the file at path."""
    with open(path, "a") as handle:
        handle.write("%d\n" % os.getpid())
