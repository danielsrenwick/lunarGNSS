# A pool of worker processes that survives the crash of a worker.
#
# Each worker of the run starts its own JVM, and the JVM can stop with a
# SIGSEGV in native code (a fault of JPype, see the hs_err_pid*.log files).
# multiprocessing.Pool then starts a new worker, but it does not send the
# lost task again, so Pool.imap waits for its result for ever and the run
# hangs. SupervisedPool gives each worker its own pipe, so it knows which
# task each worker has:
#
# - if a worker stops (or a task takes more than `timeout` seconds, then the
#   worker is killed), a new worker is started and the task is sent again,
#   at the front of the queue. The simulation is deterministic, so a task
#   that is sent again gives the same result
# - a task whose worker stopped more than `retries` times gets the result
#   on_failure(item, message), and the other tasks continue
# - if `start_failures` workers in sequence stop before they are ready
#   (for example the initializer fails), WorkerError is raised: then each
#   new worker would fail too
#
# Only the standard library is used. The methods that main.py used on
# multiprocessing.Pool are kept: imap(func, items, chunksize=1),
# terminate() and join().
import collections
import signal
import sys
import time
import traceback
import weakref
from multiprocessing.connection import wait


class WorkerError(RuntimeError):
    """The workers cannot start, or a task raised an exception."""


# the loop of each worker process: runs the initializer, tells the pool
# that it is ready, then runs one task for each message until the pipe is
# closed or the message is None. An exception of a task is sent back as
# its traceback (main.analyses catches its own exceptions, so this is a
# bug of the caller)
def _worker_main(conn, initializer):
    if initializer is not None:
        initializer()
    conn.send(("ready", None, None))
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            return
        if message is None:
            return
        key, func, item = message
        try:
            reply = ("result", key, func(item))
        except Exception:
            # KeyboardInterrupt and SystemExit stop the worker
            reply = ("error", key, traceback.format_exc())
        conn.send(reply)


# the text for the exit code of a process: "signal SIGSEGV" for a process
# that a signal stopped, "exit code 3" for the others
def describe_exit(code):
    if code is None:
        return "no exit code"
    if code < 0:
        try:
            return "signal %s" % signal.Signals(-code).name
        except ValueError:
            return "signal %d" % -code
    return "exit code %d" % code


def _print_log(message):
    print(message, file=sys.stderr)


class _Worker(object):
    def __init__(self, process, conn, created):
        self.process = process
        self.conn = conn
        # the clock time of the start; a worker that is not ready after
        # start_timeout seconds is stopped
        self.created = created
        self.ready = False
        # the key (call number, item index) of the task that runs now
        self.task = None
        self.started = None
        self.done = 0


class SupervisedPool(object):
    """A process pool that starts a new worker after a crash.

    context: a multiprocessing context (forkserver or spawn)
    processes: the number of workers
    initializer: called once in each new worker
    maxtasksperchild: the number of tasks of a worker before it is
        replaced (None: no limit)
    retries: the number of times a task is sent again after its worker
        stopped
    timeout: the maximum seconds of one task (None: no limit)
    on_failure(item, message): gives the result of a task whose worker
        stopped more than `retries` times. If it is None, WorkerError is
        raised
    log(message): gets one line for each crash (default: stderr)
    start_failures: the number of workers in sequence that can stop before
        they are ready; then WorkerError is raised
    start_timeout: the maximum seconds from the start of a worker until it
        is ready (the initializer starts the JVM); then it is stopped and
        counts as a failed start
    """

    def __init__(self, context, processes, initializer=None,
                 maxtasksperchild=None, retries=2, timeout=None,
                 on_failure=None, log=None, start_failures=3,
                 start_timeout=600.0, clock=time.monotonic):
        if int(processes) < 1:
            raise ValueError("processes must be 1 or more")
        self.processes = int(processes)
        self.initializer = initializer
        self.maxtasksperchild = maxtasksperchild
        self.retries = int(retries)
        self.timeout = timeout
        self.on_failure = on_failure
        self.log = log or _print_log
        self.start_failures = int(start_failures)
        self.start_timeout = start_timeout
        # a weak reference to the generator of the imap call that runs now
        self._active = None
        self._context = context
        self._clock = clock
        self._failedStarts = 0
        self._calls = 0
        self._retired = []
        self._workers = []
        self._closed = False
        for _ in range(self.processes):
            self._workers.append(self._start())

    def _start(self):
        parent, child = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=_worker_main, args=(child, self.initializer),
            daemon=True)
        process.start()
        child.close()
        return _Worker(process, parent, self._clock())

    # runs func(item) for each item in the workers and gives the results
    # in the order of the items. chunksize is accepted for the interface of
    # multiprocessing.Pool and is not used (each task is one item). labels
    # gives the name of each item in the log lines (default: its index).
    # Only one call can run at a time: a call while the generator of an
    # earlier call is not finished or closed raises ValueError
    def imap(self, func, items, chunksize=1, labels=None):
        if self._closed:
            raise ValueError("the pool is closed")
        if self._busy():
            raise ValueError("an earlier imap call of the pool is not "
                             "finished; use or close its generator first")
        items = list(items)
        if labels is None:
            labels = list(range(len(items)))
        elif len(labels) != len(items):
            raise ValueError("labels must have one entry for each item")
        self._calls += 1
        state = _CallState(self._calls, func, items, list(labels))
        generator = self._results(state)
        # a weak reference: a generator that is dropped before its end
        # frees the pool too
        self._active = weakref.ref(generator)
        return generator

    # True while the generator of an imap call can still give results
    def _busy(self):
        generator = self._active() if self._active is not None else None
        return generator is not None and generator.gi_frame is not None

    def _results(self, state):
        try:
            following = 0
            while following < len(state.items):
                while following in state.results:
                    yield state.results.pop(following)
                    following += 1
                if following >= len(state.items):
                    break
                self._step(state)
        finally:
            self._active = None

    # sends tasks to the free workers, waits for one event (a reply, the
    # end of a process or a timeout) and handles it
    def _step(self, state):
        self._reap()
        for worker in list(self._workers):
            if worker.ready and worker.task is None and state.queue:
                index = state.queue.popleft()
                try:
                    worker.conn.send(((state.call, index), state.func,
                                      state.items[index]))
                except (OSError, EOFError):
                    worker.task = (state.call, index)
                    self._lost(worker, state, "the pipe to the worker "
                               "is closed")
                    continue
                worker.task = (state.call, index)
                worker.started = self._clock()
        objects = {}
        for worker in self._workers:
            objects[worker.conn] = worker
            objects[worker.process.sentinel] = worker
        ready = wait(list(objects), self._wait_time())
        for obj in ready:
            worker = objects[obj]
            if worker not in self._workers:
                continue
            if obj is worker.conn:
                if not self._receive(worker, state):
                    self._exited(worker, state)
            else:
                self._exited(worker, state)
        self._check_timeouts(state)

    # the clock time at which the worker is stopped: start_timeout after
    # its start while it is not ready, timeout after the start of its task;
    # None for no limit
    def _deadline(self, worker):
        if not worker.ready:
            if self.start_timeout is None:
                return None
            return worker.created + self.start_timeout
        if worker.task is None or self.timeout is None:
            return None
        return worker.started + self.timeout

    def _wait_time(self):
        deadlines = [d for d in map(self._deadline, self._workers)
                     if d is not None]
        if not deadlines:
            return None
        return max(0.0, min(deadlines) - self._clock())

    # reads one reply of the worker; False if the pipe is closed
    def _receive(self, worker, state):
        try:
            kind, key, value = worker.conn.recv()
        except (EOFError, OSError):
            return False
        if kind == "ready":
            worker.ready = True
            self._failedStarts = 0
            return True
        worker.task = None
        worker.started = None
        if kind == "error":
            raise WorkerError("a task raised an exception in the "
                              "worker:\n%s" % value)
        worker.done += 1
        # a result of an earlier call of imap (whose generator was not
        # used to the end) is not used
        if key[0] == state.call:
            state.results[key[1]] = value
        if (self.maxtasksperchild is not None
                and worker.done >= self.maxtasksperchild):
            self._retire(worker)
        return True

    # the process of the worker has stopped (or its pipe is closed): its
    # last replies are read first, then it is replaced
    def _exited(self, worker, state):
        while worker in self._workers:
            try:
                if not worker.conn.poll():
                    break
            except (EOFError, OSError):
                break
            if not self._receive(worker, state):
                break
        if worker in self._workers:
            worker.process.join(1.0)
            self._lost(worker, state,
                       "the worker stopped (%s)"
                       % describe_exit(worker.process.exitcode))

    def _check_timeouts(self, state):
        now = self._clock()
        for worker in list(self._workers):
            deadline = self._deadline(worker)
            if deadline is None or now < deadline:
                continue
            worker.process.kill()
            worker.process.join(5.0)
            if worker.ready:
                message = ("the design took more than %g s and its worker "
                           "was stopped" % self.timeout)
            else:
                message = ("the worker was not ready after %g s and was "
                           "stopped" % self.start_timeout)
            self._lost(worker, state, message)

    # removes the worker, starts a new one and sends its task again (or
    # gives the failure result after `retries` crashes)
    def _lost(self, worker, state, message):
        self._workers.remove(worker)
        self._close_worker(worker)
        if not worker.ready:
            self._failedStarts += 1
            if self._failedStarts >= self.start_failures:
                raise WorkerError(
                    "%d workers in sequence stopped before they were "
                    "ready; the last: %s" % (self._failedStarts, message))
        key, worker.task = worker.task, None
        if key is not None and key[0] == state.call:
            index = key[1]
            state.tries[index] += 1
            tries = state.tries[index]
            if tries <= self.retries:
                state.queue.appendleft(index)
                self.log("design %s: %s; it is sent again (retry %d of %d)"
                         % (state.labels[index], message, tries,
                            self.retries))
            else:
                failure = ("%s, %d times" % (message, tries))
                self.log("design %s: %s; it is recorded as a failure"
                         % (state.labels[index], failure))
                if self.on_failure is None:
                    raise WorkerError("design %s: %s"
                                      % (state.labels[index], failure))
                state.results[index] = self.on_failure(
                    state.items[index], failure)
        elif worker.ready:
            self.log("a free worker stopped: %s" % message)
        self._workers.append(self._start())

    def _close_worker(self, worker):
        try:
            worker.conn.close()
        except OSError:  # pragma: no cover - depends on the platform
            pass
        if worker.process.is_alive():
            worker.process.kill()
        worker.process.join(5.0)

    # a worker that did maxtasksperchild tasks stops by itself; it is
    # joined later (_reap), so that its JVM can stop while the others work
    def _retire(self, worker):
        self._workers.remove(worker)
        try:
            worker.conn.send(None)
        except (OSError, EOFError):
            pass
        worker.conn.close()
        self._retired.append(worker.process)
        self._workers.append(self._start())

    def _reap(self):
        for process in list(self._retired):
            if not process.is_alive():
                process.join()
                self._retired.remove(process)

    # stops all the workers at once (SIGTERM)
    def terminate(self):
        self._closed = True
        for worker in self._workers:
            try:
                worker.conn.close()
            except OSError:  # pragma: no cover
                pass
            if worker.process.is_alive():
                worker.process.terminate()
        for process in self._retired:
            if process.is_alive():
                process.terminate()

    # waits for the workers; after 10 s in total, the workers that are
    # still alive are killed
    def join(self, limit=10.0):
        processes = ([worker.process for worker in self._workers]
                     + list(self._retired))
        end = self._clock() + limit
        for process in processes:
            process.join(max(0.0, end - self._clock()))
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()
        self._workers = []
        self._retired = []


class _CallState(object):
    def __init__(self, call, func, items, labels):
        self.call = call
        self.func = func
        self.items = items
        self.labels = labels
        self.queue = collections.deque(range(len(items)))
        self.results = {}
        self.tries = [0] * len(items)
