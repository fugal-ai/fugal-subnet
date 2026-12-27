"""Protocol v6 grading with a time limit per cell, in worker processes of the TD.

graders_v6.grade is deterministic code, but a check that reads one answer (a regular
expression of a question's grader, the parsing of a patch) cannot be stopped from another
thread of the same process. So the harness grades each cell in a worker process it can end:

    GraderPool(size).grade(grader, answer, allow_exec, timeout_s) -> 0, 1, or None

None means the worker did not return a grade in time (the worker is killed, with anything
it started, and a fresh one takes the next cell); the harness records such a cell as failed,
which is no vote. A worker gets only the grader and the canonical answer, over a pipe, and
starts with an empty environment: no key of the TD reaches it. Code kinds still run the
answer's code in the graders_code sandbox, started from the worker.

Run as a worker: python -I -c <BOOT> <sys.path as JSON> (GraderPool does this).
"""
from __future__ import annotations

import json
import os
import queue
import selectors
import signal
import subprocess
import sys
import threading
import time

# The worker's bootstrap: the parent's import path, then this module's `serve`.
BOOT = ("import json, sys; sys.path[:0] = json.loads(sys.argv[1]); "
        "from fugal_subnet.tee.grade_worker import serve; serve()")
MAX_REPLY_BYTES = 64


class _Worker:
    """One grading process, started on first use and again after it was killed."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    def _start(self) -> None:
        paths = [p for p in sys.path if p]
        self.proc = subprocess.Popen(
            [sys.executable, "-I", "-c", BOOT, json.dumps(paths)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={"PATH": os.environ.get("PATH", os.defpath)}, close_fds=True,
            start_new_session=True, bufsize=0)

    def kill(self) -> None:
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except OSError:
                pass
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    def _read_line(self, deadline: float) -> bytes | None:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        buf = b""
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            while b"\n" not in buf:
                left = deadline - time.monotonic()
                if left <= 0 or not sel.select(left):
                    return None
                chunk = os.read(fd, 4096)
                if not chunk:
                    return None
                buf += chunk
                if len(buf) > MAX_REPLY_BYTES:
                    return None
        return buf.split(b"\n", 1)[0]

    def grade(self, grader, answer, allow_exec: bool, timeout_s: float) -> int | None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        if self.proc is None or self.proc.poll() is not None:
            self.kill()
            self._start()
        msg = json.dumps({"grader": grader, "answer": answer, "allow_exec": bool(allow_exec)},
                         ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n"
        result: list = []

        def send() -> None:
            try:
                self.proc.stdin.write(msg)
                self.proc.stdin.flush()
                result.append(True)
            except (OSError, ValueError, AttributeError):
                result.append(False)

        # The request is written from a thread, so a worker that stops reading cannot hold
        # the caller past the deadline either.
        writer = threading.Thread(target=send, daemon=True)
        writer.start()
        line = self._read_line(deadline)
        writer.join(max(0.0, deadline - time.monotonic()))
        if line is None or result != [True]:
            self.kill()
            return None
        try:
            y = json.loads(line)["y"]
        except (ValueError, KeyError, TypeError):
            self.kill()
            return None
        return 1 if y == 1 else 0


class GraderPool:
    """`size` grading workers shared by the harness's call threads (module docstring)."""

    def __init__(self, size: int = 4) -> None:
        self._free: queue.Queue = queue.Queue()
        self._all = [_Worker() for _ in range(max(1, int(size)))]
        for w in self._all:
            self._free.put(w)

    def grade(self, grader, answer, allow_exec: bool, timeout_s: float,
              deadline: float | None = None) -> int | None:
        """0 or 1, or None when no grade came back within `timeout_s` of the worker taking
        the cell, or by `deadline` (time.monotonic()) when given, waiting included."""
        wait = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            w = self._free.get(timeout=wait)
        except queue.Empty:
            return None
        try:
            limit = float(timeout_s)
            if deadline is not None:
                limit = min(limit, deadline - time.monotonic())
            if limit <= 0:
                return None
            return w.grade(grader, answer, allow_exec, limit)
        finally:
            self._free.put(w)

    def close(self) -> None:
        for w in self._all:
            w.kill()

    def __enter__(self) -> GraderPool:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def serve() -> None:  # pragma: no cover - runs in the worker process (tests drive it)
    """The worker loop: one JSON request per line in, {"y": 0|1} per line out."""
    proto = os.fdopen(os.dup(1), "wb", buffering=0)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)        # nothing a grader prints can reach the reply channel
    from fugal_subnet import graders_v6
    stdin = sys.stdin.buffer
    while True:
        line = stdin.readline()
        if not line:
            return
        try:
            req = json.loads(line)
            y = graders_v6.grade(req["grader"], req["answer"],
                                 allow_exec=bool(req["allow_exec"]))
        except Exception:  # noqa: BLE001 - grade never raises; a bad request grades 0
            y = 0
        proto.write(b'{"y":%d}\n' % (1 if y == 1 else 0))
