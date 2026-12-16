"""Model inference in a supervised child process, and the memory guard that pauses scanning.

With CLEANPLEX_MODEL_PROCESS=1 (the Docker image sets it) the scanner's models (NudeNet, SigLIP,
the verifier) and word timing's Whisper load only in a ModelProcess: a child process running one
call at a time, so there is one copy of each model however many scan workers run. The parent
keeps the queue, status, events and the web server; frames and audio cross as bytes and arrays.

The kernel's OOM killer picks the largest process in the container, which is now the model child,
not the process serving the API and the stream proxy. A dead child makes the call raise
ModelProcessDied, the scan is re-queued, and the next call starts a fresh child.

memory_guard_loop keeps it from coming to that: past CLEANPLEX_MEMORY_LIMIT_MB (default 3300) for
the app's process tree it pauses the scanner, kills the model children and logs it, and resumes
once usage is back under RESUME_FRACTION of the limit.
"""

from __future__ import annotations

import asyncio
import ctypes
import gc
import multiprocessing
import os
import signal
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from .logger import get_logger

logger = get_logger(__name__)

ENABLED_ENV = "CLEANPLEX_MODEL_PROCESS"
MiB = 1024 * 1024

# A child holding more than this after a title is replaced: a fresh one starts at its baseline.
RECYCLE_BYTES = int(os.environ.get("CLEANPLEX_MODEL_RECYCLE_MB", "1500")) * MiB

# The guard's limit for the app's whole process tree (app, model children, ffmpeg). The container
# runs with --memory 4g: 3.3 GB leaves room for nginx, a burst and the time between checks.
MEMORY_LIMIT_MB = int(os.environ.get("CLEANPLEX_MEMORY_LIMIT_MB", "3300"))
RESUME_FRACTION = 0.8
# Scanning stays paused at least this long after a trip, so a title that needs too much memory
# does not start, grow and trip the guard again every few seconds.
MIN_PAUSE_S = 300.0
CHECK_INTERVAL_S = 5.0
# While paused because the app itself (not a model) is over the limit, repeat the warning this often.
STILL_OVER_LOG_S = 600.0


def enabled() -> bool:
    """True when models should run in a child process (CLEANPLEX_MODEL_PROCESS=1)."""
    return os.environ.get(ENABLED_ENV, "0") == "1"


class ModelProcessDied(RuntimeError):
    """The model child exited during a call, usually killed for memory."""


def malloc_trim() -> None:
    """Give freed heap pages back to the OS (glibc only; elsewhere a no-op).

    glibc keeps freed memory in its arenas for reuse, so after a large title RSS stays at the peak.
    """
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def rss_bytes(pid: int) -> int:
    """Resident memory of a process from /proc, or 0 where /proc is unavailable."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def process_tree_usage(root_pid: int) -> tuple[int, dict[int, tuple[str, int]]]:
    """Total RSS of root_pid and its descendants, and each one's (name, RSS) by pid.

    Reads /proc/<pid>/stat for the parent links; returns (0, {}) where /proc does not exist.
    """
    children: dict[int, list[int]] = {}
    names: dict[int, str] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return 0, {}
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding="ascii", errors="replace") as fh:
                stat = fh.read()
        except OSError:
            continue
        # The name is in parentheses and may itself contain spaces or parentheses.
        close = stat.rfind(")")
        fields = stat[close + 2:].split()
        if len(fields) < 2:
            continue
        pid = int(entry)
        names[pid] = stat[stat.find("(") + 1:close]
        children.setdefault(int(fields[1]), []).append(pid)
    total = 0
    usage: dict[int, tuple[str, int]] = {}
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        rss = rss_bytes(pid)
        total += rss
        usage[pid] = (names.get(pid, "?"), rss)
        stack.extend(children.get(pid, ()))
    return total, usage


def _child_init(threads: int) -> None:
    from . import ort_runtime

    ort_runtime.configure(1, threads)


def _child_tidy() -> int:
    gc.collect()
    malloc_trim()
    return rss_bytes(os.getpid())


class ModelProcess:
    """One child process that runs model calls one at a time; started on first use.

    asyncio-only: every method is called from the event loop.
    """

    def __init__(self, name: str, idle_release_s: float):
        self.name = name
        self.idle_release_s = idle_release_s
        # Intra-op threads for the child's onnxruntime sessions; read when the child starts.
        self.threads = 0
        self._pool: ProcessPoolExecutor | None = None
        self._pid: int | None = None
        self._start_lock: asyncio.Lock | None = None
        self._active = 0
        self._used = False
        self._last_used = 0.0

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def running(self) -> bool:
        return self._pool is not None

    def rss(self) -> int:
        return rss_bytes(self._pid) if self._pid else 0

    async def _ensure(self) -> ProcessPoolExecutor:
        if self._start_lock is None:
            self._start_lock = asyncio.Lock()
        async with self._start_lock:
            if self._pool is None:
                # spawn, not fork: a forked copy of the parent would bring its threads' locks and
                # its whole heap; the child should hold the models and nothing else.
                pool = ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                    initializer=_child_init, initargs=(self.threads,),
                )
                try:
                    pid = await asyncio.get_running_loop().run_in_executor(pool, os.getpid)
                except BrokenProcessPool as exc:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise ModelProcessDied(f"{self.name} model process failed to start") from exc
                self._pool, self._pid = pool, pid
                logger.info("Started the %s model process (pid %d)", self.name, pid)
            return self._pool

    async def run(self, fn: Callable, *args):
        """Run fn(*args) in the child; fn and its arguments must be picklable."""
        pool = await self._ensure()
        self._active += 1
        self._used = True
        try:
            return await asyncio.get_running_loop().run_in_executor(pool, fn, *args)
        except BrokenProcessPool as exc:
            if self._pool is pool:
                logger.error("The %s model process (pid %s) died; the next call starts a new one",
                             self.name, self._pid)
                self._forget()
            pool.shutdown(wait=False, cancel_futures=True)
            raise ModelProcessDied(f"{self.name} model process died") from exc
        finally:
            self._active -= 1
            self._last_used = time.monotonic()

    def _forget(self) -> None:
        self._pool, self._pid, self._used = None, None, False

    def release(self, reason: str, kill: bool = False) -> bool:
        """Stop the child, freeing its models; with kill, at once even mid-call. True if one ran."""
        pool, pid = self._pool, self._pid
        if pool is None:
            return False
        self._forget()
        if kill and pid:
            try:
                os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            except OSError:
                pass
        pool.shutdown(wait=False, cancel_futures=True)
        logger.info("Released the %s model process (%s)", self.name, reason)
        return True

    def release_if_idle(self, now: float | None = None) -> bool:
        """Stop a child that has loaded something and sat idle for idle_release_s; True if stopped."""
        if self._pool is None or not self._used or self._active:
            return False
        if (now if now is not None else time.monotonic()) - self._last_used < self.idle_release_s:
            return False
        return self.release(f"idle {int(self.idle_release_s)} s")

    async def tidy(self, recycle_above: int = RECYCLE_BYTES) -> int:
        """After a title: collect garbage in an idle child and replace it if it still holds more
        than recycle_above bytes. Returns the child's RSS (0 when none ran)."""
        if self._pool is None or self._active:
            return 0
        try:
            rss = await self.run(_child_tidy)
        except ModelProcessDied:
            return 0
        if recycle_above and rss > recycle_above:
            self.release(f"{rss // MiB} MB after a title")
        return rss


class MemoryGuard:
    """Pauses the scanner when the app's process tree passes the limit; see the module docstring."""

    def __init__(self, limit_mb: int, on_trip: Callable[[], None], on_clear: Callable[[], None],
                 processes: Callable[[], Iterable[ModelProcess]], root_pid: int | None = None):
        self.limit = limit_mb * MiB
        self.on_trip, self.on_clear = on_trip, on_clear
        # A callable: the scanner replaces its model process on every pool restart.
        self.processes = processes
        self.root_pid = root_pid or os.getpid()
        self.tripped_at: float | None = None
        self._last_warned = 0.0

    def describe(self, usage: dict[int, tuple[str, int]]) -> str:
        """'app 900 MB, detect model 1800 MB, ffmpeg 300 MB': the processes of 10 MB or more."""
        labels = {proc.pid: f"{proc.name} model" for proc in self.processes() if proc.pid}
        labels[self.root_pid] = "app"
        merged: dict[str, int] = {}
        for pid, (name, rss) in usage.items():
            label = labels.get(pid, name)
            merged[label] = merged.get(label, 0) + rss
        parts = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)
        return ", ".join(f"{label} {rss // MiB} MB" for label, rss in parts if rss >= 10 * MiB) or "nothing large"

    def check(self, total: int, usage: dict[int, tuple[str, int]], now: float) -> None:
        """Act on one measurement: trip above the limit, clear once well under it."""
        if self.tripped_at is None:
            if total <= self.limit:
                return
            self.tripped_at = self._last_warned = now
            logger.warning(
                "Memory guard: the app uses %d MB, over its %d MB limit (%s); pausing the scanner "
                "and stopping the model processes", total // MiB, self.limit // MiB, self.describe(usage))
            self.on_trip()
            for proc in list(self.processes()):
                proc.release("memory guard", kill=True)
            gc.collect()
            malloc_trim()
            return
        if total < self.limit * RESUME_FRACTION and now - self.tripped_at >= MIN_PAUSE_S:
            logger.info("Memory guard: back to %d MB; resuming the scanner", total // MiB)
            self.tripped_at = None
            self.on_clear()
        elif total >= self.limit * RESUME_FRACTION and now - self._last_warned >= STILL_OVER_LOG_S:
            self._last_warned = now
            logger.warning("Memory guard: still %d MB in use with the models stopped (%s); the scanner "
                           "stays paused", total // MiB, self.describe(usage))

    async def run(self) -> None:
        """Measure every CHECK_INTERVAL_S forever; without /proc or with limit 0, just wait."""
        if self.limit <= 0 or not os.path.isdir("/proc"):
            logger.info("Memory guard off (%s)", "no limit" if self.limit <= 0 else "no /proc")
            await asyncio.Event().wait()
        logger.info("Memory guard on: the scanner pauses above %d MB", self.limit // MiB)
        while True:
            await asyncio.sleep(CHECK_INTERVAL_S)
            total, usage = await asyncio.to_thread(process_tree_usage, self.root_pid)
            self.check(total, usage, time.monotonic())


def free_host_ram_bytes() -> int | None:
    """MemAvailable from /proc/meminfo (the host's figure, even inside a container), or None."""
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None
