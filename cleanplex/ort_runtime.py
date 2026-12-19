"""Shared onnxruntime session options that keep scan workers from oversubscribing the CPU."""

from __future__ import annotations

import os

from .logger import get_logger

logger = get_logger(__name__)

# Set by configure() when the scanner pool starts; 0 means "not configured yet".
_intra_op_threads = 0

# Video memory one CUDA session may take for its arena. NudeNet 320n needs well under 300 MB; the
# cap keeps a session from growing into the room Plex's transcoder needs on the same card.
GPU_MEM_LIMIT_BYTES = int(os.environ.get("CLEANPLEX_ORT_GPU_MEM_MB", "1024")) * 1024 * 1024
_providers_logged = False


def auto_threads(workers: int) -> int:
    """Threads per session that leave about one worker's share of cores for ffmpeg, Plex and the web UI."""
    return max(1, (os.cpu_count() or 4) // (max(1, workers) + 1))


def configure(workers: int, threads: int = 0) -> int:
    """Set the per-session thread cap (threads=0: derive from workers); return it.

    onnxruntime defaults to one thread per core in *every* session, so N workers
    run N x cores threads and starve everything else on the host (#123). Sessions
    already built keep their old cap; the scanner pool restart rebuilds them.
    """
    global _intra_op_threads
    _intra_op_threads = threads if threads > 0 else auto_threads(workers)
    return _intra_op_threads


def intra_op_threads() -> int:
    return _intra_op_threads or auto_threads(2)


def session_options():
    """SessionOptions with intra-op threads capped and no inter-op parallelism."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_threads()
    options.inter_op_num_threads = 1
    # By default the workers busy-wait after every call. A scan calls a session once per frame
    # with decoding in between, so the spinning burned about 6x the CPU of the inference itself
    # (4.26 s against 0.64 s measured, one frame per 50 ms on 4 threads) for no gain (#147).
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    # The CPU arena keeps the largest buffers ever used for the life of the session; a scan's
    # buffers are small and per frame, so plain malloc/free costs nothing and returns the memory.
    options.enable_cpu_mem_arena = False
    return options


def providers() -> list:
    """Execution providers for a new session: the CPU unless CLEANPLEX_ORT_DEVICE=cuda (or auto)
    and onnxruntime-gpu sees a GPU.

    The CPU is the default on purpose. Measured on an RTX 2060 (2026-12-15), NudeNet 320n on CUDA
    took 136 MB of video memory but added about 580 MB of ordinary memory for the CUDA runtime and
    cuDNN to the process, against about 135 MB for the whole process on the CPU, where one 320-pixel
    frame every few seconds costs a few milliseconds.
    """
    global _providers_logged
    import onnxruntime as ort

    chosen: list = ["CPUExecutionProvider"]
    if os.environ.get("CLEANPLEX_ORT_DEVICE", "cpu") in ("cuda", "auto") and \
            "CUDAExecutionProvider" in ort.get_available_providers():
        chosen = [("CUDAExecutionProvider", {
            "device_id": 0,
            # Grow by what is asked for, not by doubling, so the arena stays near the real need.
            "arena_extend_strategy": "kSameAsRequested",
            "gpu_mem_limit": GPU_MEM_LIMIT_BYTES,
        }), "CPUExecutionProvider"]
    if not _providers_logged:
        _providers_logged = True
        logger.info("onnxruntime sessions run on %s", "the GPU (CUDA)" if len(chosen) > 1 else "the CPU")
    return chosen


def new_session(model_path: str, cpu_only: bool = False):
    """InferenceSession with the capped options and providers(); CPU only if CUDA cannot start it.

    cpu_only: for a model run once and too big for the GPU cap (SigLIP's text model, 421 MB).
    """
    import onnxruntime as ort

    wanted = ["CPUExecutionProvider"] if cpu_only else providers()
    try:
        session = ort.InferenceSession(model_path, sess_options=session_options(), providers=wanted)
    except Exception as exc:
        if len(wanted) == 1:
            raise
        # A visible GPU whose CUDA or cuDNN libraries are missing: the CPU still works.
        logger.warning("onnxruntime could not use the GPU (%s); this session runs on the CPU", exc)
        session = ort.InferenceSession(model_path, sess_options=session_options(), providers=["CPUExecutionProvider"])
    _log_loaded(model_path, session)
    return session


_loaded_logged: set[str] = set()


def _log_loaded(model_path: str, session) -> None:
    """Log once per model and process which provider the session really runs on.

    providers() logs what was asked for; onnxruntime can still drop CUDA (no device, a library it
    cannot load), and then only get_providers() tells.
    """
    try:
        active = session.get_providers()[0]
    except Exception:
        return
    name = os.path.basename(model_path)
    if name not in _loaded_logged:
        _loaded_logged.add(name)
        logger.info("onnxruntime loaded %s on %s", name, active)


def lower_process_priority() -> int:
    """Raise this process's niceness by CLEANPLEX_NICE (default 10) so Plex wins CPU contention.

    Scanning is background work: the Plex transcoder and the web UI should get the cores first.
    0 or an unset-able platform (no os.nice, e.g. Windows) leaves the priority alone. Returns the
    niceness now in effect, or 0 when nothing was changed (#147).
    """
    try:
        increment = int(os.environ.get("CLEANPLEX_NICE", "10"))
    except ValueError:
        increment = 10
    if increment <= 0 or not hasattr(os, "nice"):
        return 0
    try:
        return os.nice(increment)
    except OSError as exc:
        logger.warning("Could not lower the process priority: %s", exc)
        return 0


def limit_nudenet_threads(detector, model_path: str = "") -> None:
    """Replace NudeDetector's session with a thread-capped one.

    NudeDetector builds its InferenceSession internally with no options hook, so the
    session is rebuilt from the same file after construction.
    """
    try:
        if not model_path:
            import nudenet

            model_path = os.path.join(os.path.dirname(nudenet.__file__), "320n.onnx")
        detector.onnx_session = new_session(model_path)
    except Exception as exc:
        # The uncapped session NudeDetector built still works; only CPU use suffers.
        logger.warning("Could not cap NudeNet threads: %s", exc)
