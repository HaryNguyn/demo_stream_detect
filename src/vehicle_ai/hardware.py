"""Detect the CPU once per process and derive runtime tuning from it.

The web server starts ``start_profile_job()`` in the background at launch: it
reads the CPU (cores, instruction set, RAM), times the vehicle detector on a
blank frame, then picks a tier (low / medium / high). The tier decides thread
counts, the maximum camera resolution and what the "auto" speed preset does.

Environment overrides (process env, .env or Windows user env):
  VDTC_CPU_TIER       low | medium | high   (skips the automatic choice)
  VDTC_TORCH_THREADS  integer               (PyTorch intra-op threads)
  VDTC_OCR_THREADS    integer               (ONNX Runtime OCR threads)
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import logging
import os
import platform
import statistics
import sys
from threading import Event, Lock, Thread
from time import perf_counter

from .settings import get_setting

TIERS = ("low", "medium", "high")
# Median YOLO11n latency at 640 px on CPU (ms). Measured blank frames are
# slightly faster than real scenes, so the bounds are conservative.
HIGH_TIER_MAX_MS = 60.0
MEDIUM_TIER_MAX_MS = 140.0
STREAM_LIMITS = {"low": (1280, 720), "medium": (1920, 1080), "high": (1920, 1080)}

# What speed_preset="auto" means on each tier. "file" tunes uploaded-video
# scans (no frames dropped, so this only changes how long a scan takes);
# "live" bounds per-frame work for cameras/URLs/realtime playback, where a
# slow CPU otherwise sheds frames and collects fewer samples per vehicle.
AUTO_TUNING = {
    "low": {
        "file_preset": "fast", "file_stride": 4,
        "live": {"detector_imgsz": 320, "plate_imgsz": 320, "max_recognitions_per_frame": 1,
                 "sample_interval_seconds": 1.0},
    },
    "medium": {
        "file_preset": "fast", "file_stride": 3,
        "live": {"detector_imgsz": 416, "plate_imgsz": 320, "max_recognitions_per_frame": 1,
                 "sample_interval_seconds": 0.8},
    },
    "high": {
        "file_preset": "balanced", "file_stride": 2,
        "live": {"detector_imgsz": 512, "plate_imgsz": 640, "max_recognitions_per_frame": 2,
                 "sample_interval_seconds": 0.5},
    },
}

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class HardwareProfile:
    cpu_name: str
    logical_cores: int
    physical_cores: int
    cpu_capability: str
    memory_gb: float | None
    detector_ms: float | None
    tier: str
    tier_source: str          # benchmark | cores | env
    torch_threads: int
    ocr_threads: int
    max_stream_width: int
    max_stream_height: int

    def as_dict(self):
        return asdict(self)


def _cpu_name():
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _memory_gb():
    try:
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("total_page", ctypes.c_ulonglong), ("available_page", ctypes.c_ulonglong),
                            ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                            ("available_extended", ctypes.c_ulonglong)]

            status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.total / 1024**3, 1)
            return None
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (AttributeError, OSError, ValueError):
        return None


def _physical_cores():
    """Physical core count from the OS; None when it cannot be read."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Info(ctypes.Structure):  # SYSTEM_LOGICAL_PROCESSOR_INFORMATION
                _fields_ = [("mask", ctypes.c_size_t), ("relationship", ctypes.c_int),
                            ("reserved", ctypes.c_ulonglong * 2)]

            size = ctypes.c_ulong(0)
            kernel = ctypes.windll.kernel32
            kernel.GetLogicalProcessorInformation(None, ctypes.byref(size))
            buffer = (Info * (size.value // ctypes.sizeof(Info)))()
            if not kernel.GetLogicalProcessorInformation(buffer, ctypes.byref(size)):
                return None
            return sum(item.relationship == 0 for item in buffer) or None  # RelationProcessorCore
        cores, physical_id = set(), "0"
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                key, _, value = line.partition(":")
                key = key.strip().lower()
                if key == "physical id":
                    physical_id = value.strip()
                elif key == "core id":
                    cores.add((physical_id, value.strip()))
        return len(cores) or None
    except (AttributeError, OSError, ValueError):
        return None


def _positive_int(name):
    value = str(get_setting(name, "") or "").strip()
    try:
        number = int(value)
    except ValueError:
        if value:
            log.warning("%s=%r không phải số nguyên dương; bỏ qua.", name, value)
        return None
    return number if number > 0 else None


@lru_cache(maxsize=1)
def _cpu_facts():
    """Read once, before this module changes PyTorch's thread count."""
    logical = os.cpu_count() or 1
    physical = _physical_cores()
    try:
        import torch

        capability = torch.backends.cpu.get_cpu_capability()
        # PyTorch defaults to one thread per physical core (until Ultralytics changes it).
        physical = physical or torch.get_num_threads()
    except Exception:  # torch missing or very old
        capability = "unknown"
    physical = physical or logical
    return _cpu_name(), logical, max(1, min(physical, logical)), str(capability), _memory_gb()


def build_profile(detector_ms=None):
    name, logical, physical, capability, memory = _cpu_facts()
    forced = str(get_setting("VDTC_CPU_TIER", "") or "").strip().lower()
    if forced in TIERS:
        tier, source = forced, "env"
    elif detector_ms is not None:
        tier = ("high" if detector_ms <= HIGH_TIER_MAX_MS
                else "medium" if detector_ms <= MEDIUM_TIER_MAX_MS else "low")
        source = "benchmark"
    else:
        vector = capability.upper().startswith(("AVX2", "AVX512"))
        tier = ("high" if physical >= 8 and vector else "medium" if physical >= 4 else "low")
        source = "cores"
    if forced and forced not in TIERS:
        log.warning("VDTC_CPU_TIER=%r không hợp lệ; dùng low, medium hoặc high.", forced)
    if source != "env" and (physical <= 2 or (memory is not None and memory < 4)):
        tier = "low"  # A dual-core or <4 GB machine cannot sustain more, whatever one frame took.
    # Leave one core for video decoding, preview encoding and the web server.
    torch_threads = _positive_int("VDTC_TORCH_THREADS") or (physical - 1 if physical > 2 else physical)
    # OCR runs after detection on the same thread, so the two never compete;
    # past ~8 threads the small OCR model stops scaling.
    ocr_threads = _positive_int("VDTC_OCR_THREADS") or max(1, min(torch_threads, 8))
    width, height = STREAM_LIMITS[tier]
    return HardwareProfile(name, logical, physical, capability, memory,
                           None if detector_ms is None else round(detector_ms, 1),
                           tier, source, torch_threads, ocr_threads, width, height)


@lru_cache(maxsize=1)
def static_profile():
    """Profile without the benchmark: instant, used before the job finishes."""
    return build_profile()


def benchmark_detector(weights, *, imgsz=640, runs=5, threads=None):
    """Median detector latency in ms on a blank frame, or None if it cannot run."""
    try:
        import numpy as np
        import torch
        from ultralytics import YOLO

        model = YOLO(weights)
        frame = np.zeros((imgsz, imgsz, 3), np.uint8)
        timings = []
        for index in range(runs + 2):  # two warm-up passes
            if threads:
                torch.set_num_threads(threads)  # Ultralytics resets it on the first predict
            started = perf_counter()
            model.predict(frame, imgsz=imgsz, device="cpu", verbose=False)
            if index >= 2:
                timings.append((perf_counter() - started) * 1000)
        return statistics.median(timings)
    except Exception as error:
        log.warning("Không đo được tốc độ detector (%s: %s); chọn tier theo số nhân.",
                    type(error).__name__, error)
        return None


_torch_threads = {"value": None}


def ensure_torch_threads():
    """Restore the chosen PyTorch thread count before vehicle detection.

    Ultralytics resets it while setting up a predictor: to min(8, cores - 1) for
    any CPU model, and to 2 once an ONNX model (the plate detector) loads. The
    PyTorch vehicle detector then ran ~50% slower for the rest of the process.
    """
    desired = _torch_threads["value"]
    if desired is None:
        desired = _torch_threads["value"] = current_profile(wait=0).torch_threads
    try:
        import torch

        if torch.get_num_threads() != desired:
            torch.set_num_threads(desired)
    except Exception:
        pass


def apply_runtime(profile):
    """Process-wide settings that do not depend on a single analysis."""
    _torch_threads["value"] = profile.torch_threads
    ensure_torch_threads()
    from . import capture

    capture.MAX_STREAM_WIDTH = profile.max_stream_width
    capture.MAX_STREAM_HEIGHT = profile.max_stream_height


_lock = Lock()
_done = Event()
_job = {"thread": None, "profile": None}


def start_profile_job(weights, *, benchmark=True):
    """Start the background CPU check once; later calls are no-ops."""
    with _lock:
        if _job["thread"] is not None:
            return _job["thread"]

        def work():
            started = perf_counter()
            try:
                base = static_profile()
                apply_runtime(base)
                detector_ms = (benchmark_detector(weights, threads=base.torch_threads)
                               if benchmark and base.tier_source != "env" else None)
                profile = build_profile(detector_ms) if detector_ms is not None else base
                apply_runtime(profile)
                _job["profile"] = profile
                log.info("CPU %s: tier=%s (%s), torch=%d luồng, OCR=%d luồng, %.1fs",
                         profile.cpu_name, profile.tier, profile.tier_source,
                         profile.torch_threads, profile.ocr_threads, perf_counter() - started)
            finally:
                _done.set()

        _job["thread"] = Thread(target=work, name="hardware-profile", daemon=True)
        _job["thread"].start()
        return _job["thread"]


def current_profile(wait=30.0):
    """The benchmarked profile once ready; the static one if no job ran or it is slow."""
    if _job["thread"] is not None:
        _done.wait(wait)
    return _job["profile"] or static_profile()


def snapshot():
    """Profile for /api/status without blocking the request."""
    profile = _job["profile"] or static_profile()
    pending = _job["thread"] is not None and not _done.is_set()
    return {**profile.as_dict(), "status": "measuring" if pending else "ready"}

