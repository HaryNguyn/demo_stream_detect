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
# The vehicle detector stays at 640 px on medium/high CPUs: on a gate camera
# clip, YOLO11n kept a box on 791/902 frames at 640 px but only 601 at 512 and
# 483 at 416, losing close cars that fill the frame. 640 px costs ~40 ms per
# frame on a medium CPU, still inside a 15 fps budget (67 ms).
# Plates are sampled every 0.4 s on medium/high CPUs: a car crosses a gate camera
# in ~2 s, and at 0.8 s it got ~3 tries, one often cut by the frame edge, leaving
# a single read where 2 are needed to confirm. Recognition runs on its own worker
# thread, so sampling more often does not slow vehicle tracking.
AUTO_TUNING = {
    "low": {
        "file_preset": "fast", "file_stride": 4, "file_detector_imgsz": 416,
        "live": {"detector_imgsz": 320, "plate_imgsz": 320, "max_recognitions_per_frame": 1,
                 "sample_interval_seconds": 1.0},
    },
    "medium": {
        "file_preset": "fast", "file_stride": 3, "file_detector_imgsz": 640,
        "live": {"detector_imgsz": 640, "plate_imgsz": 320, "max_recognitions_per_frame": 1,
                 "sample_interval_seconds": 0.4},
    },
    "high": {
        "file_preset": "balanced", "file_stride": 2, "file_detector_imgsz": 640,
        "live": {"detector_imgsz": 640, "plate_imgsz": 640, "max_recognitions_per_frame": 2,
                 "sample_interval_seconds": 0.4},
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
    tier_reason: str = ""     # why this tier, in words, for logs and /api/status
    tier_downgrade: str = ""  # set when a weak machine was forced down to "low"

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
        reason = f"ép bằng VDTC_CPU_TIER={forced}"
    elif detector_ms is not None:
        tier = ("high" if detector_ms <= HIGH_TIER_MAX_MS
                else "medium" if detector_ms <= MEDIUM_TIER_MAX_MS else "low")
        source = "benchmark"
        reason = (f"detector {detector_ms:.1f} ms/frame "
                  f"(high <={HIGH_TIER_MAX_MS:g} ms, medium <={MEDIUM_TIER_MAX_MS:g} ms)")
    else:
        vector = capability.upper().startswith(("AVX2", "AVX512"))
        tier = ("high" if physical >= 8 and vector else "medium" if physical >= 4 else "low")
        source = "cores"
        reason = (f"không đo detector; {physical} nhân vật lý, {capability} "
                  "(high cần >=8 nhân + AVX2, medium cần >=4 nhân)")
    if forced and forced not in TIERS:
        log.warning("VDTC_CPU_TIER=%r không hợp lệ; dùng low, medium hoặc high.", forced)
    downgrade = ""
    if source != "env" and (physical <= 2 or (memory is not None and memory < 4)):
        # A dual-core or <4 GB machine cannot sustain more, whatever one frame took.
        if tier != "low":
            downgrade = (f"hạ {tier} → low: chỉ {physical} nhân vật lý" if physical <= 2
                         else f"hạ {tier} → low: RAM {memory:g} GB < 4 GB")
        tier = "low"
    # Leave one core for video decoding, preview encoding and the web server.
    torch_threads = _positive_int("VDTC_TORCH_THREADS") or (physical - 1 if physical > 2 else physical)
    # OCR runs after detection on the same thread, so the two never compete;
    # past ~8 threads the small OCR model stops scaling.
    ocr_threads = _positive_int("VDTC_OCR_THREADS") or max(1, min(torch_threads, 8))
    width, height = STREAM_LIMITS[tier]
    return HardwareProfile(name, logical, physical, capability, memory,
                           None if detector_ms is None else round(detector_ms, 1),
                           tier, source, torch_threads, ocr_threads, width, height,
                           tier_reason=reason, tier_downgrade=downgrade)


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
# Decoded live-stream size cap; apply_runtime lowers it on slow CPUs.
_stream_limit = {"width": 1920, "height": 1080}


def stream_limit():
    """(width, height) cap for FFmpeg-decoded streams, read by video.capture."""
    return _stream_limit["width"], _stream_limit["height"]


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


def limit_thread_torch_threads(count):
    """Cap PyTorch threads for the calling thread only (OpenMP settings are per thread).

    The plate/logo worker uses this so it does not take the CPU from vehicle
    tracking: measured on a 6-core i5, tracking went from 26 ms alone to 72 ms
    beside a 5-thread logo model, and to 35 ms beside a 1-thread one.
    """
    try:
        import torch

        if torch.get_num_threads() != count:
            torch.set_num_threads(count)
    except Exception:
        pass


def apply_runtime(profile):
    """Process-wide settings that do not depend on a single analysis."""
    _torch_threads["value"] = profile.torch_threads
    ensure_torch_threads()
    _stream_limit.update(width=profile.max_stream_width, height=profile.max_stream_height)


_lock = Lock()
_done = Event()
_job = {"thread": None, "profile": None, "timeout_logged": False}


def profile_and_apply(weights, *, benchmark=True):
    """Inspect the CPU, optionally time the detector, apply and log the result."""
    started = perf_counter()
    log.info("Bắt đầu kiểm tra phần cứng (đo detector: %s)",
             f"có, {weights}" if benchmark else "không, --no-cpu-check")
    base = static_profile()
    memory = "không rõ" if base.memory_gb is None else f"{base.memory_gb:g} GB"
    log.info("CPU %s | %d nhân vật lý / %d luồng | tập lệnh %s | RAM %s",
             base.cpu_name, base.physical_cores, base.logical_cores, base.cpu_capability, memory)
    apply_runtime(base)
    if base.tier_source == "env":
        log.info("Bỏ đo detector: tier đã ép bằng VDTC_CPU_TIER")
        detector_ms = None
    elif not benchmark:
        log.info("Bỏ đo detector theo --no-cpu-check: chọn tier theo số nhân")
        detector_ms = None
    else:
        # benchmark_detector logs its own warning and returns None on failure.
        detector_ms = benchmark_detector(weights, threads=base.torch_threads)
    profile = build_profile(detector_ms) if detector_ms is not None else base
    apply_runtime(profile)
    log.info("Chọn tier=%s (%s): %s", profile.tier, profile.tier_source, profile.tier_reason)
    if profile.tier_downgrade:
        log.warning("Máy yếu, %s", profile.tier_downgrade)
    tuning = AUTO_TUNING[profile.tier]
    live = tuning["live"]
    log.info("Áp dụng: torch=%d luồng, OCR=%d luồng, luồng camera tối đa %dx%d | "
             "preset auto: camera detector %dpx, biển %dpx, %d xe/frame, mẫu %.1fs; "
             "file stride %d (%s) | xong sau %.1fs",
             profile.torch_threads, profile.ocr_threads,
             profile.max_stream_width, profile.max_stream_height,
             live["detector_imgsz"], live["plate_imgsz"], live["max_recognitions_per_frame"],
             live["sample_interval_seconds"], tuning["file_stride"], tuning["file_preset"],
             perf_counter() - started)
    return profile


def start_profile_job(weights, *, benchmark=True):
    """Start the background CPU check once; later calls are no-ops."""
    with _lock:
        if _job["thread"] is not None:
            return _job["thread"]

        def work():
            try:
                _job["profile"] = profile_and_apply(weights, benchmark=benchmark)
            except Exception:
                log.exception("Kiểm tra phần cứng lỗi: dùng cấu hình mặc định theo số nhân")
            finally:
                _done.set()

        _job["thread"] = Thread(target=work, name="hardware-profile", daemon=True)
        _job["thread"].start()
        return _job["thread"]


def current_profile(wait=30.0):
    """The benchmarked profile once ready; the static one if no job ran or it is slow."""
    if _job["thread"] is not None and not _done.wait(wait) and wait > 0 and not _job["timeout_logged"]:
        _job["timeout_logged"] = True
        log.warning("Kiểm tra phần cứng chưa xong sau %.0fs: tạm dùng cấu hình theo số nhân", wait)
    return _job["profile"] or static_profile()


def snapshot():
    """Profile for /api/status without blocking the request."""
    profile = _job["profile"] or static_profile()
    pending = _job["thread"] is not None and not _done.is_set()
    return {**profile.as_dict(), "status": "measuring" if pending else "ready"}

