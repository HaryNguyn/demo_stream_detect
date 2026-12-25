"""Clock-paced preview with a bounded, latest-frame queue for inference.

Also provides scan_frames() for maximum-throughput offline processing that
replaces the main thread with a dedicated decode thread and a shared queue.
"""
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic


@dataclass
class PlaybackProgress:
    frames_read: int = 0
    frames_eligible: int = 0


def realtime_frames(capture, fps, total, max_seconds, on_frame, should_stop=None, *,
                    frame_stride=1, progress=None):
    if progress is None:
        progress = PlaybackProgress()
    pending = Queue(maxsize=1)
    finished = Event()
    cancelled = Event()
    errors = []

    def stopped():
        return cancelled.is_set() or (should_stop and should_stop())

    def produce():
        try:
            start = None
            index = 0
            while not stopped() and (not max_seconds or index / fps < max_seconds):
                delay = start + index / fps - monotonic() if start is not None else 0
                while delay > 0 and not stopped():
                    cancelled.wait(min(delay, 0.05))
                    delay = start + index / fps - monotonic()
                if stopped():
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                if start is None:
                    # Connection/model warmup must not become a playback backlog.
                    start = monotonic()
                progress.frames_read += 1
                # Only frames eligible for inference can replace a pending inference frame.
                if index % frame_stride == 0:
                    progress.frames_eligible += 1
                    try:
                        pending.put_nowait((index, frame))
                    except Full:
                        try:
                            pending.get_nowait()
                        except Empty:
                            pass
                        pending.put_nowait((index, frame))
                # Skip stale preview frames if decoding/encoding falls behind.
                if on_frame and index >= int((monotonic() - start) * fps) - 1:
                    on_frame(index + 1, total, frame)
                index += 1
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    worker = Thread(target=produce, daemon=True)
    worker.start()
    try:
        while not stopped():
            try:
                yield pending.get(timeout=0.05)
            except Empty:
                if finished.is_set():
                    break
        if errors:
            raise errors[0]
    finally:
        cancelled.set()
        worker.join()


def scan_frames(capture, fps, total, max_seconds, should_stop=None, *,
                frame_stride=1, queue_size=4, progress=None):
    """Yield (frame_index, frame) as fast as the decoder allows.

    Unlike realtime_frames, there is no wall-clock pacing: the decode thread
    runs at full speed and fills a bounded queue.  The inference caller drains
    the queue at its own pace.  Every eligible frame is delivered — none are
    silently dropped because the clock moved on.

    Args:
        capture:      OpenCV-compatible capture object (file or FfmpegStreamCapture).
        fps:          Source frame rate used only for max_seconds calculation.
        total:        Total frame count (0 if unknown).
        max_seconds:  Stop after this many source-seconds (0 = no limit).
        should_stop:  Optional callable returning True to cancel early.
        frame_stride: Yield only every Nth frame for inference (others skipped).
        queue_size:   Max frames buffered between decoder and caller.
        progress:     Optional PlaybackProgress to track frames_read / frames_eligible.
    """
    if progress is None:
        progress = PlaybackProgress()
    pending: Queue = Queue(maxsize=queue_size)
    finished = Event()
    cancelled = Event()
    errors = []

    def stopped():
        return cancelled.is_set() or (should_stop and should_stop())

    def produce():
        try:
            index = 0
            grab = getattr(capture, "grab", None)
            while not stopped() and (not max_seconds or index / max(fps, 1) < max_seconds):
                eligible = index % frame_stride == 0
                if not eligible and grab is not None:
                    # Advance the decoder without converting an unused frame to BGR.
                    ok = grab()
                else:
                    ok, frame = capture.read()
                if not ok:
                    break
                progress.frames_read += 1
                if eligible:
                    progress.frames_eligible += 1
                    # Block until there is room — do NOT drop frames like realtime_frames.
                    while not stopped():
                        try:
                            pending.put((index, frame), timeout=0.05)
                            break
                        except Full:
                            continue
                index += 1
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    worker = Thread(target=produce, daemon=True)
    worker.start()
    try:
        while not stopped():
            try:
                yield pending.get(timeout=0.05)
            except Empty:
                if finished.is_set() and pending.empty():
                    break
        if errors:
            raise errors[0]
    finally:
        cancelled.set()
        worker.join()
