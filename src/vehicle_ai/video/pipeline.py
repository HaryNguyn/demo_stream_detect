"""Video orchestration. No Streamlit or database dependency."""
import math
from contextlib import closing
from copy import copy
from threading import Lock
from time import monotonic, perf_counter

import cv2
from ultralytics import YOLO

from .capture import open_capture
from ..setting.config import PipelineConfig
from ..recognition.overlay import draw_anpr_preview, draw_recognition
from .session import RecognitionSession
from .playback import PlaybackProgress, realtime_frames, scan_frames
from ..core.roi import draw_roi
from .timeline import frame_snapshot


def analyze_video(path, camera, vehicle_weights, logo_model=None, plate_model=None,
                  recognizer=None, on_frame=None, on_event=None, max_seconds=0,
                  collect_results=True, on_diagnostic=None, *, config=None, source_id=None, on_stats=None,
                  should_stop=None, realtime=False, scan=False, recognized_only=False, overlay_style="vehicle",
                  on_progress=None, on_tracks=None):
    """Run recognition over one source.

    overlay_style "none" passes clean frames to on_frame; the caller draws boxes
    from on_tracks(snapshot), which receives the boxes of every analyzed frame.
    """
    if not math.isfinite(max_seconds) or max_seconds < 0:
        raise ValueError("max_seconds phải không âm và hữu hạn.")
    config = config or PipelineConfig(vehicle_weights=vehicle_weights)
    if should_stop and should_stop():
        return []
    detector = YOLO(config.vehicle_weights)
    session = RecognitionSession(
        detector, config, camera, source_id=source_id,
        logo_model=logo_model, plate_model=plate_model, recognizer=recognizer,
        # Live playback: plate recognition runs beside tracking so boxes keep up.
        async_recognition=realtime,
    )
    completed = []
    pipeline_diagnostics = {"hidden_by_recognized_only": 0}

    def publish(rows):
        for row in rows:
            if recognized_only and not str(row.get("Biển số") or "").strip():
                pipeline_diagnostics["hidden_by_recognized_only"] += 1
                continue
            if on_event:
                on_event(row)
            if collect_results:
                completed.append(row)

    def emit_diagnostics():
        if not on_diagnostic:
            return
        info = dict(session.diagnostics)
        info.update(pipeline_diagnostics)
        on_diagnostic(info)

    plate_anchors = {}  # keeps each plate on its vehicle between plate detections
    track_infos = {}    # last plate/brand/type per track while recognition holds the lock

    def emit_tracks(frame_index, timestamp, frame):
        if on_tracks:
            on_tracks(frame_snapshot(frame_index, timestamp, session.last_result, session.tracks,
                                     frame.shape, config.roi, plate_anchors,
                                     lock=session.lock if realtime else None, info_cache=track_infos))

    capture = open_capture(path)
    last_frame = None
    try:
        if not capture.isOpened():
            raise ValueError("Không mở được video. Kiểm tra nguồn và codec.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(count) if math.isfinite(count) and count > 0 else 0
        index = 0
        analyzed_frames = 0
        stopped = False
        if realtime:
            progress = PlaybackProgress()
            overlay_lock = Lock()
            overlay = None
            # Schedule by source frame number: a slightly early frame at 30 Hz
            # should not be dropped when the display target is also 30 Hz.
            preview_step = max(1.0, fps / config.preview_fps)
            next_preview_frame = 1.0
            session.warm_up(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 640,
                            capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

            def preview_frame(number, frame_total, frame):
                nonlocal next_preview_frame
                if not on_frame or number < next_preview_frame:
                    return
                next_preview_frame += (1 + math.floor((number - next_preview_frame) / preview_step)) * preview_step
                if overlay_style == "none":
                    on_frame(number, frame_total, frame)  # boxes are drawn by the browser
                    return
                with overlay_lock:
                    snapshot = overlay
                if overlay_style == "anpr":
                    image = draw_anpr_preview(
                        frame, snapshot[0] if snapshot else None, snapshot[1] if snapshot else {},
                        config.roi, inference_fps=snapshot[2] if snapshot else 0.0,
                    )
                else:
                    image = (draw_recognition(snapshot[0], snapshot[1], config.roi, frame=frame)
                             if snapshot is not None else draw_roi(frame.copy(), config.roi))
                on_frame(number, frame_total, image)

            with closing(realtime_frames(
                capture, fps, total, max_seconds, preview_frame, should_stop,
                frame_stride=config.detector_frame_stride, progress=progress,
            )) as frames:
                for frame_index, frame in frames:
                    last_frame = frame
                    started = perf_counter()
                    publish(session.feed(frame, frame_index / fps))
                    analyzed_frames += 1
                    inference_fps = 1 / max(perf_counter() - started, 1e-6)
                    emit_tracks(frame_index, frame_index / fps, frame)
                    if on_progress:
                        on_progress(progress.frames_read, total)
                    if overlay_style == "none":
                        if on_diagnostic:
                            emit_diagnostics()
                        continue
                    # Preview reads an independent snapshot while OCR updates live tracks;
                    # if recognition holds the session lock, keep the previous track copies.
                    tracks = overlay[1] if overlay else {}
                    if session.lock.acquire(blocking=False):
                        try:
                            tracks = {}
                            for track_id, vehicle in session.tracks.items():
                                frozen = copy(vehicle)
                                frozen.plates = {text: list(scores) for text, scores in vehicle.plates.items()}
                                tracks[track_id] = frozen
                        finally:
                            session.lock.release()
                    with overlay_lock:
                        overlay = (session.last_result.cpu(), tracks, inference_fps)
                    if on_diagnostic:
                        emit_diagnostics()
            index = progress.frames_read
            stopped = bool(should_stop and should_stop())
        else:
            # --- scan mode: dedicated decode thread + inference on caller thread ---
            if scan:
                progress = PlaybackProgress()
                next_preview = -math.inf

                with closing(scan_frames(
                    capture, fps, total, max_seconds, should_stop,
                    frame_stride=config.detector_frame_stride,
                    queue_size=config.scan_queue_size,
                    progress=progress,
                )) as frames:
                    for frame_index, frame in frames:
                        last_frame = frame
                        publish(session.feed(frame, frame_index / fps))
                        analyzed_frames += 1
                        emit_tracks(frame_index, frame_index / fps, frame)
                        if monotonic() >= next_preview:
                            next_preview = monotonic() + 1.0 / config.preview_fps
                            if on_progress:
                                on_progress(frame_index + 1, total)
                            if on_frame:
                                on_frame(frame_index + 1, total,
                                         draw_recognition(session.last_result, session.tracks, config.roi))
                            emit_diagnostics()
                index = progress.frames_read
                stopped = bool(should_stop and should_stop())
            # --- legacy sequential mode ---
            else:
                while not max_seconds or index / fps < max_seconds:
                    if should_stop and should_stop():
                        stopped = True
                        break
                    ok, frame = capture.read()
                    if not ok:
                        break
                    last_frame = frame
                    if index % config.detector_frame_stride == 0:
                        publish(session.feed(frame, index / fps))
                        analyzed_frames += 1
                        emit_tracks(index, index / fps, frame)
                    if on_frame and index % 10 == 0:
                        on_frame(index + 1, total, draw_recognition(session.last_result, session.tracks, config.roi))
                    if on_diagnostic and index % 10 == 0:
                        emit_diagnostics()
                    index += 1
        if index == 0 and not stopped:
            detail = capture.error_text() if hasattr(capture, "error_text") else ""
            raise ValueError(f"Video không có khung hình đọc được. {detail}")
        reason = "duration_limit" if max_seconds and index / fps >= max_seconds else "end_of_source"
        if stopped:
            reason = "user_stop"
        publish(session.finalize(reason))
        if on_stats:
            stats = {
                "frames": index, "source_fps": fps, "content_seconds": index / fps,
                "analyzed_frames": analyzed_frames, "total_frames": total,
                "finish_reason": reason,
                "unprocessed_eligible_frames": (
                    progress.frames_eligible - analyzed_frames
                    if realtime or scan else 0
                ),
            }
            shape = getattr(last_frame, "shape", None)
            if shape is not None and len(shape) >= 2:
                stats["frame_size"] = f"{shape[1]}x{shape[0]}"
            on_stats(stats)
        if on_diagnostic:
            emit_diagnostics()
    finally:
        capture.release()
    return completed
