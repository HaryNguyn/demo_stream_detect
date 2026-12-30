"""Local HTTP UI and background video analysis, independent of Streamlit."""
import math
import csv
import io
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfileobj
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from threading import Condition, Event, Lock, Thread
from time import perf_counter
from urllib.parse import urlsplit

from flask import Flask, Response, abort, jsonify, request, send_file
from werkzeug.exceptions import RequestedRangeNotSatisfiable

from ..video.ip_camera import build_rtsp_url, mask_url, validate_stream_url, validate_webpage_url
from ..setting.settings import get_setting, image_root
from ..setting.read_log import log_video_scan, logged_read, run_id
from ..events.recorder import EvidenceRecorder, image_score, plates_only_rows, unique_results
from ..video.timeline import TrackTimeline
from .preview import PreviewEncoder


log = logging.getLogger(__name__)
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
CSV_FORMULA = re.compile(r"^\s*[=+@-]|^[\t\r\n]")


def csv_safe(value):
    """Prefix spreadsheet formulas so a filename cannot execute in Excel."""
    return "'" + value if isinstance(value, str) and CSV_FORMULA.match(value) else value


def allowed_hosts(bind_host=None):
    """Host names the UI answers to; blocks DNS-rebinding pages.

    VDTC_ALLOWED_HOSTS is a comma-separated list; "*" disables the check.
    """
    configured = get_setting("VDTC_ALLOWED_HOSTS", "")
    if configured.strip() == "*":
        return None
    hosts = set(LOCAL_HOSTS)
    hosts.update(item.strip().lower() for item in configured.split(",") if item.strip())
    if bind_host and bind_host not in {"0.0.0.0", "::"}:
        hosts.add(bind_host.strip("[]").lower())
    return hosts


def _hostname(netloc):
    return (urlsplit(f"//{netloc}").hostname or "").lower()


def create_app(store=None, *, bind_host=None):
    from ..persistence import create_event_store

    app = Flask(__name__, static_folder="static", static_url_path="/static")
    hosts = allowed_hosts(bind_host)

    @app.before_request
    def reject_foreign_requests():
        # No authentication exists, so a page on another origin must not be able
        # to start analyses (CSRF) or read results through DNS rebinding.
        if hosts is not None and _hostname(request.host) not in hosts:
            abort(403)
        if request.method in {"GET", "HEAD", "OPTIONS"}:
            return None
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403)
        origin = request.headers.get("Origin")
        if origin is not None and (origin == "null" or urlsplit(origin).netloc.lower() != request.host.lower()):
            abort(403)
        return None

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.get("/docs", strict_slashes=False)
    def api_docs():
        cdn = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.21.0"
        return f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vehicle AI API</title><link rel="stylesheet" href="{cdn}/swagger-ui.css">
<div id="swagger-ui"><a href="/openapi.yaml">Xem đặc tả OpenAPI</a></div>
<script src="{cdn}/swagger-ui-bundle.js"></script>
<script>if (window.SwaggerUIBundle) SwaggerUIBundle({{
  url: "/openapi.yaml", dom_id: "#swagger-ui", validatorUrl: null
}});</script></html>"""

    @app.get("/openapi.yaml")
    def openapi():
        return app.send_static_file("openapi.yaml")

    app.config["MAX_CONTENT_LENGTH"] = 4 * 1024**3
    # Revalidate static files on each load so a changed app.js/overlay.js is never stale.
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    store = store if store is not None else create_event_store()
    lock = Lock()
    frame_changed = Condition(lock)
    stop_requested = Event()
    frame_lock = Lock()          # serialises /api/analyze-frame inference
    frame_detector = {}          # detector + plate model owned by /api/analyze-frame only
    loaded_models = {}           # keys: config, logo, plate, recognizer — set by run()
    state = {"status": "idle", "frame": 0, "total": 0, "error": "", "camera": "", "revision": 0,
             "diagnostic": {}, "filter_stats": {}, "plates_only": True,
             "hidden_by_plates_only": 0, "video_path": None, "is_file_source": False}
    preview = {"data": None, "tracks": None}
    timeline = {"current": None}  # TrackTimeline of the latest file source, for /api/tracks

    def update(**values):
        with lock:
            state.update(values)

    def run(sources, options, max_seconds, temporary):
        batch = run_id()
        encoder = None
        record_pool = None
        update(_job_started=perf_counter())
        outcome = "error"
        error_message = ""
        try:
            from ..video.capture import stream_source
            from ..setting.config import apply_speed_preset
            from ..video.pipeline import analyze_video
            from ..recognition.loader import prepare_models

            from ..setting.hardware import AUTO_TUNING, current_profile

            config, logo, plate, recognizer = prepare_models(options)
            preset = options.get("speed_preset")
            # "auto" follows the CPU tier measured at startup (see hardware.py).
            profile = current_profile()
            tuning = AUTO_TUNING[profile.tier]
            file_config = replace(config)
            if preset == "auto":
                apply_speed_preset(file_config, tuning["file_preset"])
                file_config.detector_imgsz = tuning["file_detector_imgsz"]
            file_config.detector_frame_stride = (tuning["file_stride"] if preset == "auto"
                                                 else {"fast": 4}.get(preset, 1))
            file_config.preview_fps = min(config.preview_fps, 4)
            scan_files = options.get("file_mode", "scan") == "scan"
            # "fast" keeps the same per-frame bounds, so it is never slower than "auto" on
            # realtime/camera sources (its own preset reads plates at 640 px, 2 cars a frame).
            if (preset in ("auto", "fast") and config.device == "cpu"
                    and (not scan_files or any(is_url for _, _, is_url in sources))):
                # The latest-frame queue already sheds stale frames. Keep every
                # new frame eligible and bound the expensive per-track work.
                live = tuning["live"]
                config = replace(
                    config, detector_imgsz=min(config.detector_imgsz, live["detector_imgsz"]),
                    plate_imgsz=min(config.plate_imgsz, live["plate_imgsz"]),
                    max_recognitions_per_frame=min(config.max_recognitions_per_frame,
                                                   live["max_recognitions_per_frame"]),
                    sample_interval_seconds=max(config.sample_interval_seconds,
                                                live["sample_interval_seconds"]),
                )
            if options.get("live_preview_fps"):
                config = replace(config, preview_fps=int(options["live_preview_fps"]))
            log.info(
                "Phiên nhận diện: %d nguồn, tier=%s (%s), preset=%s, thiết bị=%s | "
                "camera/realtime: detector %dpx, biển %dpx, %d xe/frame, mẫu %.1fs | "
                "file scan: detector %dpx, biển %dpx, stride %d",
                len(sources), profile.tier, profile.tier_source, preset or "custom", config.device,
                config.detector_imgsz, config.plate_imgsz, config.max_recognitions_per_frame,
                config.sample_interval_seconds, file_config.detector_imgsz, file_config.plate_imgsz,
                file_config.detector_frame_stride,
            )
            playback_config = file_config if scan_files and any(not is_url for _, _, is_url in sources) else config
            # Reuse the playback detector settings for interactive frame analysis.
            loaded_models.update(config=playback_config, logo=logo, plate=plate, recognizer=recognizer)
            update(cpu_tier=profile.tier,
                   brand_classes=list(logo.names.values()) if logo is not None else [],
                   plates_only=config.plates_only,
                   hidden_by_plates_only=0)
            recorder = EvidenceRecorder(
                store, image_root(), min_quality=config.min_image_quality,
                min_detection=config.min_evidence_detection, min_ocr=config.min_evidence_ocr,
                top_k=config.evidence_top_k, keep_low_confidence=config.keep_low_confidence,
                config=config,
            )

            def publish_preview(frame, total, data, width, height):
                with frame_changed:
                    preview["data"] = data
                    state.update(frame=frame, total=total, revision=state["revision"] + 1)
                    frame_changed.notify_all()

            # Clean frames are encoded off the decode thread; the browser draws the boxes.
            encoder = PreviewEncoder(publish_preview)

            def frame_ready(frame, total, image):
                encoder.submit(frame, total, image)

            def tracks_ready(snapshot):
                with lock:
                    preview["tracks"] = snapshot
                    current = timeline["current"]
                if current is not None:
                    current.add(snapshot)

            def record_event(row):
                try:
                    recorder.record(row)
                except Exception:
                    log.exception("Không lưu được sự kiện xe %s", row.get("Biển số") or row.get("Track ID"))
                    return
                counts = {"confirmed": 0, "low": 0}
                for result in recorder.recorded.values():
                    counts["low" if result.get("confidence_status") == "low" else "confirmed"] += 1
                update(result_counts=counts, filter_stats=dict(recorder.stats))

            # Saving evidence images and the DB row runs beside the analysis: on the analysis
            # thread a finished vehicle stalled the detector, and realtime playback then dropped
            # frames (a car passing during that stall never got a track).
            record_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="event-record")

            def event_ready(row):
                # Which analysis of which source found it: a seek is only valid in that video.
                with lock:
                    row["run_key"] = state.get("run_key")
                record_pool.submit(record_event, row)

            def diagnostic_ready(info):
                update(diagnostic={
                    key: info.get(key) for key in
                    ("status", "samples", "plate_detections", "accepted_reads", "text", "score", "track_id",
                     "timings_ms", "ocr_batch", "active_tracks", "confirmed_tracks", "frame_size",
                     "detector_boxes", "roi_rejected_this_frame", "vehicle_too_small_this_frame",
                     "recognition_budget_skipped_this_frame", "roi_rejected_tracks", "rejections",
                     "rejection_detail", "thresholds", "hidden_by_recognized_only")
                })

            for index, (camera, source, is_url) in enumerate(sources, 1):
                if stop_requested.is_set():
                    break
                source_started = perf_counter()
                scan = not is_url and scan_files
                source_timeline = None if is_url else TrackTimeline(roi=(file_config if scan else config).roi)
                with lock:
                    timeline["current"] = source_timeline
                    preview["tracks"] = None
                    state["timeline_revision"] = state.get("timeline_revision", 0) + 1
                update(camera=camera, source_index=index, source_count=len(sources), frame=0, total=0,
                       **({"video_path": str(source)} if not is_url else {}),
                       diagnostic={}, is_file_source=not is_url, live_preview=not scan,
                       run_key=f"{batch}:{index}",
                       roi=(file_config if scan else config).roi,
                       _scan_started=source_started if scan else None, _scan_finished=None)
                if is_url:
                    _, source = stream_source(source, webpage=options.get("source_mode") == "webpage")
                is_file = not is_url
                stats = {}
                error_type = None
                try:
                    analyze_video(
                        source, camera, config.vehicle_weights, logo, plate, recognizer,
                        config=file_config if scan else config, max_seconds=0 if is_file else max_seconds,
                        # A file is played by the browser itself (one player, seekable); only
                        # camera streams need server frames.
                        on_frame=frame_ready if is_url else None, on_event=event_ready, collect_results=False,
                        on_progress=(lambda frame, total: update(frame=frame, total=total)) if is_file else None,
                        should_stop=stop_requested.is_set, on_diagnostic=diagnostic_ready,
                        on_stats=stats.update if is_file else None,
                        realtime=not scan, scan=scan,
                        recognized_only=not config.keep_low_confidence,
                        overlay_style="none", on_tracks=tracks_ready,
                    )
                except Exception as error:
                    error_type = type(error).__name__
                    raise
                finally:
                    if source_timeline is not None:
                        source_timeline.finish()
                    if is_file:
                        source_finished = perf_counter()
                        elapsed = source_finished - source_started
                        with lock:
                            frames = stats.get("frames", state["frame"])
                            total = stats.get("total_frames", state["total"])
                            state.update(frame=frames, total=total, _scan_finished=source_finished)
                        stopped = stats.get("finish_reason") == "user_stop" or (
                            not stats and stop_requested.is_set()
                        )
                        log_video_scan({
                            **stats,
                            "run_id": batch, "source_index": index, "filename": camera.partition(" · ")[2],
                            "finished_at": datetime.now(timezone.utc).isoformat(),
                            "status": "error" if error_type else "stopped" if stopped else "done",
                            "error_type": error_type, "frames": frames, "total_frames": total,
                            "elapsed_seconds": round(elapsed, 3),
                            "effective_fps": round(frames / elapsed, 2) if elapsed > 0 else None,
                            "logo_enabled": logo is not None,
                            "speed_preset": preset or "custom", "cpu_tier": profile.tier,
                            "file_mode": "scan" if scan else "realtime",
                            "detector_frame_stride": (file_config if scan else config).detector_frame_stride,
                        })
            outcome = "done"
        except Exception as error:
            error_message = f"{type(error).__name__}: {error}"
        finally:
            if record_pool is not None:
                record_pool.shutdown(wait=True)  # every vehicle is saved before the outcome
            if encoder is not None:
                encoder.close()  # publish the last frame before reporting the outcome
            with lock:
                if outcome == "done" and stop_requested.is_set():
                    outcome = "stopped"
                state.update(status=outcome, error=error_message, _job_finished=perf_counter())

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/camera")
    def camera_page():
        """Camera/stream source settings; saving routes back to the video page."""
        return app.send_static_file("camera.html")

    @app.get("/api/config")
    def config():
        return jsonify(
            ip_cam_url=get_setting("IP_CAM_URL", ""),
            ip_cam_host=get_setting("IP_CAM_HOST", ""),
            ip_cam_port=get_setting("IP_CAM_PORT", "554"),
            ip_cam_user=get_setting("IP_CAM_USER", ""),
            ip_cam_channel=get_setting("IP_CAM_CHANNEL", "1"),
            ip_cam_stream=get_setting("IP_CAM_STREAM", "main"),
            ip_cam_brand=get_setting("IP_CAM_BRAND", "hikvision"),
            ip_cam_path=get_setting("IP_CAM_PATH", ""),
        )

    @app.get("/api/status")
    def status():
        with lock:
            s = dict(state)
            s["has_video"] = bool(s.get("video_path") and Path(str(s["video_path"])).is_file())
            s.pop("video_path", None)  # don't expose filesystem path to client
            s.pop("_temporary", None)
        started, finished = s.pop("_job_started", None), s.pop("_job_finished", None)
        scan_started, scan_finished = s.pop("_scan_started", None), s.pop("_scan_finished", None)
        from ..setting.hardware import snapshot

        s["hardware"] = snapshot()
        now = perf_counter()
        if started is not None:
            s["elapsed_seconds"] = round((finished if finished is not None else now) - started, 3)
        if scan_started is not None and s["frame"]:
            scan_elapsed = (scan_finished if scan_finished is not None else now) - scan_started
            if scan_elapsed > 0:
                fps = s["frame"] / scan_elapsed
                s["effective_fps"] = round(fps, 2)
                if scan_finished is None and s["status"] == "running" and s["total"] > s["frame"]:
                    s["eta_seconds"] = round((s["total"] - s["frame"]) / fps, 1)
        return jsonify(s)

    @app.get("/api/frame")
    def frame():
        from io import BytesIO

        with lock:
            data = preview["data"]
        if data is None:
            abort(404)
        response = send_file(BytesIO(data), mimetype="image/jpeg")
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/video")
    def serve_video():
        """Serve the most-recently uploaded video file with HTTP Range support.

        Range requests are required for the HTML5 <video> element to seek.
        Flask's send_file with conditional=True handles Range automatically
        when the underlying object supports it (a real filesystem path does).
        """
        with lock:
            path = state.get("video_path")
        if not path or not Path(path).is_file():
            abort(404)
        suffix = Path(path).suffix.lower()
        mime_map = {".mp4": "video/mp4", ".avi": "video/x-msvideo",
                    ".mov": "video/quicktime", ".mkv": "video/x-matroska"}
        mimetype = mime_map.get(suffix, "video/mp4")
        try:
            return send_file(path, mimetype=mimetype, conditional=True,
                             max_age=0, as_attachment=False)
        except RequestedRangeNotSatisfiable:
            abort(416)

    @app.get("/api/frame-events")
    def frame_events():
        """Return recognition timestamps for seekbar markers.

        Response: {"events": [{"t": seconds, "plate": "...", "event_id": "..."}]}
        """
        rows = store.recent()
        events = [
            {
                "t": float(row.get("Xuất hiện (giây)") or 0),
                "t_end": float(row.get("Kết thúc (giây)") or 0),
                "plate": row.get("Biển số") or "",
                "event_id": row["event_id"],
                "confidence": row.get("confidence_status", "confirmed"),
            }
            for row in rows
            if row.get("Biển số")
        ]
        return jsonify(events=events)

    @app.post("/api/analyze-frame")
    def analyze_frame_route():
        """Detect vehicles in a single JPEG frame sent by the browser.

        The client captures the current <video> frame via Canvas API and POSTs
        the raw JPEG bytes here.  We run YOLO predict() (no tracker state) and
        plate detection, then return an annotated JPEG for the overlay.
        With ?format=boxes it returns JSON boxes instead (same shape as one
        /api/tracks frame) for the browser to draw on its canvas.

        Returns 503 if no model has been loaded yet.
        Returns 429 if a previous analysis is still running.
        """
        import numpy as np
        import cv2 as _cv2
        from ultralytics import YOLO as _YOLO
        from ..recognition.inference import crop, locate_plate, optional_yolo
        from ..recognition.ocr import read_plate
        from ..core.roi import center_in_roi, draw_roi

        if not loaded_models:
            abort(503)

        image_data = request.get_data()
        if not image_data:
            abort(400)

        nparr = np.frombuffer(image_data, np.uint8)
        frame = _cv2.imdecode(nparr, _cv2.IMREAD_COLOR)
        if frame is None:
            abort(400)

        if not frame_lock.acquire(blocking=False):
            abort(429)   # another frame is being analysed right now
        try:
            cfg = loaded_models["config"]
            # The background analysis owns loaded_models["plate"]; Ultralytics
            # predictors are not thread-safe, so this route loads its own copies.
            plate_weights = cfg.plate_weights if loaded_models.get("plate") is not None else ""
            recognizer = loaded_models.get("recognizer")  # ONNX/torch inference is thread-safe
            plate_count = 0
            reads = []
            boxes, box_info = [], {}  # for ?format=boxes; ids are negative (no tracker)

            key = (cfg.vehicle_weights, plate_weights)
            if key not in frame_detector:
                frame_detector.clear()
                frame_detector[key] = (_YOLO(cfg.vehicle_weights), optional_yolo(plate_weights))
            detector, plate_model = frame_detector[key]
            from ..setting.hardware import ensure_torch_threads
            ensure_torch_threads()
            result = detector.predict(
                frame,
                conf=cfg.detector_confidence,
                classes=list(cfg.vehicle_classes),
                verbose=False,
                imgsz=cfg.detector_imgsz,
                device=cfg.device,
            )[0]

            image = draw_roi(frame.copy(), cfg.roi)
            fh, fw = image.shape[:2]

            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    if not center_in_roi((x1, y1, x2, y2), frame.shape, cfg.roi):
                        continue
                    conf = float(box.conf.item())
                    cls_name = result.names.get(int(box.cls.item()), "?")
                    color = (60, 220, 100)
                    _cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, fw), min(y2, fh)
                    entry = [-(len(boxes) + 1), round(cx1 / fw, 4), round(cy1 / fh, 4),
                             round(cx2 / fw, 4), round(cy2 / fh, 4)]
                    boxes.append(entry)
                    box_info[entry[0]] = {"plate": "", "confirmed": False, "brand": "", "type": cls_name}

                    # Plate detection inside each vehicle crop
                    if plate_model:
                        vimg = frame[max(0, y1):min(fh, y2), max(0, x1):min(fw, x2)]
                        if vimg.size > 0:
                            plate_result = locate_plate(
                                plate_model, vimg,
                                imgsz=cfg.plate_imgsz,
                                confidence=cfg.plate_confidence,
                                lower_fraction=cfg.plate_lower_fraction,
                            )
                            if plate_result:
                                (px1, py1, px2, py2), _ = plate_result
                                plate_count += 1
                                entry += [round((cx1 + px1) / fw, 4), round((cy1 + py1) / fh, 4),
                                          round((cx1 + px2) / fw, 4), round((cy1 + py2) / fh, 4)]
                                plate_crop = crop(vimg, plate_result[0])
                                if recognizer is not None and plate_crop.size:
                                    text, score = read_plate(recognizer, plate_crop)
                                    if text:
                                        reads.append(f"{text} ({score:.0%})")
                                        box_info[entry[0]]["plate"] = text
                                        _cv2.putText(image, text, (max(x1, 0) + int(px1), max(15, max(y1, 0) + int(py1) - 4)),
                                                     _cv2.FONT_HERSHEY_DUPLEX, .7, (0, 220, 255), 2)
                                _cv2.rectangle(
                                    image,
                                    (x1 + int(px1), y1 + int(py1)),
                                    (x1 + int(px2), y1 + int(py2)),
                                    (0, 180, 255), 2,
                                )

                    label = f"{cls_name} {conf:.0%}"
                    label_y = max(y1 - 6, 14)
                    _cv2.putText(image, label, (x1, label_y),
                                 _cv2.FONT_HERSHEY_DUPLEX, 0.5, color, 1, _cv2.LINE_AA)
        finally:
            frame_lock.release()

        status = ("read" if reads else "detector-off" if plate_model is None
                  else "no-plate" if not plate_count else "ocr-off" if recognizer is None else "unread")
        if request.args.get("format") == "boxes":
            resp = jsonify(boxes=boxes, tracks={str(key): value for key, value in box_info.items()},
                           reads=reads, status=status, roi=cfg.roi)
            resp.headers["Cache-Control"] = "no-store"
            return resp
        ok, encoded = _cv2.imencode(".jpg", image, [_cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            abort(500)
        resp = Response(encoded.tobytes(), mimetype="image/jpeg")
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Plate-Reads"] = ", ".join(reads)
        resp.headers["X-Plate-Status"] = status
        return resp

    @app.get("/api/events")
    def events():
        rows = recognized_events()
        for row in rows:
            row["image_scores"] = {kind: image_score(row, kind) for kind in ("detected", "plate")}
            row["photos"] = {
                kind: f"/api/events/{row['event_id']}/images/{kind}?q={row['image_scores'][kind]:.6f}"
                for kind in ("detected", "plate")
                if (row.get("images") or {}).get(kind)
            }
            row["photo_candidates"] = {
                kind: [
                    {"url": f"/api/events/{row['event_id']}/images/{kind}?index={index}&q={item.get('quality_score', 0):.6f}",
                     "quality_score": item.get("quality_score", 0),
                     "ocr_score": item.get("ocr_score", 0), "quality_factors": item.get("quality_factors", {})}
                    for index, item in enumerate((row.get("images") or {}).get(kind, []))
                ]
                for kind in ("detected", "plate")
            }
            row.pop("images", None)
        # The page polls this list; an unchanged list costs a 304 instead of the whole body.
        response = jsonify(rows)
        response.add_etag()
        return response.make_conditional(request)

    @app.get("/api/events.csv")
    def export_csv():
        rows = recognized_events()
        if request.args.get("format") == "plate":
            buffer = io.StringIO()
            writer = csv.writer(buffer, quoting=csv.QUOTE_ALL)
            writer.writerow(["Tên tệp", "Biển chuẩn", "Biển OCR", "Kết quả",
                             "Điểm detect biển (0–1)", "Điểm OCR (0–1)", "Biến thể OCR",
                             "ms máy chủ", "Lỗi"])
            for row in rows:
                source = re.sub(r"^\d+ · ", "", row.get("Camera") or "")
                plate = row.get("Biển số") or ""
                samples = (row.get("images") or {}).get("plate", [])
                best = max((sample for sample in samples if sample.get("recognized_plate") == plate),
                           key=lambda sample: sample.get("ocr_score", 0), default={})
                status = "Cần xác nhận" if row.get("confidence_status") == "low" else "Thiếu nhãn"
                values = [source, "", plate, status, best.get("detection_score"),
                          row.get("Điểm biển"), "", "", ""]
                writer.writerow(csv_safe(value) for value in values)
            return send_file(io.BytesIO(buffer.getvalue().encode("utf-8-sig")), mimetype="text/csv",
                             as_attachment=True, download_name="ket-qua-nhan-dien-video.csv")
        fields = ["Camera", "Track ID", "Biển số", "Loại xe", "Hãng", "Điểm hãng",
                  "Điểm biển", "confidence_status", "Xuất hiện (giây)", "Kết thúc (giây)",
                  "rejection_reasons", "event_id", "recorded_at"]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: csv_safe(value) for key, value in {
                    **row,
                    "rejection_reasons": json.dumps(row.get("rejection_reasons") or {}, ensure_ascii=False),
                }.items()
            })
        return send_file(io.BytesIO(buffer.getvalue().encode("utf-8-sig")), mimetype="text/csv",
                         as_attachment=True, download_name="ket_qua_xe.csv")

    def recognized_events():
        with lock:
            plates_only = bool(state["plates_only"])
        rows = unique_results(store.recent())
        if not plates_only:
            return rows
        # Expose only rows with an actual plate string, same meaning as
        # analyze_video(recognized_only=True). Unread rows stay in the store so
        # their votes can still merge into a later confirmation.
        visible = plates_only_rows(rows)
        with lock:
            state["hidden_by_plates_only"] = len(rows) - len(visible)
        return visible

    @app.get("/api/stream")
    def video_stream():
        def chunks():
            last_revision = -1
            while True:
                with frame_changed:
                    frame_changed.wait_for(
                        lambda: state["revision"] != last_revision and preview["data"] is not None,
                        timeout=1,
                    )
                    data = preview["data"]
                    current = state["revision"]
                    if data is None or current == last_revision:
                        if state["status"] not in {"running", "stopping"}:
                            return
                        continue
                    last_revision = current
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
        return Response(chunks(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/live")
    def live_stream():
        """Clean JPEG frames, each with the newest boxes in an X-Tracks header.

        The browser reads this with fetch(), shows each frame on a canvas and
        draws the boxes itself, so frames and boxes stay in one ordered stream.
        """
        def chunks():
            last_revision = -1
            while True:
                with frame_changed:
                    frame_changed.wait_for(
                        lambda: state["revision"] != last_revision and preview["data"] is not None,
                        timeout=1,
                    )
                    data, tracks = preview["data"], preview["tracks"]
                    current, frame = state["revision"], state["frame"]
                    if data is None or current == last_revision:
                        if state["status"] not in {"running", "stopping"}:
                            return
                        continue
                    last_revision = current
                # ensure_ascii keeps Vietnamese labels valid in an HTTP header.
                header = json.dumps(tracks or {}, ensure_ascii=True, separators=(",", ":"))
                # on_frame counts frames from 1; track snapshots use 0-based frame indexes.
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nX-Frame: " + str(max(frame - 1, 0)).encode()
                       + b"\r\nX-Tracks: " + header.encode("ascii")
                       + b"\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
        return Response(chunks(), mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/tracks")
    def tracks_timeline():
        """Boxes of every analyzed frame of the latest file source, for playback overlays."""
        with lock:
            current, revision = timeline["current"], state.get("timeline_revision", 0)
        if current is None:
            return jsonify(error="Chưa có dữ liệu box cho video."), 404
        try:
            since = int(request.args.get("since", -1))
        except ValueError:
            return jsonify(error="since phải là số nguyên."), 400
        return jsonify(revision=revision, **current.to_dict(since))

    @app.get("/api/events/<event_id>/images/<kind>")
    def image(event_id, kind):
        if kind not in ("detected", "plate"):
            abort(404)
        row = store.get(event_id)
        if row is None:
            abort(404)
        candidates = (row.get("images") or {}).get(kind, [])
        if "index" in request.args:
            try:
                index = int(request.args["index"])
                if index < 0 or index >= len(candidates):
                    abort(404)
                candidates = [candidates[index]]
            except ValueError:
                abort(400)
        else:
            candidates = sorted(candidates, key=lambda item: item.get("quality_score", 0), reverse=True)
        for item in candidates:
            path = Path(item["path"]).resolve()
            if path.is_relative_to(image_root().resolve()) and path.is_file():
                # Read into memory first: send_file(path) keeps the file handle open
                # until the client finishes the response, which blocks evidence
                # cleanup with WinError 32 on Windows when the gallery is polling.
                return send_file(
                    io.BytesIO(path.read_bytes()), mimetype="image/jpeg",
                    as_attachment=request.args.get("download") == "1",
                    download_name=f"{event_id}_{kind}.jpg",
                )
        abort(404)

    @app.post("/api/stop")
    def stop():
        with lock:
            if state["status"] in {"running", "stopping"}:
                stop_requested.set()
                state["status"] = "stopping"
            return jsonify(status=state["status"])

    @app.post("/api/analyze")
    def analyze():
        uploads = [item for item in request.files.getlist("video") if item.filename]
        url = request.form.get("url", "").strip()
        options = {key: value.strip() for key, value in request.form.items()}
        if options.get("live_preview_fps") and options["live_preview_fps"] not in {"15", "30", "60"}:
            return jsonify(error="FPS hiển thị phải là 15, 30 hoặc 60."), 400
        if "roi_points" in options:
            from ..core.roi import validate_roi
            try:
                options["roi_points"] = validate_roi(json.loads(options["roi_points"]))
            except (ValueError, TypeError, OverflowError) as error:
                return jsonify(error=f"ROI không hợp lệ: {error}"), 400
        if options.get("file_mode", "scan") not in {"scan", "realtime"}:
            return jsonify(error="Chế độ chạy video không hợp lệ."), 400
        if options.get("ip_cam_host"):
            try:
                url = build_rtsp_url(
                    options["ip_cam_host"], username=options.get("ip_cam_user", ""),
                    password=options.get("ip_cam_password", ""),
                    port=options.get("ip_cam_port", 554), channel=options.get("ip_cam_channel", 1),
                    stream=options.get("ip_cam_stream", "main"), brand=options.get("ip_cam_brand", "hikvision"),
                    path=options.get("ip_cam_path", ""),
                )
            except ValueError as error:
                return jsonify(error=str(error)), 400
            options["source_mode"] = "auto"
        if url:
            try:
                url = (validate_webpage_url(url) if options.get("source_mode") == "webpage"
                       else validate_stream_url(url))
            except ValueError as error:
                return jsonify(error=str(error)), 400
        try:
            from ..recognition.loader import validate_model_paths
            options = validate_model_paths(options)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        try:
            max_seconds = float(request.form.get("max_seconds", "60")) if url else 0
            if not math.isfinite(max_seconds) or max_seconds < 0:
                raise ValueError
        except ValueError:
            return jsonify(error="Thời lượng phải là số hữu hạn không âm."), 400
        if not uploads and not url:
            return jsonify(error="Hãy chọn video hoặc nhập URL."), 400
        with lock:
            if state["status"] in {"running", "stopping"}:
                return jsonify(error="Một video đang được xử lý."), 409
            # Clean up the previous session's temporary directory now that a new
            # session is starting and /api/video is about to point elsewhere.
            old_temporary = state.get("_temporary")
            stop_requested.clear()
            state.update(status="running", frame=0, total=0, error="", revision=0)
            state.update(_job_started=None, _job_finished=None, _scan_started=None, _scan_finished=None)
            state.update(diagnostic={}, source_index=0, source_count=len(uploads) + bool(url), run_key=None)
            state["result_counts"] = {"confirmed": 0, "low": 0}
            state["filter_stats"] = {}
            state["video_path"] = None
            state["is_file_source"] = bool(uploads)
            state["live_preview"] = not uploads or options.get("file_mode") == "realtime"
            state["_temporary"] = None
            preview["data"] = None
            preview["tracks"] = None
            timeline["current"] = None
        if old_temporary is not None:
            try:
                old_temporary.cleanup()
            except Exception:
                pass
        temporary = None
        try:
            sources = []
            if uploads:
                temporary = TemporaryDirectory()
                for index, uploaded in enumerate(uploads, 1):
                    suffix = Path(uploaded.filename).suffix.lower()
                    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
                        raise ValueError("Định dạng video không được hỗ trợ.")
                    source = Path(temporary.name) / f"video{index}{suffix}"
                    uploaded.save(source)
                    sources.append((f"{index} · {uploaded.filename}", source, False))
                # Persist the first uploaded file for /api/video rewinding.
                # (multi-file: expose the first; seeking within others is not supported)
                with lock:
                    state["video_path"] = str(sources[0][1])
                    state["_temporary"] = temporary
            if url:
                sources.append((f"{len(sources) + 1} · {mask_url(url)}", url, True))
            update(camera=sources[0][0])
            Thread(
                target=run, args=(sources, options, max_seconds, temporary), daemon=True,
            ).start()
        except Exception as error:
            if temporary is not None:
                try:
                    temporary.cleanup()
                except Exception:
                    pass
            update(status="error", error=str(error))
            return jsonify(error=str(error)), 400
        return jsonify(status="running"), 202

    # Still-image page. These routes use plate_image's own model cache and lock;
    # they never read or modify the video state, preview, stop event or store.
    @app.get("/plate")
    def plate_page():
        return app.send_static_file("plate.html")

    @app.get("/dashboard")
    def dashboard_page():
        return app.send_static_file("dashboard.html")

    def dashboard_data(run, source=None):
        """Statistics of one image run and one video source (newest of each by default)."""
        from ..ml import dashboard as stats
        from ..setting.settings import project_dir

        logs = project_dir() / "runtime" / "read_logs"
        runs = stats.image_runs(logs)
        run = run or (runs[0]["run_id"] if runs else None)
        image = None
        if run:
            rows = stats.read_rows(logs / f"{run}.jsonl")
            truth_path = logs / f"{run}.truth.json"
            labels = json.loads(truth_path.read_text(encoding="utf-8")) if truth_path.is_file() else []
            image = {"run_id": run, "truth_labels": len(labels),
                     **stats.image_summary(rows, stats.match_truth(rows, labels))}
        events = unique_results(store.recent(1000))
        cameras = list(dict.fromkeys(str(event.get("Camera") or "") for event in events))
        sources = [{"key": stats.source_key(camera), "name": camera,
                    "vehicles": sum(1 for event in events if str(event.get("Camera") or "") == camera)}
                   for camera in cameras]
        chosen = next((item for item in sources if item["key"] == source), sources[0] if sources else None)
        scans = stats.read_rows(logs / stats.VIDEO_LOG)
        video = {"source": chosen and chosen["key"], "truth": None}
        if chosen:
            events = [event for event in events if str(event.get("Camera") or "") == chosen["name"]]
            # Camera labels look like "1 · file.mp4"; scans log the file name.
            filename = chosen["name"].split(" · ", 1)[-1]
            scans = [scan for scan in scans if scan.get("filename") == filename] or scans
            answers = video_truths(logs).get(chosen["key"])
            if answers:
                video["truth"] = {"labels": len(answers), **stats.video_accuracy(events, answers)}
        video.update(stats.video_summary(scans, events))
        return {"runs": runs, "image": image, "video": video, "sources": sources}

    def video_truths(logs):
        from ..ml.dashboard import VIDEO_TRUTH

        path = logs / VIDEO_TRUTH
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (OSError, ValueError):
            return {}

    @app.get("/api/dashboard")
    def dashboard_api():
        from ..ml.dashboard import valid_run_id

        requested = request.args.get("run")
        run = valid_run_id(requested) if requested else None
        if requested and run is None:
            return jsonify(error="Mã lượt chạy không hợp lệ."), 400
        return jsonify(dashboard_data(run, request.args.get("source")))

    @app.post("/api/dashboard/video-truth")
    def dashboard_video_truth():
        """Save the answer Excel (PLATE_NUMBER, optional TIME_STAMP_IN) for one video source."""
        from zipfile import BadZipFile

        from ..ml.dashboard import VIDEO_TRUTH, source_key
        from ..ml.excel_truth import read_excel_truth
        from ..setting.settings import project_dir

        source = request.args.get("source", "")
        cameras = {source_key(str(event.get("Camera") or "")) for event in unique_results(store.recent(1000))}
        if source not in cameras:
            return jsonify(error="Không tìm thấy nguồn video trong kết quả hiện có."), 404
        upload = request.files.get("file")
        if not upload or Path(upload.filename or "").suffix.lower() != ".xlsx":
            return jsonify(error="Hãy chọn tệp Excel .xlsx."), 400
        try:
            labels = read_excel_truth(upload.stream)
        except (ValueError, BadZipFile, KeyError) as error:
            return jsonify(error=str(error)), 400
        logs = project_dir() / "runtime" / "read_logs"
        truths = video_truths(logs)
        truths[source] = labels
        logs.mkdir(parents=True, exist_ok=True)
        (logs / VIDEO_TRUTH).write_text(json.dumps(truths, ensure_ascii=False), encoding="utf-8")
        return jsonify(dashboard_data(None, source))

    @app.post("/api/dashboard/truth")
    def dashboard_truth():
        """Save Excel ground truth (PLATE_NUMBER + FILENAME or TICKET_ID) for an image run."""
        from zipfile import BadZipFile

        from ..ml.dashboard import valid_run_id
        from ..ml.excel_truth import read_excel_truth
        from ..setting.settings import project_dir

        run = valid_run_id(request.args.get("run"))
        logs = project_dir() / "runtime" / "read_logs"
        if run is None or not (logs / f"{run}.jsonl").is_file():
            return jsonify(error="Không tìm thấy lượt chạy ảnh."), 404
        upload = request.files.get("file")
        if not upload or Path(upload.filename or "").suffix.lower() != ".xlsx":
            return jsonify(error="Hãy chọn tệp Excel .xlsx."), 400
        try:
            labels = read_excel_truth(upload.stream)
        except (ValueError, BadZipFile, KeyError) as error:
            return jsonify(error=str(error)), 400
        (logs / f"{run}.truth.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
        return jsonify(dashboard_data(run))

    @app.post("/api/plate/truth")
    def excel_truth():
        from ..ml.excel_truth import read_excel_truth
        from zipfile import BadZipFile

        upload = request.files.get("file")
        if not upload or Path(upload.filename or "").suffix.lower() != ".xlsx":
            return jsonify(error="Hãy chọn tệp Excel .xlsx."), 400
        try:
            return jsonify(rows=read_excel_truth(upload.stream))
        except (ValueError, BadZipFile, KeyError) as error:
            return jsonify(error=str(error)), 400

    @app.get("/api/plate/config")
    def plate_config():
        from ..image.plate_reader import DEFAULT_OPTIONS

        paths = {name: DEFAULT_OPTIONS[name] for name in ("config", "plate_weights", "ocr_weights", "ocr_config")}
        return jsonify(defaults=DEFAULT_OPTIONS, buffered_upload_stream=True,
                       available={name: Path(path).is_file() for name, path in paths.items()})

    @app.post("/api/plate/recognize")
    def recognize_plate_image():
        from ..image.plate_reader import recognize_image

        uploads = [item for item in request.files.getlist("image") if item and item.filename]
        if not uploads:
            return jsonify(error="Hãy chọn ít nhất một ảnh."), 400
        allowed = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for item in uploads:
            if Path(item.filename).suffix.lower() not in allowed:
                return jsonify(error=f"Định dạng ảnh không được hỗ trợ: {item.filename}"), 400
        options = {key: value.strip() for key, value in request.form.items()}
        try:
            from ..recognition.loader import validate_model_paths
            options = validate_model_paths(options)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        preview_mode = options.pop("preview", "")
        preview_args = {"preview": preview_mode} if preview_mode in {"crop", "none"} else {}
        batch = run_id(options.pop("run_id", None))
        def recognize_file(filename, read):
            try:
                result = logged_read(batch, filename, lambda: recognize_image(
                    read(), options, **preview_args,
                ), input_kind=options.get("input_kind", "auto"))
                return {**result, "filename": filename}
            except (ValueError, FileNotFoundError) as error:
                return {"filename": filename, "error": str(error)}
            except Exception as error:
                return {"filename": filename, "error": f"{type(error).__name__}: {error}"}

        if request.accept_mimetypes.best == "application/x-ndjson":
            # The response iterator can outlive Flask's multipart upload streams.
            spool = SpooledTemporaryFile(max_size=4 * 1024 * 1024)
            sizes = []
            try:
                for item in uploads:
                    start = spool.tell()
                    copyfileobj(item.stream, spool)
                    sizes.append((item.filename, spool.tell() - start))
                spool.seek(0)
            except BaseException:
                spool.close()
                raise

            def lines():
                with spool:
                    for filename, size in sizes:
                        payload = spool.read(size)
                        row = recognize_file(filename, lambda: payload)
                        yield json.dumps(row, ensure_ascii=False) + "\n"

            response = Response(lines(), mimetype="application/x-ndjson",
                                headers={"X-Accel-Buffering": "no", "X-Read-Run": batch})
            response.call_on_close(spool.close)
            return response
        response = jsonify(results=[recognize_file(item.filename, item.read) for item in uploads])
        response.headers["X-Read-Run"] = batch
        return response

    return app
