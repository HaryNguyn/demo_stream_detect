"""Local Flask API, browser UI, and application settings."""

import csv
import json
import os
import tempfile
import threading
import time
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from event_store_stub import EventStoreStub

from vehicle_ai.setting.config import PipelineConfig
from vehicle_ai.setting.settings import get_setting, project_dir
from vehicle_ai.web.app import create_app


def medium_profile(tier="medium"):
    from vehicle_ai.setting.hardware import HardwareProfile

    return HardwareProfile("Test CPU", 8, 4, "AVX2", 16.0, 100.0, tier, "benchmark", 3, 3, 1920, 1080)


class LocalWebTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = EventStoreStub()
        self.client = create_app(self.store).test_client()
        # Pin the CPU tier: "auto" tuning must not depend on the machine running the tests.
        tier = patch("vehicle_ai.setting.hardware.current_profile", return_value=medium_profile())
        tier.start()
        self.addCleanup(tier.stop)

    def test_auto_preset_follows_cpu_tier(self):
        from vehicle_ai.setting.hardware import AUTO_TUNING

        captured = {}
        for tier in ("low", "high"):
            with patch("vehicle_ai.web.app.Thread") as thread:
                self.client.post("/api/analyze", data={
                    "video": (BytesIO(b"video"), "sample.mp4"), "speed_preset": "auto",
                })
            worker = thread.call_args.kwargs
            with (
                patch("vehicle_ai.setting.hardware.current_profile", return_value=medium_profile(tier=tier)),
                patch("vehicle_ai.recognition.loader.prepare_models",
                      return_value=(PipelineConfig(vehicle_weights="v"), None, None, None)),
                patch("vehicle_ai.video.pipeline.analyze_video",
                      side_effect=lambda *a, **k: captured.__setitem__(tier, k["config"])),
                patch("vehicle_ai.web.app.log_video_scan"),
                self.assertLogs("vehicle_ai.web.app", "INFO") as logs,
            ):
                worker["target"](*worker["args"])
            session_log = "\n".join(logs.output)
            self.assertIn(f"Phiên nhận diện: 1 nguồn, tier={tier} (benchmark), preset=auto", session_log)
            self.assertIn(f"stride {AUTO_TUNING[tier]['file_stride']}", session_log)
            self.assertEqual(captured[tier].detector_frame_stride, AUTO_TUNING[tier]["file_stride"])
        self.assertLess(captured["low"].detector_imgsz, captured["high"].detector_imgsz)
        self.assertEqual(self.client.get("/api/status").json["cpu_tier"], "high")
        self.assertIn("tier", self.client.get("/api/status").json["hardware"])

    def test_camera_settings_live_on_their_own_page(self):
        with self.client.get("/camera") as response:
            self.assertEqual(response.status_code, 200)
            page = response.get_data(as_text=True)
        for field in ("ip_cam_host", "ip_cam_password", "ip_cam_brand", 'name="url"', "source_mode"):
            self.assertIn(field, page)
        self.assertIn("/static/camera-source.js", page)
        with self.client.get("/") as response:
            video_page = response.get_data(as_text=True)
        self.assertIn('href="/camera"', video_page)
        self.assertIn("/static/camera-source.js", video_page)
        # The video page only carries the chosen camera as hidden fields for /api/analyze.
        self.assertIn('<input type="hidden" name="ip_cam_password">', video_page)
        self.assertNotIn('type="password"', video_page)
        for script in ("camera.js", "camera-source.js"):
            with self.client.get(f"/static/{script}") as response:
                self.assertEqual(response.status_code, 200)

    def test_page_and_empty_status(self):
        for url in ("/", "/static/app.js"):
            with self.client.get(url) as response:
                self.assertEqual(response.status_code, 200)
                if url == "/":
                    self.assertIn('name="plate_confidence"', response.get_data(as_text=True))
        self.assertEqual(self.client.get("/api/status").json["status"], "idle")
        self.assertEqual(self.client.get("/api/events").json, [])
        self.assertEqual(self.client.get("/api/frame").status_code, 404)

    def test_unchanged_event_list_answers_not_modified(self):
        first = self.client.get("/api/events")
        tag = first.headers["ETag"]
        again = self.client.get("/api/events", headers={"If-None-Match": tag})
        self.assertEqual(again.status_code, 304)
        self.assertEqual(again.get_data(), b"")
        self.store.append({"Biển số": "29E52578", "Camera": "1 · a.mp4", "Track ID": 1})
        changed = self.client.get("/api/events", headers={"If-None-Match": tag})
        self.assertEqual(changed.status_code, 200)
        self.assertNotEqual(changed.headers["ETag"], tag)

    def test_analyze_frame_uses_plate_detector_confidence(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            response = self.client.post("/api/analyze", data={
                "video": (BytesIO(b"video"), "sample.mp4"),
            })
        self.assertEqual(response.status_code, 202)
        worker = thread.call_args.kwargs
        self.addCleanup(worker["args"][-1].cleanup)
        config = PipelineConfig(vehicle_weights="v", plate_weights="plate.onnx", plate_confidence=.1)
        plate_detector = Mock()
        recognizer = Mock()
        recognizer.predict.return_value = [{"rec_text": "30A12345", "rec_score": .92}]

        with (
            patch("vehicle_ai.recognition.loader.prepare_models",
                  return_value=(config, None, plate_detector, recognizer)),
            patch("vehicle_ai.video.pipeline.analyze_video"),
            patch("vehicle_ai.web.app.log_video_scan"),
        ):
            worker["target"](*worker["args"], **worker.get("kwargs", {}))

        coordinates = Mock()
        coordinates.tolist.return_value = [10, 10, 80, 70]
        vehicle_box = Mock()
        vehicle_box.xyxy = [coordinates]
        vehicle_box.conf.item.return_value = .9
        vehicle_box.cls.item.return_value = 2
        vehicle_detector = Mock()
        vehicle_detector.predict.return_value = [SimpleNamespace(
            boxes=[vehicle_box], names={2: "car"},
        )]
        plate_detector.predict.return_value = [SimpleNamespace(boxes=[])]
        ok, encoded = cv2.imencode(".jpg", np.zeros((80, 100, 3), np.uint8))
        self.assertTrue(ok)

        # The route must load its own plate model rather than share the background one.
        with patch("ultralytics.YOLO", return_value=vehicle_detector) as load, \
                patch("vehicle_ai.recognition.inference.optional_yolo", return_value=plate_detector):
            analyzed = self.client.post(
                "/api/analyze-frame", data=encoded.tobytes(), content_type="image/jpeg",
            )
            self.assertEqual(analyzed.headers["X-Plate-Status"], "no-plate")
            with patch("vehicle_ai.recognition.inference.locate_plate", return_value=((5, 7, 55, 27), .95)):
                found = self.client.post("/api/analyze-frame", data=encoded.tobytes())
            self.assertEqual(found.headers["X-Plate-Reads"], "30A12345 (92%)")
            self.assertEqual(recognizer.predict.call_args.kwargs["input"].shape[:2], (20, 50))
            # The browser asks for boxes to draw on its canvas, paused or playing.
            with patch("vehicle_ai.recognition.inference.locate_plate", return_value=((5, 7, 55, 27), .95)):
                boxes = self.client.post("/api/analyze-frame?format=boxes", data=encoded.tobytes()).json
            load.assert_called_once()
        self.assertEqual(boxes["boxes"], [[-1, 0.1, 0.125, 0.8, 0.875, 0.15, 0.2125, 0.65, 0.4625]])
        self.assertEqual(boxes["tracks"], {"-1": {"plate": "30A12345", "confirmed": False, "brand": "", "type": "car"}})
        self.assertEqual((boxes["status"], boxes["reads"]), ("read", ["30A12345 (92%)"]))

        self.assertEqual(analyzed.status_code, 200)
        self.assertEqual(plate_detector.predict.call_args.kwargs["conf"], .1)

    def test_ip_camera_config_is_exposed(self):
        values = {
            "IP_CAM_URL": "http://10.248.166.48/", "IP_CAM_HOST": "10.248.166.48",
            "IP_CAM_PORT": "554", "IP_CAM_USER": "admin", "IP_CAM_CHANNEL": "1",
            "IP_CAM_STREAM": "main", "IP_CAM_BRAND": "hikvision", "IP_CAM_PATH": "",
        }
        with patch("vehicle_ai.web.app.get_setting",
                   side_effect=lambda name, default: values.get(name, default)):
            response = self.client.get("/api/config")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["ip_cam_url"], "http://10.248.166.48/")
        self.assertEqual(response.json["ip_cam_host"], "10.248.166.48")
        self.assertEqual(response.json["ip_cam_brand"], "hikvision")
        self.assertNotIn("ip_cam_password", response.json)

    def test_camera_web_page_is_rejected_before_starting(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            response = self.client.post("/api/analyze", data={
                "url": "http://10.248.166.48/doc/page/preview.asp",
            })
        self.assertEqual(response.status_code, 400)
        self.assertIn("trang quản trị", response.json["error"])
        thread.assert_not_called()
        self.assertEqual(self.client.get("/api/status").json["status"], "idle")

    def test_ip_camera_fields_build_masked_rtsp_source(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            response = self.client.post("/api/analyze", data={
                "ip_cam_host": "10.248.166.48", "ip_cam_user": "admin",
                "ip_cam_password": "secret", "ip_cam_channel": "1",
                "ip_cam_stream": "main", "ip_cam_brand": "hikvision",
                "max_seconds": "5",
            })
        self.assertEqual(response.status_code, 202)
        sources, _, _, temporary = thread.call_args.kwargs["args"]
        self.assertIsNone(temporary)
        self.assertEqual(sources[0][1],
                         "rtsp://admin:secret@10.248.166.48:554/Streaming/Channels/101")
        self.assertTrue(sources[0][2])
        self.assertNotIn("secret", sources[0][0])

    def test_invalid_input_does_not_start_job(self):
        for data in ({}, {"url": "rtsp://example", "max_seconds": "nan"},
                     {"url": "rtsp://example", "max_seconds": "-1"}):
            self.assertEqual(self.client.post("/api/analyze", data=data).status_code, 400)
        self.assertEqual(self.client.get("/api/status").json["status"], "idle")

    def test_upload_and_busy_response(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            response = self.client.post("/api/analyze", data={
                "video": (BytesIO(b"video"), "sample.mp4"),
            })
            self.assertEqual(response.status_code, 202)
            self.assertTrue(thread.return_value.start.called)
            temporary = thread.call_args.kwargs["args"][-1]
            self.addCleanup(temporary.cleanup)
            self.assertEqual((Path(temporary.name) / "video1.mp4").read_bytes(), b"video")
            with self.client.get("/api/status") as status:
                self.assertEqual(status.status_code, 200)
                self.assertTrue(status.json["has_video"])
                self.assertNotIn("_temporary", status.json)
            with self.client.get("/api/video", headers={"Range": "bytes=1-3"}) as playback:
                self.assertEqual(playback.status_code, 206)
                self.assertEqual(playback.headers["Content-Range"], "bytes 1-3/5")
                self.assertEqual(playback.data, b"ide")
            self.assertEqual(self.client.post("/api/analyze", data={"url": "rtsp://test"}).status_code, 409)
            self.assertEqual(self.client.post("/api/stop").json["status"], "stopping")
            self.assertEqual(self.client.post("/api/stop").json["status"], "stopping")
            self.assertEqual(self.client.post("/api/analyze", data={"url": "rtsp://test"}).status_code, 409)

    def test_stop_when_idle(self):
        self.assertEqual(self.client.post("/api/stop").json["status"], "idle")

    def test_upload_rejects_invalid_drawn_roi_before_starting(self):
        response = self.client.post("/api/analyze", data={
            "video": (BytesIO(b"video"), "sample.mp4"),
            "roi_points": "[[0,0],[1,1],[0.5,0.5]]",
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("ROI", response.json["error"])
        self.assertEqual(self.client.get("/api/status").json["status"], "idle")

    def test_duration_limit_applies_only_to_stream_with_either_upload_speed(self):
        for preset, stride, size in (("custom", 1, 640), ("auto", 3, 640), ("fast", 4, 640)):
            with self.subTest(preset=preset):
                with patch("vehicle_ai.web.app.Thread") as thread:
                    response = self.client.post("/api/analyze", data={
                        "video": [(BytesIO(b"a"), "a.mp4"), (BytesIO(b"b"), "b.mp4")],
                        "url": "https://example.test/live",
                        "max_seconds": "5",
                        "speed_preset": preset,
                    })
                self.assertEqual(response.status_code, 202)
                worker = thread.call_args.kwargs
                self.addCleanup(worker["args"][-1].cleanup)
                config = PipelineConfig(vehicle_weights="v", detector_frame_stride=2)
                with (
                    patch("vehicle_ai.recognition.loader.prepare_models", return_value=(config, None, None, None)),
                    patch("vehicle_ai.video.capture.stream_source", return_value=("test", "test")),
                    patch("vehicle_ai.video.pipeline.analyze_video") as analyze,
                    patch("vehicle_ai.web.app.log_video_scan"),
                ):
                    worker["target"](*worker["args"])
                runs = [call.kwargs for call in analyze.call_args_list]
                self.assertEqual(
                    [(run["max_seconds"], run["scan"], run["config"].detector_frame_stride,
                      run["config"].detector_imgsz) for run in runs],
                     [(0, True, stride, size), (0, True, stride, size),
                      (5, False, 2, 640)],
                )
                self.assertEqual(self.client.get("/api/status").json["status"], "done")

    def test_file_boxes_are_recorded_for_the_browser_player(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            self.client.post("/api/analyze", data={
                "video": (BytesIO(b"video"), "sample.mp4"), "file_mode": "realtime",
            })
        worker = thread.call_args.kwargs
        self.addCleanup(worker["args"][-1].cleanup)
        self.assertEqual(self.client.get("/api/tracks").status_code, 404)
        snapshots = [
            {"frame": frame, "t": frame / 25, "boxes": [[3, 0.1, 0.2, 0.3, 0.4]],
             "tracks": {3: {"plate": "30A12345", "confirmed": True, "brand": "", "type": "Ô tô con"}}}
            for frame in (0, 3)
        ]

        def play(*args, **kwargs):
            self.assertEqual(kwargs["overlay_style"], "none")
            self.assertIsNone(kwargs["on_frame"])  # the browser plays the file itself
            for snapshot in snapshots:
                kwargs["on_tracks"](snapshot)

        with (
            patch("vehicle_ai.recognition.loader.prepare_models",
                  return_value=(PipelineConfig(vehicle_weights="v"), None, None, None)),
            patch("vehicle_ai.video.pipeline.analyze_video", side_effect=play),
            patch("vehicle_ai.web.app.log_video_scan"),
        ):
            worker["target"](*worker["args"])
        timeline = self.client.get("/api/tracks").json
        self.assertTrue(timeline["complete"])
        self.assertEqual([frame[0] for frame in timeline["frames"]], [0, 3])
        self.assertEqual(timeline["tracks"]["3"]["plate"], "30A12345")
        self.assertEqual([frame[0] for frame in self.client.get("/api/tracks?since=0").json["frames"]], [3])
        self.assertEqual(self.client.get("/api/tracks?since=x").status_code, 400)

    def test_realtime_upload_plays_in_one_browser_player(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            response = self.client.post("/api/analyze", data={
                "video": (BytesIO(b"video"), "sample.mp4"), "file_mode": "realtime", "speed_preset": "auto",
            })
        self.assertEqual(response.status_code, 202)
        worker = thread.call_args.kwargs
        self.addCleanup(worker["args"][-1].cleanup)

        def play(*args, **kwargs):
            self.assertTrue(kwargs["realtime"])
            self.assertFalse(kwargs["scan"])
            self.assertEqual(kwargs["config"].max_recognitions_per_frame, 1)
            self.assertEqual(kwargs["config"].detector_imgsz, 640)  # 416 px misses close cars
            self.assertIsNone(kwargs["on_frame"])  # no server frames: one seekable <video>
            kwargs["on_progress"](4, 10)
            self.assertEqual(self.client.get("/api/status").json["frame"], 4)

        with (
            patch("vehicle_ai.recognition.loader.prepare_models",
                  return_value=(PipelineConfig(vehicle_weights="v"), None, None, None)),
            patch("vehicle_ai.video.pipeline.analyze_video", side_effect=play),
            patch("vehicle_ai.web.app.log_video_scan"),
        ):
            worker["target"](*worker["args"])
        status = self.client.get("/api/status").json
        self.assertEqual(status["status"], "done", status["error"])
        self.assertTrue(status["live_preview"])
        self.assertTrue(status["has_video"])

    def test_video_timing_reports_progress_and_persists_final_stats(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            response = self.client.post("/api/analyze", data={
                "video": (BytesIO(b"video"), "sample.mp4"),
            })
        self.assertEqual(response.status_code, 202)
        worker = thread.call_args.kwargs
        self.addCleanup(worker["args"][-1].cleanup)
        config = PipelineConfig(vehicle_weights="v")
        now = 100.0

        def analyze(*args, **kwargs):
            nonlocal now
            now = 102.0
            self.assertIsNone(kwargs["on_frame"])
            kwargs["on_progress"](20, 60)
            status = self.client.get("/api/status").json
            self.assertEqual(status["elapsed_seconds"], 2.0)
            self.assertEqual(status["effective_fps"], 10.0)
            self.assertEqual(status["eta_seconds"], 4.0)
            now = 106.0
            kwargs["on_stats"]({"frames": 60, "total_frames": 60, "analyzed_frames": 60,
                                "source_fps": 30.0, "finish_reason": "end_of_source"})

        with (
            patch("vehicle_ai.recognition.loader.prepare_models", return_value=(config, None, None, None)),
            patch("vehicle_ai.video.pipeline.analyze_video", side_effect=analyze),
            patch("vehicle_ai.web.app.perf_counter", side_effect=lambda: now),
            patch("vehicle_ai.setting.read_log.project_dir", return_value=self.root),
        ):
            worker["target"](*worker["args"])
            now = 120.0
            status = self.client.get("/api/status").json
        self.assertEqual(status["status"], "done")
        self.assertEqual(status["elapsed_seconds"], 6.0)
        self.assertEqual(status["effective_fps"], 10.0)
        self.assertNotIn("eta_seconds", status)
        log = self.root / "runtime" / "read_logs" / "video_scans.jsonl"
        record = json.loads(log.read_text(encoding="utf-8"))
        self.assertEqual(record["filename"], "sample.mp4")
        self.assertEqual(record["status"], "done")
        self.assertEqual(record["elapsed_seconds"], 6.0)
        self.assertEqual(record["effective_fps"], 10.0)
        self.assertEqual(record["analyzed_frames"], 60)
        self.assertFalse(record["logo_enabled"])

    def test_multiple_sources_and_model_settings(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            response = self.client.post("/api/analyze", data={
                "video": [(BytesIO(b"a"), "a.mp4"), (BytesIO(b"b"), "b.mov")],
                "url": "https://example.test/live", "mode": "manual",
                "roi_path": "data/roi.json", "vehicle_weights": "models/custom.pt",
            })
            self.assertEqual(response.status_code, 202)
            sources, options, _, temporary = thread.call_args.kwargs["args"]
            self.addCleanup(temporary.cleanup)
            self.assertEqual(len(sources), 3)
            self.assertEqual([source[2] for source in sources], [False, False, True])
            self.assertEqual(options["vehicle_weights"], str((project_dir() / "models/custom.pt").resolve()))
            self.assertEqual(options["roi_path"], str((project_dir() / "data/roi.json").resolve()))

    def test_model_paths_outside_project_folders_are_rejected(self):
        for name, value in (("vehicle_weights", "../evil.pt"), ("vehicle_weights", r"\\host\share\x.pt"),
                            ("config", "models/vietnam.yaml"), ("plate_weights", "C:/Windows/x.onnx"),
                            ("ocr_weights", "https://example.test/x.onnx")):
            with self.subTest(name=name, value=value), patch("vehicle_ai.web.app.Thread") as thread:
                response = self.client.post("/api/analyze", data={
                    "video": (BytesIO(b"a"), "a.mp4"), "mode": "manual", name: value,
                })
                self.assertEqual(response.status_code, 400)
                thread.assert_not_called()
        response = self.client.post("/api/plate/recognize", data={
            "image": (BytesIO(b"x"), "a.jpg"), "plate_weights": "../x.onnx",
        })
        self.assertEqual(response.status_code, 400)

    def test_webpage_url_cannot_be_a_downloader_option(self):
        for url in ("--config-location=x.conf", "file:///etc/passwd", "-o x"):
            with self.subTest(url=url), patch("vehicle_ai.web.app.Thread") as thread:
                response = self.client.post("/api/analyze", data={"url": url, "source_mode": "webpage"})
                self.assertEqual(response.status_code, 400)
                thread.assert_not_called()

    def test_cross_site_and_rebinding_requests_are_rejected(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            for headers in ({"Origin": "https://evil.test"}, {"Origin": "null"},
                            {"Sec-Fetch-Site": "cross-site"}):
                with self.subTest(headers=headers):
                    response = self.client.post("/api/stop", headers=headers)
                    self.assertEqual(response.status_code, 403)
            self.assertEqual(self.client.get("/api/status", headers={"Host": "evil.test"}).status_code, 403)
            same = self.client.post("/api/stop", headers={"Origin": "http://localhost"})
            self.assertEqual(same.status_code, 200)
            thread.assert_not_called()

    def test_csv_download(self):
        self.store.append({"Camera": "Camera 1", "Track ID": 2, "Biển số": "29A12345"})
        with self.client.get("/api/events.csv") as response:
            self.assertEqual(response.status_code, 200)
            self.assertIn("29A12345", response.data.decode("utf-8-sig"))
            self.assertIn("attachment", response.headers["Content-Disposition"])

    def test_video_plate_csv_matches_image_columns(self):
        self.store.append({"Camera": '1 · =test,"1".mp4', "Biển số": "29A12345",
                           "Điểm biển": 0.94, "confidence_status": "low"})
        with self.client.get("/api/events.csv?format=plate") as response:
            rows = list(csv.reader(StringIO(response.data.decode("utf-8-sig"))))
        self.assertEqual(rows, [
            ["Tên tệp", "Biển chuẩn", "Biển OCR", "Kết quả", "Điểm detect biển (0–1)",
             "Điểm OCR (0–1)", "Biến thể OCR", "ms máy chủ", "Lỗi"],
            ["'=test,\"1\".mp4", "", "29A12345", "Cần xác nhận", "", "0.94", "", "", ""],
        ])

    def test_rejection_reasons_are_exposed_in_events_and_csv(self):
        self.store.append({
            "Camera": "test", "Track ID": 1, "Biển số": "29A12345",
            "rejection_reasons": {"merged_duplicate": 1},
            "rejection_detail": {"merged_duplicate": "gộp vào cũ"},
        })
        row = self.client.get("/api/events").json[0]
        self.assertEqual(row["rejection_reasons"], {"merged_duplicate": 1})
        self.assertEqual(row["rejection_detail"]["merged_duplicate"], "gộp vào cũ")
        with self.client.get("/api/events.csv") as response:
            text = response.data.decode("utf-8-sig")
        self.assertIn("rejection_reasons", text.splitlines()[0])
        self.assertIn("merged_duplicate", text)

    def test_diagnostic_exposes_rejection_reasons(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            self.client.post("/api/analyze", data={"url": "rtsp://test"})
        run = thread.call_args.kwargs["target"]

        def analyze(*args, **kwargs):
            kwargs["on_diagnostic"]({
                "status": "Không thấy xe trong ROI/khung hình",
                "rejections": {"vehicle_too_small": 3},
                "thresholds": {"min_vehicle_width": 120},
                "frame_size": "640x360",
                "hidden_by_recognized_only": 1,
            })

        with (
            patch("vehicle_ai.recognition.loader.prepare_models", return_value=(PipelineConfig(vehicle_weights="v"), None, None, None)),
            patch("vehicle_ai.video.capture.stream_source", return_value=("test", "test")),
            patch("vehicle_ai.video.pipeline.analyze_video", side_effect=analyze),
        ):
            run(*thread.call_args.kwargs["args"])
        diagnostic = self.client.get("/api/status").json["diagnostic"]
        self.assertEqual(diagnostic["rejections"], {"vehicle_too_small": 3})
        self.assertEqual(diagnostic["thresholds"]["min_vehicle_width"], 120)
        self.assertEqual(diagnostic["frame_size"], "640x360")
        self.assertEqual(diagnostic["hidden_by_recognized_only"], 1)

    def test_unread_vehicles_are_excluded_from_results_and_csv(self):
        for plate, status in (("", "low"), ("   ", "low"), (None, "low"),
                              ("29A12345", "confirmed")):
            self.store.append({"Camera": "test", "Biển số": plate,
                               "confidence_status": status})
        rows = self.client.get("/api/events").json
        self.assertEqual([row["Biển số"] for row in rows], ["29A12345"])
        self.assertEqual(self.client.get("/api/status").json["hidden_by_plates_only"], 3)
        with self.client.get("/api/events.csv") as response:
            self.assertEqual(len(response.data.decode("utf-8-sig").splitlines()), 2)

    def test_results_always_include_only_plate_rows(self):
        self.store.append({"Camera": "test", "Track ID": 1, "Biển số": "29A12345",
                           "confidence_status": "confirmed"})
        self.store.append({"Camera": "test", "Track ID": 2, "Biển số": "30A99999",
                           "confidence_status": "low"})
        self.store.append({"Camera": "test", "Track ID": 3, "Biển số": "",
                           "confidence_status": "low"})
        self.assertEqual([row["Biển số"] for row in self.client.get("/api/events").json],
                         ["30A99999", "29A12345"])
        self.assertEqual(self.client.get("/api/status").json["hidden_by_plates_only"], 1)
        with patch("vehicle_ai.web.app.Thread") as thread:
            self.client.post("/api/analyze", data={"url": "rtsp://test"})
        run = thread.call_args.kwargs["target"]
        config = PipelineConfig(vehicle_weights="v", roi=[[0, 0], [1, 0], [1, 1], [0, 1]])

        def analyze(*args, **kwargs):
            kwargs["on_event"]({"Biển số": ""})

        with (
            patch("vehicle_ai.recognition.loader.prepare_models", return_value=(config, None, None, None)),
            patch("vehicle_ai.video.capture.stream_source", return_value=("test", "test")),
            patch("vehicle_ai.video.pipeline.analyze_video", side_effect=analyze),
        ):
            run(*thread.call_args.kwargs["args"])
        status = self.client.get("/api/status").json
        self.assertTrue(status["plates_only"])
        rows = self.client.get("/api/events").json
        self.assertEqual([row["Biển số"] for row in rows], ["30A99999", "29A12345"])
        self.assertEqual(self.client.get("/api/status").json["hidden_by_plates_only"], 1)
        with self.client.get("/api/events.csv") as response:
            text = response.data.decode("utf-8-sig")
        self.assertIn("29A12345", text)
        self.assertIn("30A99999", text)
        csv_rows = list(csv.DictReader(StringIO(text)))
        self.assertEqual(len(csv_rows), 2)
        self.assertTrue(all(row["Biển số"] for row in csv_rows))

    def test_live_preview_is_multipart_jpeg(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            self.client.post("/api/analyze", data={"url": "rtsp://test"})
        run = thread.call_args.kwargs["target"]

        def analyze(*args, **kwargs):
            import numpy as np
            self.assertTrue(kwargs["realtime"])
            self.assertFalse(kwargs["recognized_only"])
            kwargs["on_tracks"]({"frame": 3, "t": 0.12, "boxes": [[3, 0.1, 0.2, 0.3, 0.4]],
                                 "tracks": {3: {"plate": "", "confirmed": False, "brand": "", "type": "Ô tô con"}}})
            kwargs["on_frame"](4, 10, np.zeros((24, 32, 3), dtype=np.uint8))
            kwargs["on_event"]({"Biển số": ""})

        with (
            patch("vehicle_ai.recognition.loader.prepare_models", return_value=(PipelineConfig(vehicle_weights="v"), None, None, None)),
            patch("vehicle_ai.video.capture.stream_source", return_value=("test", "test")),
            patch("vehicle_ai.video.pipeline.analyze_video", side_effect=analyze),
        ):
            run(*thread.call_args.kwargs["args"])
        self.assertEqual(self.store.recent(), [])
        with self.client.get("/api/stream", buffered=False) as response:
            self.assertIn("multipart/x-mixed-replace", response.content_type)
            chunk = next(response.response)
            self.assertIn(b"Content-Type: image/jpeg", chunk)
            self.assertIn(b"\xff\xd8", chunk)
        with self.client.get("/api/live", buffered=False) as response:
            chunk = next(response.response)
        head, _, body = chunk.partition(b"\r\n\r\n")
        self.assertIn(b"X-Frame: 3", head)  # on_frame frame 4 is index 3
        tracks = json.loads(head.split(b"X-Tracks: ")[1].split(b"\r\n")[0])
        self.assertEqual(tracks["frame"], 3)
        self.assertEqual(tracks["tracks"]["3"]["type"], "Ô tô con")  # ASCII-escaped in the header
        self.assertTrue(body.startswith(b"\xff\xd8"))

    def test_events_are_saved_beside_the_analysis_and_carry_the_run(self):
        with patch("vehicle_ai.web.app.Thread") as thread:
            self.client.post("/api/analyze", data={"url": "rtsp://test"})
        run = thread.call_args.kwargs["target"]
        saved = []

        def record(row):
            time.sleep(0.05)  # a slow save must not hold the analysis back
            saved.append((dict(row), threading.current_thread().name))

        def analyze(*args, **kwargs):
            kwargs["on_event"]({"Biển số": "29A12345", "Track ID": 1})
            self.assertEqual(saved, [])  # the analysis thread did not wait for the save

        with (
            patch("vehicle_ai.recognition.loader.prepare_models", return_value=(PipelineConfig(vehicle_weights="v"), None, None, None)),
            patch("vehicle_ai.video.capture.stream_source", return_value=("test", "test")),
            patch("vehicle_ai.video.pipeline.analyze_video", side_effect=analyze),
            patch("vehicle_ai.web.app.EvidenceRecorder") as recorder,
        ):
            recorder.return_value.record.side_effect = record
            recorder.return_value.recorded = {}
            recorder.return_value.stats = {}
            run(*thread.call_args.kwargs["args"])
        status = self.client.get("/api/status").json
        self.assertEqual(status["status"], "done")
        self.assertEqual(len(saved), 1)  # saved before the outcome was reported
        row, thread_name = saved[0]
        self.assertTrue(thread_name.startswith("event-record"))
        self.assertTrue(status["run_key"].endswith(":1"))
        self.assertEqual(row["run_key"], status["run_key"])

    def test_evidence_download_and_path_boundary(self):
        event = self.store.append({"Track ID": 1, "Biển số": "29A12345"})
        photo = self.root / "plate.jpg"
        photo.write_bytes(b"jpeg")
        self.store.update_images(event["event_id"], {"plate": [{"path": str(photo)}]})
        rows = self.client.get("/api/events").json
        self.assertNotIn("images", rows[0])
        url = rows[0]["photos"]["plate"]
        with patch("vehicle_ai.web.app.image_root", return_value=self.root):
            response = self.client.get(url + "&download=1")
            self.assertEqual(response.data, b"jpeg")
            self.assertIn("attachment", response.headers["Content-Disposition"])
            response.close()
        with patch("vehicle_ai.web.app.image_root", return_value=self.root / "other"):
            self.assertEqual(self.client.get(url).status_code, 404)


class SettingsTests(unittest.TestCase):
    def test_environment_overrides_dotenv_without_mutating_environment(self):
        key = "VEHICLE_AI_TEST_SETTING"
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / ".env").write_text(f"{key}=from-file\n", encoding="utf-8")
            with patch.dict(os.environ, {"VEHICLE_AI_HOME": temp}):
                os.environ.pop(key, None)
                self.assertEqual(get_setting(key), "from-file")
                self.assertNotIn(key, os.environ)
                with patch.dict(os.environ, {key: "from-env"}):
                    self.assertEqual(get_setting(key), "from-env")


class UITests(unittest.TestCase):
    def test_detection_entrypoint_uses_web_server(self):
        import app

        store = EventStoreStub()
        web = app.create_app(store)
        with web.test_client() as client:
            with client.get("/") as response:
                self.assertEqual(response.status_code, 200)
                self.assertIn(b'/static/app.js', response.data)
            self.assertEqual(client.get("/api/status").json["status"], "idle")
        with patch("app.create_app", return_value=web), patch.object(web, "run") as run:
            with patch("sys.argv", ["app.py", "--port", "8002"]):
                app.main()
            run.assert_called_once_with(host="127.0.0.1", port=8002, threaded=True)

    def test_image_endpoint_serves_evidence_without_file_handle(self):
        import app

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ok, encoded = cv2.imencode(".jpg", np.zeros((12, 24, 3), np.uint8))
            self.assertTrue(ok)
            image_path = root / "detected_test.jpg"
            image_path.write_bytes(encoded.tobytes())
            store = EventStoreStub()
            store.rows.append({"event_id": "evt-img", "images": {"detected": [
                {"path": str(image_path), "mime_type": "image/jpeg", "quality_score": 1.0}
            ]}})
            web = app.create_app(store)
            with patch("vehicle_ai.web.app.image_root", return_value=root):
                with web.test_client() as client:
                    response = client.get("/api/events/evt-img/images/detected")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.data, encoded.tobytes())
            image_path.unlink()


if __name__ == "__main__":
    unittest.main()
