import unittest

from vehicle_ai.ml.log_analysis import (
    analyze_events, analyze_scans, compare_metrics, format_comparison,
    format_events_summary,
)


def plate_sample(**overrides):
    sample = {
        "quality_score": .8, "visual_quality_score": .85,
        "detection_score": .9, "ocr_score": .95,
        "recognized_plate": "29A12345",
        "quality_factors": {
            "plate_width": 100, "plate_height": 34, "sharpness": 180,
            "edge_margin_pixels": 10, "aspect_ratio": 2.9,
            "size_score": 1.0, "sharpness_score": 1.0,
            "edge_score": 1.0, "aspect_score": .91,
        },
    }
    sample.update(overrides)
    return sample


class LogAnalysisTests(unittest.TestCase):
    def test_events_summary_separates_unmet_and_quality_gates(self):
        rows = [
            {
                "Biển số": "29A12345", "confidence_status": "confirmed",
                "plate_decision": {"unmet": [], "reads": 4, "score": 3.8, "mean": .95,
                                   "margin": 3.8, "share": 1.0},
                "Danh sách ảnh biển": [plate_sample()],
                "classification_status": {
                    "brand": {"confirmed": True, "reads": 3, "mean": .8, "share": .8},
                },
                "Hãng": "toyota", "source_track_ids": [1], "raw_event_ids": ["a"],
            },
            {
                "Biển số": "30B88888", "confidence_status": "low",
                "plate_decision": {"unmet": ["score", "image_quality"], "reads": 3,
                                   "score": 2.7, "mean": .9, "margin": 2.7, "share": 1.0},
                "Danh sách ảnh biển": [plate_sample(
                    quality_score=.3, visual_quality_score=.6, recognized_plate="30B88888",
                    quality_factors={
                        "plate_width": 70, "plate_height": 24, "sharpness": 180,
                        "edge_margin_pixels": 10, "aspect_ratio": 2.9,
                        "size_score": .53, "sharpness_score": 1.0,
                        "edge_score": 1.0, "aspect_score": .91,
                    },
                )],
                "source_track_ids": [2, 3], "raw_event_ids": ["b", "c"],
                "rejection_reasons": {"merged_duplicate": 1},
            },
        ]
        result = analyze_events(rows)
        self.assertEqual(result["summary"]["rows"], 2)
        self.assertEqual(result["summary"]["with_plate"], 2)
        self.assertEqual(result["status"]["confirmed"], 1)
        self.assertEqual(result["status"]["low"], 1)
        self.assertEqual(result["plate_decision"]["unmet"]["score"], 1)
        self.assertEqual(result["plate_decision"]["unmet"]["image_quality"], 1)
        self.assertEqual(result["summary"]["image_quality_blocked"], 1)
        self.assertEqual(result["summary"]["score_only"], 0)
        self.assertEqual(result["tracks"]["source_track_lengths"]["2"], 1)
        self.assertEqual(result["tracks"]["merged_duplicate"], 1)
        # 70 px, visual .6 passes the visual gate but the product .3 does not.
        self.assertEqual(result["quality"]["flags"]["visual_ready_but_quality_blocked"], 1)
        self.assertEqual(result["quality"]["flags"]["explicit_ready_but_quality_blocked"], 1)
        self.assertEqual(result["quality"]["flags"]["quality_blocked_despite_gates"], 1)

    def test_merged_events_read_evidence_and_duplicate_plates(self):
        rows = [
            {
                "plate": "29A12345", "confidence_status": "low",
                "evidence": [{"kind": "plate", **plate_sample(recognized_plate="29A12345")}],
                "source_id": "cam01", "camera_id": "CAM-01", "source_track_ids": [1],
            },
            {
                "plate": "29A12345", "confidence_status": "confirmed",
                "evidence": [{"kind": "plate", **plate_sample(recognized_plate="29A12345")}],
                "source_id": "cam01", "camera_id": "CAM-01", "source_track_ids": [2],
            },
        ]
        result = analyze_events(rows)
        self.assertEqual(result["summary"]["with_plate"], 2)
        self.assertEqual(len(result["tracks"]["duplicate_plates"]), 1)
        self.assertEqual(result["tracks"]["duplicate_plates"][0]["count"], 2)

    def test_scan_summary_computes_ai_fps(self):
        rows = [
            {"status": "done", "effective_fps": 10.0, "analyzed_frames": 100,
             "elapsed_seconds": 20.0, "frames": 200, "unprocessed_eligible_frames": 50,
             "logo_enabled": False, "speed_preset": "auto", "detector_frame_stride": 1},
            {"status": "done", "effective_fps": 20.0, "analyzed_frames": 200,
             "elapsed_seconds": 20.0, "frames": 400, "unprocessed_eligible_frames": 100,
             "logo_enabled": False, "speed_preset": "auto", "detector_frame_stride": 1},
        ]
        result = analyze_scans(rows)
        self.assertEqual(result["summary"]["rows"], 2)
        self.assertEqual(result["effective_fps"]["mean"], 15.0)
        self.assertEqual(result["ai_fps"]["mean"], 7.5)
        self.assertEqual(result["unprocessed_ratio"]["mean"], 0.25)
        self.assertIn("logo=false,preset=auto", result["groups"])
        self.assertEqual(result["groups"]["logo=false,preset=auto"]["count"], 2)

    def test_format_is_readable(self):
        result = analyze_events([{"Biển số": "29A12345", "confidence_status": "confirmed"}])
        text = format_events_summary("sample", result)
        self.assertIn("rows=1", text)
        self.assertIn("confirmed=1", text)

    def test_run_info_separates_scan_and_realtime(self):
        import json
        import tempfile
        from pathlib import Path
        from vehicle_ai.ml.log_analysis import load_run_info

        with tempfile.TemporaryDirectory() as folder:
            events = Path(folder) / "events.jsonl"
            events.write_text("", encoding="utf-8")
            (Path(folder) / "run.json").write_text(
                json.dumps({"realtime": False, "status": "completed", "max_seconds": 0}),
                encoding="utf-8")
            info = load_run_info(events)
            self.assertEqual(info["mode"], "scan")
            result = analyze_events([], run_info=info)
            self.assertIn("mode=scan", format_events_summary("sample", result))
            self.assertEqual(compare_metrics(result)["mode"], "scan")

            (Path(folder) / "run.json").write_text(
                json.dumps({"realtime": True, "status": "completed", "max_seconds": 60}),
                encoding="utf-8")
            self.assertEqual(load_run_info(events)["mode"], "realtime")

    def test_comparison_metrics_and_table(self):
        baseline = analyze_events([
            {"Biển số": "29A12345", "confidence_status": "confirmed",
             "plate_decision": {"unmet": []}},
        ])
        candidate = analyze_events([
            {"Biển số": "29A12345", "confidence_status": "low",
             "plate_decision": {"unmet": ["score", "image_quality"]}},
            {"Biển số": "30B88888", "confidence_status": "confirmed",
             "plate_decision": {"unmet": []}},
        ])
        rows = {
            "baseline": compare_metrics(baseline),
            "candidate": compare_metrics(candidate),
        }
        self.assertEqual(rows["baseline"]["confirmed_rate"], 1.0)
        self.assertEqual(rows["candidate"]["confirmed_rate"], 0.5)
        self.assertEqual(rows["candidate"]["unmet_image_quality"], 1)
        text = format_comparison(rows)
        self.assertIn("baseline", text)
        self.assertIn("candidate", text)
        self.assertIn("Tỷ lệ chốt", text)


if __name__ == "__main__":
    unittest.main()
