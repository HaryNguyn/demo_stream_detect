"""Dashboard statistics: read rate, accuracy against Excel truth, confidence, speed."""

import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from openpyxl import Workbook

from event_store_stub import EventStoreStub

from vehicle_ai.ml import dashboard
from vehicle_ai.ml.excel_truth import read_excel_truth
from vehicle_ai.setting.read_log import logged_read
from vehicle_ai.web.app import create_app

RUN = "0821ab92-70ff-42fd-b2bd-06022b96843e"


def row(name, plates, ms, status="ok"):
    return {"run_id": RUN, "filename": name, "status": status, "elapsed_ms": ms,
            "started_at": "2026-12-28T01:00:00+00:00",
            "summary": {"plates_accepted": sum(1 for p in plates if p["accepted"])}, "plates": plates}


def plate(text, score, accepted=True):
    return {"text": text, "score": score, "accepted": accepted}


def excel(rows, headers=("STT", "TICKET_ID", "PLATE_NUMBER", "MAU_BIEN")):
    book = Workbook()
    sheet = book.active
    sheet.append(list(headers))
    for item in rows:
        sheet.append(list(item))
    data = BytesIO()
    book.save(data)
    data.seek(0)
    return data


ROWS = [
    row("50/111_1_0_01_2022.jpg", [plate("29F-007.73", 0.98)], 100),
    row("50/222_1_0_02_2022.jpg", [plate("50H05888", 0.80), plate("XX", 0.99, accepted=False)], 200),
    row("50/333_1_0_03_2022.jpg", [], 300),
    row("50/444_1_0_04_2022.jpg", [], 0, status="error"),
]
LABELS = [{"plate": "29F00773", "ticket_id": "111"}, {"plate": "50H05880", "ticket_id": "222"},
          {"plate": "29H78558", "ticket_id": "333"}]


class SummaryTests(unittest.TestCase):
    def test_image_summary_scores_reads_against_truth(self):
        truth = dashboard.match_truth(ROWS, LABELS)
        summary = dashboard.image_summary(ROWS, truth)
        self.assertEqual(summary["read"], 2)
        self.assertEqual(summary["read_rate"], round(2 / 3, 4))  # error rows are not counted
        self.assertEqual((summary["labeled"], summary["correct"], summary["wrong"], summary["unread"]), (3, 1, 1, 1))
        self.assertEqual(summary["accuracy"], round(1 / 3, 4))
        self.assertEqual(summary["accuracy_when_read"], 0.5)
        self.assertEqual(summary["confidence_mean"], 0.89)  # the rejected 0.99 read is ignored
        self.assertEqual(summary["confidence_high_share"], 0.5)
        self.assertEqual(summary["mean_ms"], 200.0)
        self.assertEqual(summary["images_per_second"], 5.0)
        wrong = next(item for item in summary["mistakes"] if item["kind"] == "wrong")
        self.assertEqual((wrong["expected"], wrong["predicted"], wrong["score"]), ("50H05880", "50H05888", 0.8))

    def test_truth_matches_by_filename_ticket_or_order(self):
        names = [{"filename": "a/2.jpg"}, {"filename": "a/1.jpg"}]
        self.assertEqual(dashboard.match_truth(names, [{"plate": "X", "filename": "1.jpg"}]), {"a/1.jpg": "X"})
        self.assertEqual(dashboard.match_truth(names, [{"plate": "P1"}, {"plate": "P2"}]),
                         {"a/1.jpg": "P1", "a/2.jpg": "P2"})
        self.assertEqual(dashboard.match_truth(names, [{"plate": "P1"}]), {})
        self.assertEqual(dashboard.match_truth([{"filename": "x/77.png"}], [{"plate": "Y", "ticket_id": "77"}]),
                         {"x/77.png": "Y"})

    def test_old_rows_without_plate_text_are_not_graded(self):
        old = [{"filename": "111.jpg", "status": "ok", "elapsed_ms": 10, "summary": {"plates_accepted": 1}}]
        summary = dashboard.image_summary(old, {"111.jpg": "29F00773"})
        self.assertEqual((summary["read"], summary["labeled"], summary["text_missing"]), (1, 0, 1))
        self.assertIsNone(summary["confidence_mean"])

    def test_video_summary(self):
        scans = [{"status": "done", "effective_fps": 12.0, "frames": 100, "analyzed_frames": 50},
                 {"status": "stopped", "effective_fps": 8.0, "frames": 100, "analyzed_frames": 30},
                 {"status": "error"}]
        events = [{"Biển số": "29E52578", "confidence_status": "confirmed", "Điểm biển": 0.98},
                  {"Biển số": "29H94552", "confidence_status": "low", "Điểm biển": 0.9}, {"Biển số": ""}]
        video = dashboard.video_summary(scans, events)
        self.assertEqual((video["videos"], video["effective_fps"], video["analyzed_share"]), (3, 10.0, 0.4))
        self.assertEqual((video["plated"], video["confirmed"], video["confirmed_share"]), (2, 1, 0.5))
        self.assertEqual(video["confidence_mean"], 0.94)

    def test_video_accuracy_against_answer_list(self):
        answers = [{"plate": p} for p in ("29E52578", "19B27756", "29H94552", "30G74155")]
        events = [{"Biển số": "29E-525.78", "confidence_status": "confirmed", "Xuất hiện (giây)": 107.0},
                  {"Biển số": "29H94552", "confidence_status": "low"},
                  {"Biển số": "19B27758", "confidence_status": "low", "Xuất hiện (giây)": 121.0},
                  {"Biển số": "51A99999", "confidence_status": "low"}, {"Biển số": ""}]
        result = dashboard.video_accuracy(events, answers + [{"plate": ""}])
        self.assertEqual((result["answers"], result["plated"]), (4, 4))
        self.assertEqual((result["correct"], result["wrong"], result["extra"], result["missed"]), (2, 1, 1, 1))
        self.assertEqual((result["recall"], result["precision"], result["read_rate"]), (0.5, 0.5, 0.75))
        self.assertEqual(result["correct_confirmed"], 1)
        kinds = {item["kind"]: item for item in result["mistakes"]}
        self.assertEqual((kinds["wrong"]["expected"], kinds["wrong"]["predicted"], kinds["wrong"]["seconds"]),
                         ("19B27756", "19B27758", 121.0))
        self.assertEqual(kinds["extra"]["predicted"], "51A99999")
        self.assertEqual(kinds["missed"]["expected"], "30G74155")

    def test_repeated_plate_counts_once_per_answer(self):
        result = dashboard.video_accuracy([{"Biển số": "29E52578"}] * 2, [{"plate": "29E52578"}])
        self.assertEqual((result["correct"], result["extra"]), (1, 1))

    def test_run_ids_must_be_uuids(self):
        self.assertEqual(dashboard.valid_run_id(RUN.upper()), RUN)
        self.assertIsNone(dashboard.valid_run_id("../video_scans"))


class ExcelTicketTests(unittest.TestCase):
    def test_excel_truth_keeps_ticket_id(self):
        labels = read_excel_truth(excel([(1, "2233785415229769040", "29F00773", "V")]))
        self.assertEqual(labels, [{"plate": "29F00773", "ticket_id": "2233785415229769040"}])

    def test_video_answer_keeps_pass_time(self):
        from datetime import datetime

        upload = excel([(1, "15K23068", "2233785415907739828", datetime(2026, 11, 22, 14, 0, 35))],
                       headers=("STT", "PLATE_NUMBER", "TICKET_ID", "TIME_STAMP_IN"))
        self.assertEqual(read_excel_truth(upload)[0]["time"], "2026-11-22 14:00:35")


class ReadLogTests(unittest.TestCase):
    def test_logged_read_keeps_plate_text_and_score(self):
        with TemporaryDirectory() as folder, patch("vehicle_ai.setting.read_log.project_dir",
                                                   return_value=Path(folder)):
            logged_read(RUN, "a.jpg", lambda: {"vehicles": [
                {"plate_text": "29F00773", "plate_score": 0.912345, "accepted": True},
                {"plate_text": "", "plate_score": 0.0, "accepted": False}]})
            record = json.loads((Path(folder) / "runtime" / "read_logs" / f"{RUN}.jsonl").read_text("utf-8"))
        self.assertEqual(record["plates"], [{"text": "29F00773", "score": 0.9123, "accepted": True}])


class DashboardApiTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.logs = self.root / "runtime" / "read_logs"
        self.logs.mkdir(parents=True)
        (self.logs / f"{RUN}.jsonl").write_text("".join(json.dumps(item) + "\n" for item in ROWS), "utf-8")
        (self.logs / "video_scans.jsonl").write_text(json.dumps({"status": "done", "effective_fps": 9.5}) + "\n",
                                                     "utf-8")
        home = patch("vehicle_ai.setting.settings.project_dir", return_value=self.root)
        home.start()
        self.addCleanup(home.stop)
        self.store = EventStoreStub()
        self.client = create_app(self.store).test_client()

    def test_page_and_newest_run(self):
        self.assertEqual(self.client.get("/dashboard").status_code, 200)
        data = self.client.get("/api/dashboard").json
        self.assertEqual(data["runs"][0], {"run_id": RUN, "started_at": "2026-12-28T01:00:00+00:00",
                                           "images": 4, "has_truth": False})
        self.assertEqual(data["image"]["read"], 2)
        self.assertIsNone(data["image"]["accuracy"])
        self.assertEqual(data["video"]["effective_fps"], 9.5)

    def test_uploaded_excel_truth_is_saved_for_the_run(self):
        upload = excel([(1, "111", "29F00773", "V"), (2, "222", "50H05880", "V"), (3, "333", "29H78558", "T")])
        response = self.client.post(f"/api/dashboard/truth?run={RUN}", data={"file": (upload, "DS.xlsx")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual((response.json["image"]["correct"], response.json["image"]["labeled"]), (1, 3))
        self.assertTrue(self.client.get(f"/api/dashboard?run={RUN}").json["runs"][0]["has_truth"])

    def test_video_answer_is_saved_per_source(self):
        events = [{"event_id": f"e{i}", "Camera": camera, "Biển số": plate, "confidence_status": "confirmed",
                   "Track ID": i, "Xuất hiện (giây)": float(i)}
                  for i, (camera, plate) in enumerate([("1 · a.mp4", "29E52578"), ("1 · a.mp4", "19B27758"),
                                                       ("2 · b.mp4", "30G74155")])]
        with patch.object(self.store, "recent", return_value=events):
            sources = self.client.get("/api/dashboard").json["sources"]
            self.assertEqual([(s["name"], s["vehicles"]) for s in sources], [("1 · a.mp4", 2), ("2 · b.mp4", 1)])
            key = sources[0]["key"]
            self.assertNotIn("a.mp4", key)
            upload = excel([(1, "29E52578"), (2, "19B27756"), (3, "36C40307")], headers=("STT", "PLATE_NUMBER"))
            data = self.client.post(f"/api/dashboard/video-truth?source={key}", data={"file": (upload, "x.xlsx")}).json
            self.assertEqual(data["video"]["source"], key)
            truth = data["video"]["truth"]
            self.assertEqual((truth["answers"], truth["correct"], truth["wrong"], truth["missed"]), (3, 1, 1, 1))
            other = self.client.get(f"/api/dashboard?source={sources[1]['key']}").json["video"]
            self.assertIsNone(other["truth"])
            self.assertEqual(other["plated"], 1)
            missing = self.client.post("/api/dashboard/video-truth?source=nope", data={"file": (excel([]), "x.xlsx")})
            self.assertEqual(missing.status_code, 404)

    def test_rejects_bad_run_and_file(self):
        self.assertEqual(self.client.get("/api/dashboard?run=../x").status_code, 400)
        missing = "11111111-2222-3333-4444-555555555555"
        self.assertEqual(self.client.post(f"/api/dashboard/truth?run={missing}").status_code, 404)
        bad = self.client.post(f"/api/dashboard/truth?run={RUN}", data={"file": (BytesIO(b"x"), "a.csv")})
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
