"""Boxes sent to the browser: per-frame snapshots, the file timeline, and preview encoding."""

import unittest
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import torch

from vehicle_ai.core.aggregation import Vehicle
from vehicle_ai.setting.config import PipelineConfig
from vehicle_ai.video.pipeline import analyze_video
from vehicle_ai.video.session import RecognitionSession
from vehicle_ai.video.timeline import TrackTimeline, frame_boxes, frame_snapshot
from vehicle_ai.web.preview import PreviewEncoder


class FakeBoxes:
    """The parts of ultralytics Boxes that frame_boxes reads."""

    def __init__(self, rows):
        self.rows = rows
        self.id = torch.tensor([row[0] for row in rows]) if rows else None

    def __iter__(self):
        return iter(Mock(xyxy=torch.tensor([row[1:]], dtype=torch.float32)) for row in self.rows)


def result(*rows):
    return Mock(boxes=FakeBoxes(list(rows)))


SHAPE = (100, 200, 3)  # height 100, width 200


class FrameBoxesTests(unittest.TestCase):
    def test_boxes_are_normalized_and_clipped_to_the_frame(self):
        boxes = frame_boxes(result([7, -10, 10, 100, 60]), {}, SHAPE)
        self.assertEqual(boxes, [[7, 0.0, 0.1, 0.5, 0.6]])

    def test_boxes_outside_the_roi_are_left_out(self):
        roi = [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]  # left half
        boxes = frame_boxes(result([1, 0, 0, 40, 40], [2, 150, 0, 190, 40]), {}, SHAPE, roi)
        self.assertEqual([box[0] for box in boxes], [1])

    def test_no_tracks_gives_no_boxes(self):
        self.assertEqual(frame_boxes(None, {}, SHAPE), [])
        self.assertEqual(frame_boxes(Mock(boxes=FakeBoxes([])), {}, SHAPE), [])

    def test_fresh_plate_box_maps_crop_fractions_to_the_frame(self):
        vehicle = Vehicle(0.0)
        vehicle.plate_box = (0.25, 0.5, 0.75, 1.0)
        boxes = frame_boxes(result([3, 0, 0, 100, 50]), {3: vehicle}, SHAPE)
        self.assertEqual(boxes[0][5:], [0.125, 0.25, 0.375, 0.5])

    def test_stale_plate_box_follows_the_bottom_of_the_vehicle(self):
        vehicle = Vehicle(0.0)
        vehicle.plate_box = (0.4, 0.8, 0.6, 0.9)
        anchors = {}
        # Plate located while the car was 100x50 at the top of the frame.
        frame_boxes(result([3, 0, 0, 100, 50]), {3: vehicle}, SHAPE, anchors=anchors)
        # Next frame: the car moved down and grew to 120 wide; the plate was not searched.
        boxes = frame_boxes(result([3, 0, 20, 120, 80]), {3: vehicle}, SHAPE, anchors=anchors)
        # Plate pixels then: x 40..60, y 40..45; 10 px left of / 10..5 px above the
        # bottom-center (50, 50). Scaled by 1.2 around the new bottom-center (60, 80).
        self.assertEqual(boxes[0][5:], [round(48 / 200, 4), round(68 / 100, 4),
                                        round(72 / 200, 4), round(74 / 100, 4)])

    def test_plate_not_located_again_is_dropped_after_the_hold(self):
        vehicle = Vehicle(0.0)
        vehicle.plate_box = (0.4, 0.8, 0.6, 0.9)
        anchors = {}
        frame_boxes(result([3, 0, 0, 100, 50]), {3: vehicle}, SHAPE, anchors=anchors, timestamp=2.0)
        held = frame_boxes(result([3, 0, 0, 100, 50]), {3: vehicle}, SHAPE, anchors=anchors, timestamp=2.9)
        dropped = frame_boxes(result([3, 0, 0, 100, 50]), {3: vehicle}, SHAPE, anchors=anchors, timestamp=3.1)
        self.assertEqual(len(held[0]), 9)
        self.assertEqual(dropped, [[3, 0.0, 0.0, 0.5, 0.5]])

    def test_new_plate_detection_replaces_the_anchor(self):
        vehicle = Vehicle(0.0)
        vehicle.plate_box = (0.4, 0.8, 0.6, 0.9)
        anchors = {}
        frame_boxes(result([3, 0, 0, 100, 50]), {3: vehicle}, SHAPE, anchors=anchors)
        vehicle.plate_box = (0.0, 0.0, 0.5, 0.5)  # located again in this frame
        boxes = frame_boxes(result([3, 0, 20, 120, 80]), {3: vehicle}, SHAPE, anchors=anchors)
        self.assertEqual(boxes[0][5:], [0.0, 0.2, 0.3, 0.5])

    def test_snapshot_carries_the_info_of_visible_tracks(self):
        vehicle = Vehicle(0.0, scores={"Ô tô con": 0.9}, brand="Toyota")
        vehicle.add_plate("30A12345", 0.9)
        snapshot = frame_snapshot(12, 0.48, result([5, 0, 0, 50, 50]), {5: vehicle, 9: Vehicle(0.0)}, SHAPE)
        self.assertEqual(snapshot["frame"], 12)
        self.assertEqual(snapshot["t"], 0.48)
        self.assertEqual(snapshot["tracks"], {5: {
            "plate": "30A12345", "confirmed": False, "brand": "Toyota", "type": "Ô tô con", "plate_score": 0.0,
        }})


class TrackTimelineTests(unittest.TestCase):
    def snapshot(self, frame, track=1):
        return {"frame": frame, "t": frame / 25, "boxes": [[track, 0, 0, 1, 1]],
                "tracks": {track: {"plate": f"P{frame}"}}}

    def test_reads_only_frames_after_since_and_latest_track_info(self):
        timeline = TrackTimeline()
        for frame in (0, 3, 6):
            timeline.add(self.snapshot(frame))
        data = timeline.to_dict(since=3)
        self.assertEqual([frame[0] for frame in data["frames"]], [6])
        self.assertEqual(data["tracks"], {"1": {"plate": "P6"}})
        self.assertEqual(data["last_frame"], 6)
        self.assertEqual(data["fps"], 25.0)
        self.assertFalse(data["complete"])
        timeline.finish()
        self.assertTrue(timeline.to_dict()["complete"])

    def test_frame_limit_keeps_memory_bounded(self):
        timeline = TrackTimeline(max_frames=2)
        for frame in range(5):
            timeline.add(self.snapshot(frame))
        self.assertEqual(len(timeline.to_dict()["frames"]), 2)


class PipelineTracksTests(unittest.TestCase):
    def test_clean_frames_and_boxes_for_every_analyzed_frame(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {5: 25.0, 7: 4.0}.get(prop, 0)
        frame = np.full((100, 200, 3), 7, dtype=np.uint8)
        capture.read.side_effect = [(True, frame.copy()) for _ in range(4)] + [(False, None)]
        session = Mock(tracks={}, diagnostics={})
        session.feed.return_value = []
        session.finalize.return_value = []
        session.last_result = result([4, 0, 0, 100, 50])
        frames, snapshots = [], []
        with (
            patch("vehicle_ai.video.pipeline.YOLO"),
            patch("vehicle_ai.video.pipeline.RecognitionSession", return_value=session),
            patch("vehicle_ai.video.pipeline.open_capture", return_value=capture),
            patch("vehicle_ai.video.pipeline.draw_anpr_preview") as draw,
        ):
            analyze_video("video.mp4", "test", "model.pt", realtime=True,
                          config=PipelineConfig(vehicle_weights="model.pt", preview_fps=60),
                          on_frame=lambda number, total, image: frames.append(image),
                          on_tracks=snapshots.append, overlay_style="none")
        draw.assert_not_called()
        self.assertTrue(frames)
        self.assertTrue(all((image == 7).all() for image in frames), "frames must be sent without boxes")
        self.assertEqual(len(snapshots), session.feed.call_count)
        self.assertEqual(snapshots[0]["boxes"], [[4, 0.0, 0.0, 0.5, 0.5]])
        # The detector warms up before the clock starts, or the first seconds are skipped.
        names = [name for name, *_ in session.mock_calls]
        self.assertLess(names.index("warm_up"), names.index("feed"))

    def test_warm_up_runs_the_detector_on_a_black_frame(self):
        detector = Mock()
        session = RecognitionSession(detector, PipelineConfig(vehicle_weights="v"), "test")
        session.warm_up(200, 100)
        image = detector.track.call_args.args[0]
        self.assertEqual(image.shape, (100, 200, 3))
        self.assertFalse(image.any())
        self.assertEqual(session.tracks, {})


class PreviewEncoderTests(unittest.TestCase):
    def test_encodes_off_thread_resizes_and_publishes_the_last_frame(self):
        published = []
        encoder = PreviewEncoder(lambda *args: published.append(args), max_width=100)
        encoder.submit(1, 9, np.zeros((50, 200, 3), dtype=np.uint8))
        encoder.close()
        frame, total, data, width, height = published[-1]
        self.assertEqual((frame, total, width, height), (1, 9, 100, 25))
        self.assertTrue(data.startswith(b"\xff\xd8"))

    def test_a_slow_encoder_skips_to_the_newest_frame(self):
        started, release, published = Event(), Event(), []

        def publish(frame, *rest):
            started.set()
            release.wait(5)
            published.append(frame)

        encoder = PreviewEncoder(publish)
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        encoder.submit(1, 0, image)
        self.assertTrue(started.wait(5))
        for frame in (2, 3, 4):  # arrive while frame 1 is being published
            encoder.submit(frame, 0, image)
        release.set()
        encoder.close()
        self.assertEqual(published, [1, 4])


if __name__ == "__main__":
    unittest.main()
