"""CPU detection and the tuning derived from it."""
import os
import unittest
from unittest.mock import patch

from vehicle_ai import capture, hardware
from vehicle_ai.config import PipelineConfig


def facts(physical=8, capability="AVX2", memory=16.0):
    return ("Test CPU", physical * 2, physical, capability, memory)


class HardwareProfileTests(unittest.TestCase):
    def setUp(self):
        clean = {key: value for key, value in os.environ.items()
                 if not key.startswith(("VDTC_CPU_TIER", "VDTC_TORCH_THREADS", "VDTC_OCR_THREADS"))}
        environment = patch.dict(os.environ, clean, clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        # Ignore the developer's .env / Windows user environment.
        setting = patch("vehicle_ai.hardware.get_setting", side_effect=lambda name, default=None:
                        os.environ.get(name, default))
        setting.start()
        self.addCleanup(setting.stop)

    def profile(self, detector_ms=None, **cpu):
        with patch("vehicle_ai.hardware._cpu_facts", return_value=facts(**cpu)):
            return hardware.build_profile(detector_ms)

    def test_benchmark_decides_the_tier(self):
        self.assertEqual(self.profile(40).tier, "high")
        self.assertEqual(self.profile(100).tier, "medium")
        self.assertEqual(self.profile(300).tier, "low")
        self.assertEqual(self.profile(40).tier_source, "benchmark")

    def test_cores_decide_without_benchmark(self):
        self.assertEqual(self.profile(physical=8).tier, "high")
        self.assertEqual(self.profile(physical=8, capability="DEFAULT").tier, "medium")
        self.assertEqual(self.profile(physical=4).tier, "medium")
        self.assertEqual(self.profile(physical=3).tier, "low")

    def test_weak_machines_stay_low_even_with_a_fast_frame(self):
        self.assertEqual(self.profile(30, physical=2).tier, "low")
        self.assertEqual(self.profile(30, memory=3.5).tier, "low")

    def test_threads_leave_a_core_free_and_cap_ocr(self):
        profile = self.profile(physical=14)
        self.assertEqual((profile.torch_threads, profile.ocr_threads), (13, 8))
        profile = self.profile(physical=2)
        self.assertEqual((profile.torch_threads, profile.ocr_threads), (2, 2))

    def test_environment_overrides(self):
        with patch.dict(os.environ, {"VDTC_CPU_TIER": "low", "VDTC_TORCH_THREADS": "3",
                                     "VDTC_OCR_THREADS": "2"}):
            profile = self.profile(20)
        self.assertEqual((profile.tier, profile.tier_source), ("low", "env"))
        self.assertEqual((profile.torch_threads, profile.ocr_threads), (3, 2))
        self.assertEqual((profile.max_stream_width, profile.max_stream_height), (1280, 720))
        with patch.dict(os.environ, {"VDTC_CPU_TIER": "turbo", "VDTC_TORCH_THREADS": "x"}):
            profile = self.profile(20, physical=6)
        self.assertEqual((profile.tier, profile.torch_threads), ("high", 5))

    def test_apply_runtime_sets_stream_limit_and_restores_torch_threads(self):
        import torch

        before = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, before)
        limits = capture.MAX_STREAM_WIDTH, capture.MAX_STREAM_HEIGHT
        self.addCleanup(setattr, capture, "MAX_STREAM_WIDTH", limits[0])
        self.addCleanup(setattr, capture, "MAX_STREAM_HEIGHT", limits[1])
        saved = hardware._torch_threads["value"]
        self.addCleanup(hardware._torch_threads.__setitem__, "value", saved)

        hardware.apply_runtime(self.profile(300, physical=4))
        self.assertEqual((capture.MAX_STREAM_WIDTH, capture.MAX_STREAM_HEIGHT), (1280, 720))
        self.assertEqual(torch.get_num_threads(), 3)
        torch.set_num_threads(2)  # what Ultralytics does after loading an ONNX model
        hardware.ensure_torch_threads()
        self.assertEqual(torch.get_num_threads(), 3)

    def test_every_tier_has_complete_auto_tuning(self):
        for tier in hardware.TIERS:
            tuning = hardware.AUTO_TUNING[tier]
            self.assertEqual(set(tuning["live"]), {"detector_imgsz", "plate_imgsz",
                                                   "max_recognitions_per_frame", "sample_interval_seconds"})
            PipelineConfig(vehicle_weights="v", **tuning["live"])  # values pass validation

    def test_auto_ocr_threads_follow_the_profile(self):
        with patch("vehicle_ai.hardware.current_profile", return_value=self.profile(physical=4)):
            self.assertEqual(PipelineConfig(vehicle_weights="v").ocr_threads, 3)
            self.assertEqual(PipelineConfig(vehicle_weights="v", ocr_threads="auto").ocr_threads, 3)
        self.assertEqual(PipelineConfig(vehicle_weights="v", ocr_threads=6).ocr_threads, 6)


if __name__ == "__main__":
    unittest.main()
