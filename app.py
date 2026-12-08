"""Browser UI entry point: python app.py."""
import argparse
import multiprocessing
import os
from pathlib import Path
import sys

from vehicle_ai.web import create_app


def disable_windows_speed_throttling():
    """Keep inference at normal CPU speed when the browser has focus."""
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [("version", wintypes.DWORD), ("control", wintypes.DWORD),
                    ("state", wintypes.DWORD)]

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    process = wintypes.HANDLE(kernel.GetCurrentProcess())
    process_power_throttling = 4
    execution_speed = 1
    # Some Windows builds accept this policy but do not support querying it.
    policy = PowerThrottlingState(1, execution_speed, 0)
    return bool(kernel.SetProcessInformation(
        process, process_power_throttling, ctypes.byref(policy), ctypes.sizeof(policy)
    ))


def main():
    if getattr(sys, "frozen", False):
        os.chdir(Path(sys.executable).parent)
        if sys.argv[1:2] == ["--yt-dlp"]:
            from yt_dlp import main as download

            return download(sys.argv[2:])

        if sys.platform == "win32":
            speed_policy_applied = disable_windows_speed_throttling()
            if sys.argv[1:] == ["--check-build"]:
                if not speed_policy_applied:
                    raise RuntimeError("Windows execution speed policy was not applied")
                import torch
                from torchvision.ops import nms

                boxes = torch.tensor([[0., 0., 1., 1.]])
                if nms(boxes, torch.tensor([1.]), 0.5).tolist() != [0]:
                    raise RuntimeError("TorchVision NMS check failed")
                print("Windows execution speed policy and TorchVision NMS: OK")
                return

    parser = argparse.ArgumentParser(description="Vehicle AI local web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    create_app().run(host=args.host, port=args.port, threaded=True)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
