"""Browser UI entry point: python app.py."""
import argparse
import multiprocessing
import os
from pathlib import Path
import sys

from vehicle_ai.web.app import create_app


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


def server_running(port):
    import socket

    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def open_browser_when_ready(url, port, timeout=180):
    """Open the page once the server answers; the models load in the meantime."""
    import threading
    import time
    import webbrowser

    def wait():
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not server_running(port):
            time.sleep(0.5)
        webbrowser.open(url)

    threading.Thread(target=wait, name="open-browser", daemon=True).start()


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
    parser.add_argument("--no-cpu-check", action="store_true",
                        help="Bỏ đo tốc độ CPU lúc khởi động; tier chọn theo số nhân.")
    parser.add_argument("--no-browser", action="store_true",
                        help="Bản đóng gói: không tự mở trình duyệt.")
    args = parser.parse_args()
    if getattr(sys, "frozen", False) and not args.no_browser:
        # Started from the shortcut: show the page. A second start only opens the page.
        url = f"http://127.0.0.1:{args.port}/"
        if server_running(args.port):
            import webbrowser

            webbrowser.open(url)
            return
        open_browser_when_ready(url, args.port)
    import logging

    from vehicle_ai.setting.hardware import start_profile_job
    from vehicle_ai.setting.settings import project_dir

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Background job: inspect the CPU and time the detector while the server starts.
    start_profile_job(str(project_dir() / "models" / "vehicle" / "yolo11n.pt"),
                      benchmark=not args.no_cpu_check)
    create_app(bind_host=args.host).run(host=args.host, port=args.port, threaded=True)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
