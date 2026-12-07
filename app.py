"""Browser UI entry point: python app.py."""
import argparse
import multiprocessing
import os
from pathlib import Path
import sys

from vehicle_ai.web import create_app


def main():
    if getattr(sys, "frozen", False):
        os.chdir(Path(sys.executable).parent)
        if sys.argv[1:2] == ["--yt-dlp"]:
            from yt_dlp import main as download

            return download(sys.argv[2:])

    parser = argparse.ArgumentParser(description="Vehicle AI local web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    create_app().run(host=args.host, port=args.port, threaded=True)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
