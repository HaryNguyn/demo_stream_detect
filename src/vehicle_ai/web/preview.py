"""Live preview encoding off the decode thread.

The decode thread hands over the newest frame and returns at once; a worker
thread resizes and JPEG-encodes it. If encoding falls behind, older frames are
replaced instead of queued, so playback never builds up a delay.
"""
from threading import Condition, Thread

import cv2


class PreviewEncoder:
    def __init__(self, publish, *, max_width=960, quality=80):
        """publish(frame_number, total, jpeg_bytes, width, height) runs on the worker thread."""
        self.publish = publish
        self.max_width, self.quality = max_width, quality
        self._pending = None
        self._closed = False
        self._changed = Condition()
        self._worker = Thread(target=self._run, name="preview-encoder", daemon=True)
        self._worker.start()

    def submit(self, frame_number, total, image):
        """Keep only the newest frame; never blocks on encoding."""
        with self._changed:
            self._pending = (frame_number, total, image)
            self._changed.notify()

    def close(self):
        """Encode the last submitted frame, then stop the worker."""
        with self._changed:
            self._closed = True
            self._changed.notify()
        self._worker.join()

    def _run(self):
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._pending is not None or self._closed)
                item, self._pending = self._pending, None
                if item is None:
                    return  # closed and nothing left to encode
            frame_number, total, image = item
            height, width = image.shape[:2]
            if width > self.max_width:
                height = round(height * self.max_width / width)
                width = self.max_width
                image = cv2.resize(image, (width, height))
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                self.publish(frame_number, total, encoded.tobytes(), width, height)
