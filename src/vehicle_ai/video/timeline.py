"""Per-frame detection boxes for drawing overlays in the browser.

The server no longer has to paint boxes onto every preview frame: it sends the
boxes of each analyzed frame and the browser draws them on a canvas. For files
the boxes of every analyzed frame are kept in a TrackTimeline, so playback and
seeking show detections at once without running a model again.

Coordinates are normalized to 0..1 of the full frame and rounded to 4 decimals.
"""
from bisect import bisect_right
from threading import Lock

from ..core.roi import center_in_roi

DECIMALS = 4
# A plate not located again within this many seconds is not drawn: once a
# plate is confirmed it is no longer searched, and an old position drifts.
PLATE_HOLD_SECONDS = 1.0


def _vehicle_kind(vehicle):
    return max(vehicle.scores, key=vehicle.scores.get) if vehicle.scores else ""


def track_info(vehicle):
    """What the overlay prints for one track; the latest value wins."""
    return {
        "plate": vehicle.display_plate(),
        "confirmed": bool(vehicle.confirmed_plate),
        "brand": vehicle.brand or "",
        "type": _vehicle_kind(vehicle),
        "plate_score": round(float(vehicle.plate_ocr_score or 0), 3),
    }


def _plate_in_frame(vehicle, box, anchors, track_id, timestamp):
    """Plate box in frame pixels for the vehicle box of this frame, or None.

    vehicle.plate_box is a fraction of the vehicle crop in which the plate was
    last located, which may be several frames old: the vehicle box has grown or
    been cut by the frame edge since, so applying the old fractions to the new
    box drifts. When the plate was located in this frame (a new tuple) it is
    exact; otherwise the plate seen then is moved with the bottom-center of the
    vehicle box and scaled with its width, for up to PLATE_HOLD_SECONDS.
    """
    plate = vehicle.plate_box if vehicle is not None else None
    if plate is None:
        anchors.pop(track_id, None)
        return None
    x1, y1, x2, y2 = box
    anchor = anchors.get(track_id)
    if anchor is None or anchor[0] is not plate:
        vw, vh = x2 - x1, y2 - y1
        pixels = (x1 + plate[0] * vw, y1 + plate[1] * vh, x1 + plate[2] * vw, y1 + plate[3] * vh)
        anchors[track_id] = (plate, pixels, box, timestamp)
        return pixels
    _, (px1, py1, px2, py2), (ax1, _, ax2, ay2), seen_at = anchor
    if timestamp - seen_at > PLATE_HOLD_SECONDS:
        return None
    scale = (x2 - x1) / max(ax2 - ax1, 1e-6)
    ax, ay, bx, by = (ax1 + ax2) / 2, ay2, (x1 + x2) / 2, y2
    return (bx + (px1 - ax) * scale, by + (py1 - ay) * scale,
            bx + (px2 - ax) * scale, by + (py2 - ay) * scale)


def frame_boxes(result, tracks, frame_shape, roi=None, anchors=None, timestamp=0.0):
    """[[track_id, x1, y1, x2, y2, (px1, py1, px2, py2)?], ...] for one analyzed frame.

    Only tracked boxes whose center is inside the ROI are returned, matching
    what the session analyses. The optional plate box is the vehicle's last
    located plate (see _plate_in_frame). Pass the same anchors dict for every
    frame of one source so plates follow their vehicle between detections.
    """
    boxes = getattr(result, "boxes", None) if result is not None else None
    if boxes is None or boxes.id is None:
        return []
    anchors = {} if anchors is None else anchors
    height, width = frame_shape[:2]
    out = []
    for box, track_id in zip(boxes, boxes.id.int().tolist()):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        if not center_in_roi((x1, y1, x2, y2), frame_shape, roi):
            continue
        # recognize_vehicle crops to frame boundaries before locating the plate.
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(width), x2), min(float(height), y2)
        if x2 <= x1 or y2 <= y1:
            continue
        entry = [int(track_id), round(x1 / width, DECIMALS), round(y1 / height, DECIMALS),
                 round(x2 / width, DECIMALS), round(y2 / height, DECIMALS)]
        plate = _plate_in_frame(tracks.get(track_id), (x1, y1, x2, y2), anchors, track_id, timestamp)
        if plate is not None:
            px1, py1, px2, py2 = plate
            entry += [round(min(max(px1 / width, 0.0), 1.0), DECIMALS),
                      round(min(max(py1 / height, 0.0), 1.0), DECIMALS),
                      round(min(max(px2 / width, 0.0), 1.0), DECIMALS),
                      round(min(max(py2 / height, 0.0), 1.0), DECIMALS)]
        out.append(entry)
    return out


def frame_snapshot(frame_index, timestamp, result, tracks, frame_shape, roi=None, anchors=None,
                   lock=None, info_cache=None):
    """Boxes of one analyzed frame plus the info of the tracks they belong to.

    With lock (the session lock that a recognition worker may hold), track info
    is read only if the lock is free; otherwise the last info in info_cache is
    used, so the boxes never wait for plate recognition.
    """
    boxes = frame_boxes(result, tracks, frame_shape, roi, anchors, timestamp)
    info_cache = {} if info_cache is None else info_cache
    if lock is None or lock.acquire(blocking=False):
        try:
            for box in boxes:
                if box[0] in tracks:
                    info_cache[box[0]] = track_info(tracks[box[0]])
        finally:
            if lock is not None:
                lock.release()
    info = {box[0]: info_cache[box[0]] for box in boxes if box[0] in info_cache}
    return {"frame": int(frame_index), "t": round(float(timestamp), 4), "boxes": boxes, "tracks": info}


class TrackTimeline:
    """Boxes of every analyzed frame of one file source, for overlay playback."""

    def __init__(self, *, roi=None, max_frames=200_000):
        self.fps = None    # source fps, derived from the first frame with t > 0
        self.roi = roi
        self.max_frames = max_frames
        self.frames = []   # [frame_index, t, boxes]; frame_index increases
        self._indices = []  # frame_index of each entry, for bisect
        self.tracks = {}   # track_id -> latest track_info
        self.complete = False
        self._lock = Lock()

    def add(self, snapshot):
        with self._lock:
            if len(self.frames) < self.max_frames:
                self.frames.append([snapshot["frame"], snapshot["t"], snapshot["boxes"]])
                self._indices.append(snapshot["frame"])
            if self.fps is None and snapshot["t"] > 0:
                self.fps = round(snapshot["frame"] / snapshot["t"], 3)
            self.tracks.update(snapshot["tracks"])

    def finish(self):
        with self._lock:
            self.complete = True

    def to_dict(self, since=-1):
        """Frames with index > since, and the info of every track seen so far."""
        with self._lock:
            frames = self.frames[bisect_right(self._indices, since):]
            return {
                "fps": self.fps, "roi": self.roi, "complete": self.complete,
                "last_frame": self.frames[-1][0] if self.frames else -1,
                "frames": frames, "tracks": {str(key): value for key, value in self.tracks.items()},
            }
