"""Reading statistics for the dashboard page: read rate, accuracy, confidence, speed.

Image runs come from runtime/read_logs/<run_id>.jsonl (one row per image, written by
setting.read_log.logged_read). Ground truth for a run is kept beside it as
<run_id>.truth.json. Video statistics come from video_scans.jsonl and the event store.
Pure functions over rows; the web layer reads and writes the files.
"""
import collections
import hashlib
import json
import re
import statistics
from pathlib import Path
from uuid import UUID

from .evaluation import edit_distance

VIDEO_LOG = "video_scans.jsonl"
VIDEO_TRUTH = "video_truth.json"
MAX_ERRORS = 200
MISREAD_EDITS = 2  # a wrong plate at most this many characters from an unmatched answer is a misread


def plate_key(value):
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def source_key(camera):
    """Short id for a video source, so source names (camera URLs) never travel in URLs."""
    return hashlib.sha1(str(camera).encode("utf-8")).hexdigest()[:16]


def valid_run_id(value):
    """The canonical run id, or None: run ids name files, so only UUIDs are accepted."""
    try:
        return str(UUID(str(value)))
    except ValueError:
        return None


def read_rows(path):
    rows = []
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return rows


def image_runs(log_dir, limit=50):
    """Image runs, newest first: [{run_id, started_at, images, has_truth}]."""
    runs = []
    for path in Path(log_dir).glob("*.jsonl"):
        run = valid_run_id(path.stem)
        if run is None:
            continue
        rows = read_rows(path)
        if not rows:
            continue
        runs.append({"run_id": run, "started_at": rows[0].get("started_at", ""), "images": len(rows),
                     "has_truth": (path.parent / f"{run}.truth.json").is_file()})
    runs.sort(key=lambda item: item["started_at"], reverse=True)
    return runs[:limit]


def match_truth(rows, labels):
    """{filename: plate} for the run's images.

    A label is matched by FILENAME (path or file name), by TICKET_ID (the file name
    starts with "<ticket>_" or is "<ticket>.<ext>"), or, when labels carry only a
    plate, by sorted file name order if the counts are equal.
    """
    names = [row.get("filename", "") for row in rows]
    if not labels:
        return {}
    truth = {}
    if any(label.get("filename") for label in labels):
        by_name = {label["filename"].replace("\\", "/").lower(): label["plate"]
                   for label in labels if label.get("filename")}
        for name in names:
            plate = by_name.get(name.lower()) or by_name.get(name.rsplit("/", 1)[-1].lower())
            if plate:
                truth[name] = plate
        return truth
    if any(label.get("ticket_id") for label in labels):
        by_ticket = {str(label["ticket_id"]).strip(): label["plate"] for label in labels if label.get("ticket_id")}
        for name in names:
            stem = Path(name.rsplit("/", 1)[-1]).stem
            plate = by_ticket.get(stem.split("_", 1)[0]) or by_ticket.get(stem)
            if plate:
                truth[name] = plate
        return truth
    if len(labels) == len(names):
        return {name: label["plate"] for name, label in zip(sorted(names), labels) if label.get("plate")}
    return {}


def best_read(row):
    """(text, score) of the image's best accepted plate, or ("", None) if none was accepted.

    Old log rows have no "plates": only the accepted count is known, so text is None.
    """
    plates = row.get("plates")
    if plates is None:
        accepted = (row.get("summary") or {}).get("plates_accepted", 0)
        return (None, None) if accepted else ("", None)
    accepted = [item for item in plates if item.get("accepted") and item.get("text")]
    if not accepted:
        return "", None
    best = max(accepted, key=lambda item: float(item.get("score") or 0))
    return best["text"], float(best.get("score") or 0)


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))]


def _ratio(part, whole):
    return round(part / whole, 4) if whole else None


def image_summary(rows, truth=None):
    truth = truth or {}
    ok = [row for row in rows if row.get("status") == "ok"]
    reads = [(row, *best_read(row)) for row in ok]
    read = [item for item in reads if item[1] != ""]
    scores = [score for _, _, score in read if score is not None]
    timings = [float(row["elapsed_ms"]) for row in ok if row.get("elapsed_ms") is not None]
    labeled = correct = graded_read = 0
    errors = []
    for row, text, score in reads:
        expected = plate_key(truth.get(row.get("filename")))
        if not expected or text is None:
            continue
        labeled += 1
        predicted = plate_key(text)
        if predicted:
            graded_read += 1
        if predicted == expected:
            correct += 1
        elif len(errors) < MAX_ERRORS:
            errors.append({"filename": row.get("filename"), "expected": expected, "predicted": predicted,
                           "score": round(score, 4) if score is not None else None,
                           "kind": "wrong" if predicted else "unread"})
    mean_ms = statistics.mean(timings) if timings else None
    return {
        "images": len(rows), "errors": len(rows) - len(ok), "read": len(read),
        "read_rate": _ratio(len(read), len(ok)),
        "labeled": labeled, "correct": correct,
        "accuracy": _ratio(correct, labeled),
        "accuracy_when_read": _ratio(correct, graded_read),
        "wrong": sum(1 for item in errors if item["kind"] == "wrong"),
        "unread": sum(1 for item in errors if item["kind"] == "unread"),
        "text_missing": sum(1 for _, text, _ in reads if text is None),
        "confidence_mean": round(statistics.mean(scores), 4) if scores else None,
        "confidence_high_share": _ratio(sum(1 for value in scores if value >= 0.9), len(scores)),
        "mean_ms": round(mean_ms, 2) if mean_ms is not None else None,
        "median_ms": round(statistics.median(timings), 2) if timings else None,
        "p95_ms": round(_percentile(timings, 0.95), 2) if timings else None,
        "images_per_second": round(1000 / mean_ms, 2) if mean_ms else None,
        "mistakes": errors,
    }


def video_summary(scans, events):
    """Video files (scan log) and recognized vehicles (event store).

    The event store keeps only vehicles with a plate string, so there is no video
    read rate here: confirmed_share is the share of those plates that met every
    confirmation rule. Speed counts finished and stopped scans, not failed ones.
    """
    done = [scan for scan in scans if scan.get("status") != "error"]
    fps = [float(scan["effective_fps"]) for scan in done if scan.get("effective_fps")]
    frames = sum(int(scan.get("frames") or 0) for scan in done)
    analyzed = sum(int(scan.get("analyzed_frames") or 0) for scan in done)
    plated = [event for event in events if event.get("Biển số")]
    confirmed = [event for event in plated if event.get("confidence_status") == "confirmed"]
    scores = [float(event["Điểm biển"]) for event in plated if event.get("Điểm biển")]
    return {
        "videos": len(scans), "frames": frames, "analyzed_frames": analyzed,
        "analyzed_share": _ratio(analyzed, frames),
        "effective_fps": round(statistics.mean(fps), 2) if fps else None,
        "plated": len(plated),
        "confirmed": len(confirmed), "confirmed_share": _ratio(len(confirmed), len(plated)),
        "confidence_mean": round(statistics.mean(scores), 4) if scores else None,
    }


def video_accuracy(events, labels):
    """Compare a video's recognized plates with the answer list (e.g. a toll lane export).

    A video has no per-frame key to join on, so plates are matched as multisets:
    an exact plate is correct; a leftover plate within MISREAD_EDITS characters of a
    leftover answer is a misread; other leftover plates are extra (not in the answer);
    answers left over are missed vehicles.
    """
    answers = [label for label in labels if plate_key(label.get("plate"))]
    left = collections.Counter(plate_key(label["plate"]) for label in answers)
    plated = [event for event in events if plate_key(event.get("Biển số"))]
    correct, rest = [], []
    for event in plated:
        text = plate_key(event["Biển số"])
        if left[text] > 0:
            left[text] -= 1
            correct.append(event)
        else:
            rest.append(event)
    misread, extra = [], []
    for event in rest:
        text = plate_key(event["Biển số"])
        near = min(((edit_distance(text, answer), answer) for answer, count in left.items() if count > 0),
                   default=None)
        if near and near[0] <= MISREAD_EDITS:
            left[near[1]] -= 1
            misread.append((event, near[1]))
        else:
            extra.append(event)
    missed = []
    for label in answers:
        key = plate_key(label["plate"])
        if left[key] > 0:
            left[key] -= 1
            missed.append(label)

    def item(event, kind, expected=""):
        return {"kind": kind, "expected": expected, "predicted": plate_key(event["Biển số"]),
                "status": event.get("confidence_status"), "seconds": event.get("Xuất hiện (giây)")}

    confirmed = [event for event in correct if event.get("confidence_status") == "confirmed"]
    mistakes = ([item(event, "wrong", answer) for event, answer in misread]
                + [item(event, "extra") for event in extra]
                + [{"kind": "missed", "expected": plate_key(label["plate"]), "predicted": "",
                    "time": label.get("time")} for label in missed])
    return {
        "answers": len(answers), "plated": len(plated), "correct": len(correct),
        "wrong": len(misread), "extra": len(extra), "missed": len(missed),
        "recall": _ratio(len(correct), len(answers)),
        "precision": _ratio(len(correct), len(plated)),
        "read_rate": _ratio(len(correct) + len(misread), len(answers)),
        "correct_confirmed": len(confirmed),
        "mistakes": mistakes[:MAX_ERRORS],
    }

