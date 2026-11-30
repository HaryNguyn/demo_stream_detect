"""Read-only summaries of experiment events and video scan logs.

The analyzer never imports model code and never changes the pipeline. It works
with raw ``events.jsonl``, merged ``events.merged.jsonl`` and
``runtime/read_logs/video_scans.jsonl`` so thresholds can be tuned from data
instead of guesses.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_THRESHOLDS = {
    "min_image_quality": 0.5,
    "min_evidence_detection": 0.6,
    "min_evidence_ocr": 0.85,
    "min_plate_width": 32,
}

NUMERIC_FIELDS = (
    "quality_score", "visual_quality_score", "detection_score", "ocr_score",
    "plate_width", "plate_height", "sharpness", "edge_margin_pixels",
    "aspect_ratio", "size_score", "sharpness_score", "edge_score", "aspect_score",
)


def read_jsonl(path):
    """Read JSONL tolerating a UTF-8 BOM and blank lines."""
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _numeric(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_thresholds(path):
    """Load the tunable thresholds from a YAML config, falling back to defaults."""
    data = {}
    try:
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")) or {}
    except (OSError, ImportError, ValueError):
        data = {}
    return {
        name: data.get(name) if _numeric(data.get(name)) is not None else default
        for name, default in DEFAULT_THRESHOLDS.items()
    }


def run_thresholds(events_path, fallback):
    """Prefer the run.json written next to events.jsonl over the fallback YAML."""
    run_path = Path(events_path).parent / "run.json"
    if not run_path.is_file():
        return dict(fallback)
    try:
        data = json.loads(run_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return dict(fallback)
    config = data.get("config") if isinstance(data, dict) else None
    if not isinstance(config, dict):
        return dict(fallback)
    return {
        name: config.get(name) if _numeric(config.get(name)) is not None else fallback[name]
        for name in DEFAULT_THRESHOLDS
    }


def load_run_info(events_path):
    """Read the mode flags of the run.json next to an events file."""
    run_path = Path(events_path).parent / "run.json"
    if not run_path.is_file():
        return {}
    try:
        data = json.loads(run_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    realtime = data.get("realtime")
    return {
        "mode": "realtime" if realtime else "scan" if realtime is not None else "unknown",
        "realtime": bool(realtime),
        "status": _text(data.get("status")) or "unknown",
        "source_id": _text(data.get("source_id")),
        "model_version": _text(data.get("model_version")),
        "max_seconds": _numeric(data.get("max_seconds")),
    }


def _text(value):
    return str(value or "").strip()


def _list(value):
    return value if isinstance(value, list) else []


def _dict(value):
    return value if isinstance(value, dict) else {}


def normalize_plate(value):
    return re.sub(r"[^A-Z0-9]", "", _text(value).upper())


def row_plate(row):
    return _text(row.get("Biển số") or row.get("plate"))


def row_status(row):
    status = _text(row.get("confidence_status")).lower()
    return status if status in {"confirmed", "low"} else "unknown"


def plate_samples(row):
    """Read raw ``Danh sách ảnh biển`` or merged ``evidence`` entries."""
    samples = row.get("Danh sách ảnh biển")
    if isinstance(samples, list):
        return samples
    evidence = row.get("evidence")
    if isinstance(evidence, list):
        return [sample for sample in evidence if _dict(sample).get("kind") == "plate"]
    images = row.get("images")
    if isinstance(images, dict):
        return _list(images.get("plate"))
    return []


def plate_decision(row):
    return _dict(row.get("plate_decision"))


def unmet(decision):
    values = decision.get("unmet") or []
    if isinstance(values, str):
        values = [values]
    return [_text(value) for value in values if _text(value)]


def rejection_reasons(row):
    reasons = _dict(row.get("rejection_reasons"))
    return {
        _text(key): int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 1
        for key, value in reasons.items() if _text(key)
    }


def classification(row, name):
    return _dict(_dict(row.get("classification_status")).get(name))


def _percentile(values, fraction):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return ordered[index]


def describe(values):
    numbers = [number for value in values if (number := _numeric(value)) is not None]
    if not numbers:
        return {"count": 0}
    return {
        "count": len(numbers),
        "min": round(min(numbers), 3),
        "p10": round(_percentile(numbers, 0.10), 3),
        "p25": round(_percentile(numbers, 0.25), 3),
        "p50": round(_percentile(numbers, 0.50), 3),
        "p75": round(_percentile(numbers, 0.75), 3),
        "p90": round(_percentile(numbers, 0.90), 3),
        "max": round(max(numbers), 3),
        "mean": round(sum(numbers) / len(numbers), 3),
    }


def analyze_events(rows, thresholds=None, run_info=None):
    """Summarize raw or merged event rows."""
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    summary = Counter({
        "rows": 0, "with_plate": 0, "rows_with_plate_decision": 0,
        "rows_with_unmet": 0, "image_quality_blocked": 0, "score_only": 0,
        "rows_with_rejection_reasons": 0,
    })
    statuses = Counter()
    finalization = Counter()
    cameras = Counter()
    sources = Counter()
    models = Counter()
    unmet_counts = Counter()
    unmet_combos = Counter()
    unmet_pairs = Counter()
    decision_values = defaultdict(list)
    decision_by_status = defaultdict(lambda: defaultdict(list))
    quality_groups = defaultdict(lambda: defaultdict(list))
    quality_flags = Counter()
    track_lengths = Counter()
    raw_lengths = Counter()
    merged_duplicates = 0
    duplicates = defaultdict(list)
    vote_candidate_counts = []
    brand = Counter()
    brand_values = defaultdict(list)
    brand_unmet = Counter()
    type_status = Counter()
    type_unmet = Counter()
    rejections = Counter()
    rejection_rows = Counter()

    for row in rows:
        summary["rows"] += 1
        plate = row_plate(row)
        if plate:
            summary["with_plate"] += 1
        status = row_status(row)
        statuses[status] += 1
        finalization[_text(row.get("finalization_reason")) or "unknown"] += 1
        cameras[_text(row.get("camera_id") or row.get("Camera")) or "unknown"] += 1
        sources[_text(row.get("source_id")) or "unknown"] += 1
        models[_text(row.get("model_version")) or "unknown"] += 1
        summary["status_" + (_text(row.get("status")) or "unknown")] += 1

        decision = plate_decision(row)
        if decision:
            summary["rows_with_plate_decision"] += 1
            reasons = unmet(decision)
            if reasons:
                summary["rows_with_unmet"] += 1
                unmet_counts.update(reasons)
                unmet_combos[tuple(sorted(reasons))] += 1
                for index, left in enumerate(reasons):
                    for right in reasons[index + 1:]:
                        unmet_pairs[tuple(sorted((left, right)))] += 1
            for name in ("reads", "score", "mean", "margin", "share"):
                value = _numeric(decision.get(name))
                if value is not None:
                    decision_values[name].append(value)
                    decision_by_status[status][name].append(value)
            if "image_quality" in reasons:
                summary["image_quality_blocked"] += 1
            if reasons == ["score"]:
                summary["score_only"] += 1

        reasons = rejection_reasons(row)
        if reasons:
            summary["rows_with_rejection_reasons"] += 1
            for name, count in reasons.items():
                rejection_rows[name] += 1
                rejections[name] += count
            merged_duplicates += reasons.get("merged_duplicate", 0)

        source_ids = _list(row.get("source_track_ids"))
        track_lengths[len(source_ids) if source_ids else 0] += 1
        raw_ids = _list(row.get("raw_event_ids"))
        raw_lengths[len(raw_ids) if raw_ids else 0] += 1

        if plate:
            key = (
                _text(row.get("source_id")),
                _text(row.get("camera_id") or row.get("Camera")),
                normalize_plate(plate),
            )
            duplicates[key].append({
                "status": status, "track_ids": source_ids, "event_id": row.get("event_id"),
            })

        votes = _dict(_dict(row.get("vote_summaries")).get("plate"))
        if votes:
            vote_candidate_counts.append(len(votes))

        brand_value = _text(row.get("Hãng") or row.get("brand"))
        if brand_value:
            brand["rows_with_brand"] += 1
        brand_status = classification(row, "brand")
        if brand_status:
            if brand_status.get("confirmed"):
                brand["confirmed"] += 1
            for name in unmet(brand_status):
                brand_unmet[name] += 1
            for name in ("reads", "mean", "share"):
                value = _numeric(brand_status.get(name))
                if value is not None:
                    brand_values[name].append(value)
        else:
            brand["no_decision"] += 1

        type_decision = classification(row, "vehicle_type")
        if type_decision:
            type_status["confirmed" if type_decision.get("confirmed") else "low"] += 1
            for name in unmet(type_decision):
                type_unmet[name] += 1

        for sample in plate_samples(row):
            sample = _dict(sample)
            factors = _dict(sample.get("quality_factors"))
            match = normalize_plate(sample.get("recognized_plate")) == normalize_plate(plate)
            group = f"{status}:{'match' if match else 'other'}"
            for name in NUMERIC_FIELDS:
                value = factors.get(name) if name in factors else sample.get(name)
                if value is not None:
                    quality_groups[group][name].append(value)

            # Explicit gates, independent of the multiplicative quality score.
            width = _numeric(factors.get("plate_width"))
            detection = _numeric(sample.get("detection_score"))
            ocr = _numeric(sample.get("ocr_score"))
            aspect_ok = sample.get("aspect_ok")
            explicit_ready = (
                width is not None and width >= thresholds["min_plate_width"]
                and detection is not None and detection >= thresholds["min_evidence_detection"]
                and ocr is not None and ocr >= thresholds["min_evidence_ocr"]
                and aspect_ok is not False
            )
            quality_value = _numeric(sample.get("quality_score")) or 0.0
            quality_ready = quality_value >= thresholds["min_image_quality"]
            visual = _numeric(sample.get("visual_quality_score"))
            visual_ready = visual is not None and visual >= thresholds["min_image_quality"]
            quality_flags["samples"] += 1
            if explicit_ready:
                quality_flags["explicit_ready"] += 1
            if quality_ready:
                quality_flags["quality_ready"] += 1
            if explicit_ready and not quality_ready:
                quality_flags["explicit_ready_but_quality_blocked"] += 1
            if visual_ready and not quality_ready:
                quality_flags["visual_ready_but_quality_blocked"] += 1
            if quality_ready and not explicit_ready:
                quality_flags["quality_ready_but_explicit_blocked"] += 1
            if not quality_ready and (explicit_ready or visual_ready):
                quality_flags["quality_blocked_despite_gates"] += 1

    duplicate_groups = [
        {
            "source_id": key[0], "camera_id": key[1], "plate": key[2],
            "count": len(items),
            "statuses": dict(Counter(item["status"] for item in items)),
            "track_ids": sorted({track for item in items for track in item["track_ids"]}),
        }
        for key, items in duplicates.items() if len(items) > 1
    ]
    duplicate_groups.sort(key=lambda item: (-item["count"], item["plate"]))

    return {
        "thresholds": dict(thresholds),
        "run": dict(run_info or {}),
        "summary": dict(summary),
        "status": dict(statuses),
        "finalization_reason": dict(finalization),
        "camera": dict(cameras),
        "source": dict(sources),
        "model_version": dict(models),
        "plate_decision": {
            "unmet": dict(unmet_counts.most_common()),
            "combinations": [
                {"unmet": list(combo), "rows": count}
                for combo, count in unmet_combos.most_common()
            ],
            "pairs": [
                {"unmet": list(pair), "rows": count}
                for pair, count in unmet_pairs.most_common()
            ],
            "values": {name: describe(values) for name, values in decision_values.items()},
            "by_status": {
                status: {name: describe(values) for name, values in fields.items()}
                for status, fields in decision_by_status.items()
            },
        },
        "quality": {
            "flags": dict(quality_flags),
            "groups": {
                group: {name: describe(values) for name, values in fields.items()}
                for group, fields in quality_groups.items()
            },
        },
        "tracks": {
            "source_track_lengths": {str(key): value for key, value in sorted(track_lengths.items())},
            "raw_event_lengths": {str(key): value for key, value in sorted(raw_lengths.items())},
            "merged_duplicate": merged_duplicates,
            "duplicate_plates": duplicate_groups,
        },
        "votes": {
            "plate_candidates": describe(vote_candidate_counts),
            "rows_with_multiple_candidates": sum(1 for value in vote_candidate_counts if value > 1),
        },
        "brand": {
            "summary": dict(brand),
            "unmet": dict(brand_unmet.most_common()),
            "values": {name: describe(values) for name, values in brand_values.items()},
        },
        "vehicle_type": {
            "status": dict(type_status),
            "unmet": dict(type_unmet.most_common()),
        },
        "rejections": {
            "rows": dict(rejection_rows.most_common()),
            "total": dict(rejections.most_common()),
        },
    }


def analyze_scans(rows):
    """Summarize runtime/read_logs/video_scans.jsonl records."""
    summary = Counter()
    statuses = Counter()
    presets = Counter()
    logos = Counter()
    strides = Counter()
    frame_sizes = Counter()
    effective = []
    ai_fps = []
    unprocessed = []
    groups = defaultdict(lambda: {
        "count": 0, "effective_fps": [], "ai_fps": [],
        "unprocessed_ratio": [], "analyzed_frames": [], "elapsed_seconds": [],
    })

    for row in rows:
        summary["rows"] += 1
        statuses[_text(row.get("status")) or "unknown"] += 1
        preset = _text(row.get("speed_preset")) or "unknown"
        presets[preset] += 1
        logo = str(bool(row.get("logo_enabled"))).lower()
        logos[logo] += 1
        strides[_text(row.get("detector_frame_stride")) or "unknown"] += 1
        frame_sizes[_text(row.get("frame_size")) or "unknown"] += 1

        effective_value = _numeric(row.get("effective_fps"))
        if effective_value is not None:
            effective.append(effective_value)
        analyzed = _numeric(row.get("analyzed_frames"))
        elapsed = _numeric(row.get("elapsed_seconds"))
        ai_value = analyzed / elapsed if analyzed is not None and elapsed and elapsed > 0 else None
        if ai_value is not None:
            ai_fps.append(ai_value)
        unprocessed_value = _numeric(row.get("unprocessed_eligible_frames"))
        frames = _numeric(row.get("frames"))
        ratio = (
            unprocessed_value / frames
            if unprocessed_value is not None and frames and frames > 0 else None
        )
        if ratio is not None:
            unprocessed.append(ratio)

        group = groups[(logo, preset)]
        group["count"] += 1
        for name, value in (
            ("effective_fps", effective_value), ("ai_fps", ai_value),
            ("unprocessed_ratio", ratio), ("analyzed_frames", analyzed),
            ("elapsed_seconds", elapsed),
        ):
            if value is not None:
                group[name].append(value)

    return {
        "summary": dict(summary),
        "status": dict(statuses),
        "speed_preset": dict(presets),
        "logo_enabled": dict(logos),
        "detector_frame_stride": dict(strides),
        "frame_size": dict(frame_sizes),
        "effective_fps": describe(effective),
        "ai_fps": describe(ai_fps),
        "unprocessed_ratio": describe(unprocessed),
        "groups": {
            f"logo={key[0]},preset={key[1]}": {
                "count": group["count"],
                **{name: describe(values) for name, values in group.items() if name != "count"},
            }
            for key, group in groups.items()
        },
    }


def _format_distribution(label, data, indent="  "):
    if not data or not data.get("count"):
        return f"{indent}{label}: (không có dữ liệu)"
    return (
        f"{indent}{label}: n={data['count']} p10={data['p10']} p50={data['p50']} "
        f"p90={data['p90']} min={data['min']} max={data['max']} mean={data['mean']}"
    )


def format_events_summary(label, analysis):
    summary = analysis["summary"]
    lines = [f"=== {label} ==="]
    run = analysis.get("run") or {}
    if run.get("mode"):
        details = [f"mode={run['mode']}"]
        if run.get("status"):
            details.append(f"status={run['status']}")
        if run.get("max_seconds"):
            details.append(f"max_seconds={run['max_seconds']:g}")
        lines.append("run: " + " ".join(details))
    lines.append(
        f"rows={summary.get('rows', 0)} with_plate={summary.get('with_plate', 0)} "
        f"confirmed={analysis['status'].get('confirmed', 0)} "
        f"low={analysis['status'].get('low', 0)} "
        f"unknown={analysis['status'].get('unknown', 0)}"
    )
    lines.append("status: " + ", ".join(
        f"{key}={value}" for key, value in sorted(analysis["status"].items())))
    lines.append("finalization: " + ", ".join(
        f"{key}={value}" for key, value in sorted(analysis["finalization_reason"].items())))
    unmet_counts = analysis["plate_decision"]["unmet"]
    lines.append("plate unmet: " + (
        ", ".join(f"{key}={value}" for key, value in unmet_counts.items()) or "(none)"))
    combos = analysis["plate_decision"]["combinations"][:10]
    if combos:
        lines.append("top unmet combos:")
        for item in combos:
            lines.append(f"  {'+'.join(item['unmet']) or '(none)'}: {item['rows']}")
    flags = analysis["quality"]["flags"]
    lines.append("quality flags: " + (
        ", ".join(f"{key}={value}" for key, value in flags.items()) or "(none)"))
    for group, fields in sorted(analysis["quality"]["groups"].items()):
        lines.append(f"quality group {group}:")
        for name in ("plate_width", "sharpness", "quality_score", "visual_quality_score",
                     "detection_score", "ocr_score"):
            if name in fields:
                lines.append(_format_distribution(name, fields[name]))
    tracks = analysis["tracks"]
    lines.append(
        f"tracks: source_track_lengths={tracks['source_track_lengths']} "
        f"merged_duplicate={tracks['merged_duplicate']}"
    )
    duplicates = tracks["duplicate_plates"][:10]
    if duplicates:
        lines.append("duplicate plate groups:")
        for item in duplicates:
            lines.append(
                f"  {item['source_id']}/{item['camera_id']} {item['plate']}: "
                f"{item['count']} rows, statuses={item['statuses']}"
            )
    brand = analysis["brand"]
    lines.append(f"brand: {brand['summary']} unmet={brand['unmet']}")
    lines.append("rejections: " + (
        ", ".join(f"{key}={value}" for key, value in analysis["rejections"]["rows"].items())
        or "(none)"))
    return "\n".join(lines)


def format_scans_summary(label, analysis):
    lines = [f"=== {label} ==="]
    lines.append(f"rows={analysis['summary'].get('rows', 0)} status={analysis['status']}")
    lines.append(
        f"preset={analysis['speed_preset']} logo={analysis['logo_enabled']} "
        f"stride={analysis['detector_frame_stride']}"
    )
    lines.append(_format_distribution("effective_fps", analysis["effective_fps"]))
    lines.append(_format_distribution("ai_fps", analysis["ai_fps"]))
    lines.append(_format_distribution("unprocessed_ratio", analysis["unprocessed_ratio"]))
    for group, fields in sorted(analysis["groups"].items()):
        lines.append(f"group {group}: count={fields['count']}")
        for name in ("effective_fps", "ai_fps", "unprocessed_ratio"):
            if name in fields:
                lines.append(_format_distribution(name, fields[name]))
    return "\n".join(lines)


COMPARE_FIELDS = (
    ("rows", "Tổng dòng"),
    ("with_plate", "Có biển"),
    ("confirmed", "Đã chốt"),
    ("low", "Low"),
    ("unknown", "Unknown"),
    ("confirmed_rate", "Tỷ lệ chốt"),
    ("unmet_score", "Unmet score"),
    ("unmet_image_quality", "Unmet quality"),
    ("quality_blocked", "Quality chặn"),
    ("merged_duplicate", "Trùng khi gộp"),
    ("ai_fps", "AI FPS"),
    ("mode", "Chế độ"),
)


def _ratio(numerator, denominator):
    return round(numerator / denominator, 3) if denominator else None


def compare_metrics(analysis, scans=None):
    """Flatten one run into the small set of numbers worth comparing side by side."""
    summary = analysis["summary"]
    status = analysis["status"]
    flags = analysis["quality"]["flags"]
    rows = summary.get("rows", 0)
    confirmed = status.get("confirmed", 0)
    return {
        "rows": rows,
        "with_plate": summary.get("with_plate", 0),
        "confirmed": confirmed,
        "low": status.get("low", 0),
        "unknown": status.get("unknown", 0),
        "confirmed_rate": _ratio(confirmed, rows),
        "unmet_score": analysis["plate_decision"]["unmet"].get("score", 0),
        "unmet_image_quality": analysis["plate_decision"]["unmet"].get("image_quality", 0),
        "quality_blocked": flags.get("quality_blocked_despite_gates", 0),
        "merged_duplicate": analysis["tracks"].get("merged_duplicate", 0),
        "ai_fps": (scans or {}).get("ai_fps", {}).get("mean"),
        "mode": (analysis.get("run") or {}).get("mode") or "unknown",
    }


def format_comparison(rows):
    """Render compare_metrics() results as a fixed-width table."""
    if not rows:
        return "(không có dữ liệu để so sánh)"
    labels = list(rows)
    width = max(len(label) for label in labels)
    header = f"{'':<24}" + "".join(f"{label:>{max(12, width)}}" for label in labels)
    lines = ["=== So sánh ===", header]
    for key, title in COMPARE_FIELDS:
        cells = []
        for label in labels:
            value = rows[label].get(key)
            cells.append(f"{'—' if value is None else value:>{max(12, width)}}")
        lines.append(f"{title:<24}" + "".join(cells))
    return "\n".join(lines)

