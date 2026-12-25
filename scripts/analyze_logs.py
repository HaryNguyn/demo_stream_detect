"""Analyze events.jsonl and video_scans.jsonl for tuning decisions.

Usage:
    python scripts/analyze_logs.py \
        --events runtime/runs/baseline/events.merged.jsonl \
        --events runtime/runs/candidate/events.merged.jsonl \
        --scans runtime/read_logs/video_scans.jsonl \
        --output runtime/evaluation/log-analysis.json

The command is read-only. It prints a short human summary and optionally writes
the full JSON report. Thresholds are read from run.json next to each events file
when available, otherwise from --config.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from vehicle_ai.ml.log_analysis import (
    analyze_events, analyze_scans, compare_metrics, format_comparison,
    format_events_summary, format_scans_summary, load_run_info, load_thresholds,
    read_jsonl, run_thresholds,
)


def label_for(path, seen):
    path = Path(path)
    base = f"{path.parent.name}/{path.name}" if path.parent.name else path.name
    seen[base] += 1
    return base if seen[base] == 1 else f"{base}#{seen[base]}"


def short_label(path, seen):
    """Prefer the run directory name (baseline/candidate) for the comparison table."""
    path = Path(path)
    base = path.parent.name or path.stem
    seen[base] += 1
    return base if seen[base] == 1 else f"{base}#{seen[base]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", action="append", default=[], metavar="PATH",
                        help="events.jsonl hoặc events.merged.jsonl; lặp lại được.")
    parser.add_argument("--scans", action="append", default=[], metavar="PATH",
                        help="video_scans.jsonl; lặp lại được.")
    parser.add_argument("--config", default="configs/vietnam-ocr.yaml",
                        help="Ngưỡng dự phòng khi cạnh events không có run.json.")
    parser.add_argument("--output", help="Ghi báo cáo JSON đầy đủ.")
    args = parser.parse_args()
    if not args.events and not args.scans:
        parser.error("Cần ít nhất một --events hoặc --scans.")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    fallback = load_thresholds(args.config)
    report = {"events": {}, "scans": {}}
    event_labels = Counter()
    scan_labels = Counter()
    event_comparison = {}
    short_labels = Counter()
    for path in args.events:
        rows = read_jsonl(path)
        thresholds = run_thresholds(path, fallback)
        run_info = load_run_info(path)
        analysis = analyze_events(rows, thresholds, run_info)
        label = label_for(path, event_labels)
        report["events"][label] = {"path": str(Path(path).resolve()), **analysis}
        event_comparison[short_label(path, short_labels)] = compare_metrics(analysis)
        print(format_events_summary(label, analysis))
        print()
    for path in args.scans:
        rows = read_jsonl(path)
        analysis = analyze_scans(rows)
        label = label_for(path, scan_labels)
        report["scans"][label] = {"path": str(Path(path).resolve()), **analysis}
        print(format_scans_summary(label, analysis))
        print()
    if len(event_comparison) > 1:
        print(format_comparison(event_comparison))
        print()
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã ghi báo cáo: {output}")


if __name__ == "__main__":
    main()
