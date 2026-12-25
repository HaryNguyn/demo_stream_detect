"""Model construction shared by CLI, web and still-image reading.

load_recognizer builds the OCR backend from a PipelineConfig; prepare_models
builds every model from web/form options, restricted to project folders.
"""
import json
from pathlib import Path

from ..setting.config import PipelineConfig, apply_speed_preset, load_config
from ..core.roi import validate_roi
from ..setting.settings import project_dir

# Form fields that name files on the server, and the project folders they may use.
# Model files are unpickled (.pt) and YAML can redirect weights, so a browser
# must never point them at arbitrary paths or network shares.
PATH_OPTIONS = {
    "config": ("configs",),
    "vehicle_weights": ("models",),
    "logo_weights": ("models",),
    "plate_weights": ("models",),
    "ocr_weights": ("models",),
    "ocr_config": ("models", "configs"),
    "roi_path": ("data", "configs"),
}


def load_recognizer(config):
    if config.ocr_engine == "none":
        return None
    if config.ocr_engine == "crnn":
        from .crnn import CRNNRecognizer

        return CRNNRecognizer(config.ocr_weights, device=config.device)
    from .ocr import VietnamesePlateRecognizer

    return VietnamesePlateRecognizer(config.ocr_weights, config.ocr_config,
                                     threads=config.ocr_threads, batch_size=config.ocr_batch_size)


def validate_model_paths(options):
    """Return options with server paths resolved inside the allowed project folders."""
    root = project_dir()
    clean = dict(options)
    for name, folders in PATH_OPTIONS.items():
        value = str(clean.get(name) or "").strip()
        if not value:
            continue
        if value.startswith(("\\\\", "//")) or "://" in value:
            raise ValueError(f"{name}: không chấp nhận đường dẫn mạng.")
        path = Path(value)
        path = (path if path.is_absolute() else root / path).resolve()
        if not any(path.is_relative_to((root / folder).resolve()) for folder in folders):
            allowed = ", ".join(f"{folder}/" for folder in folders)
            raise ValueError(f"{name} phải nằm trong thư mục {allowed} của dự án.")
        clean[name] = str(path)
    return clean


def prepare_models(options, *, ocr_only=False):
    from .inference import optional_yolo
    from .ocr import VietnamesePlateRecognizer

    use_config = options.get("mode", "yaml") == "yaml"
    if use_config:
        config = load_config(options.get("config") or "configs/vietnam-ocr.yaml")
    else:
        config = PipelineConfig(
            vehicle_weights=options.get("vehicle_weights") or "models/vehicle/yolo11n.pt",
            logo_weights=options.get("logo_weights", ""),
            plate_weights=options.get("plate_weights", ""),
            detector_imgsz=int(options.get("detector_imgsz") or 640),
            plate_confidence=float(options.get("plate_confidence", 0.5)),
            max_recognitions_per_frame=int(options.get("max_recognitions_per_frame") or 2),
            min_vehicle_width=int(options.get("min_vehicle_width") or 120),
            min_plate_sharpness=float(options.get("min_plate_sharpness", 30.0)),
            plate_confirm_reads=int(options.get("plate_confirm_reads") or 2),
            plate_confirm_score=float(options.get("plate_confirm_score") or 1.8),
            sample_interval_seconds=float(options.get("sample_interval_seconds") or 0.4),
            plate_imgsz=int(options.get("plate_imgsz") or 640),
            plate_lower_fraction=float(options.get("plate_lower_fraction") or 1.0),
            ocr_threads=(int(options["ocr_threads"]) if str(options.get("ocr_threads", "")).isdigit()
                         else "auto"),
            ocr_batch_size=int(options.get("ocr_batch_size") or 8),
            min_image_quality=float(options.get("min_image_quality") or .5),
            min_evidence_detection=float(options.get("min_evidence_detection") or .6),
            min_evidence_ocr=float(options.get("min_evidence_ocr") or .85),
            evidence_top_k=int(options.get("evidence_top_k") or 5),
            plate_confirm_margin=float(options.get("plate_confirm_margin") or 1.0),
            keep_low_confidence=options.get("keep_low_confidence", "true") == "true",
        )
    if "roi_points" in options:
        config.roi = options["roi_points"]
    elif options.get("roi_path"):
        roi = json.loads(Path(options["roi_path"]).read_text(encoding="utf-8"))
        config.roi = validate_roi(roi["points"])
    apply_speed_preset(config, options.get("speed_preset"))
    logo = None if ocr_only else optional_yolo(config.logo_weights)
    plate = None if ocr_only else optional_yolo(config.plate_weights)
    recognizer = None
    if use_config:
        recognizer = load_recognizer(config)
    elif ocr_only or plate is not None:
        weights, vocabulary = options.get("ocr_weights"), options.get("ocr_config")
        if not weights or not vocabulary:
            raise ValueError("Nhập đủ model OCR ONNX và cấu hình YAML.")
        recognizer = VietnamesePlateRecognizer(weights, vocabulary,
                                              threads=config.ocr_threads, batch_size=config.ocr_batch_size)
    return config, logo, plate, recognizer
