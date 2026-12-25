"""Model adapters and per-vehicle recognition."""
import base64
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .ocr import inspect_plate
from ..core.quality import plate_quality


def encode_crop(image):
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        return None
    height, width = image.shape[:2]
    return {
        "mime_type": "image/jpeg",
        "encoding": "base64",
        "width": int(width),
        "height": int(height),
        "data": base64.b64encode(encoded).decode("ascii"),
    }


def image_quality_score(image, confidence, bbox_area, frame_area):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_norm = float(np.clip(sharpness / 500.0, 0.0, 1.0))
    size_ratio = float(np.clip(bbox_area / max(frame_area, 1), 0.0, 1.0))
    confidence = float(np.clip(confidence, 0.0, 1.0))
    return 0.4 * confidence + 0.3 * size_ratio + 0.3 * sharpness_norm


def crop(image, box):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    return image[max(y1, 0):min(y2, height), max(x1, 0):min(x2, width)]


def best_box(model, image, threshold, **options):
    boxes = model.predict(image, conf=threshold, verbose=False, **options)[0].boxes
    return max(boxes, key=lambda box: float(box.conf.item()), default=None)


def locate_plate(model, image, previous=None, *, imgsz=320, confidence=0.5, lower_fraction=1.0,
                 padding=0.3, full_scan=False):
    height, width = image.shape[:2]
    regions = []
    if not full_scan:
        if previous:
            x1, y1, x2, y2 = previous
            dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
            regions.append((max(0, int((x1 - dx) * width)), max(0, int((y1 - dy) * height)),
                            min(width, int(np.ceil((x2 + dx) * width))),
                            min(height, int(np.ceil((y2 + dy) * height)))))
        if lower_fraction < 1:
            regions.append((0, int(height * (1 - lower_fraction)), width, height))
    regions.append((0, 0, width, height))
    tried = set()
    for region in regions:
        if region in tried:
            continue
        tried.add(region)
        x1, y1, x2, y2 = region
        if x2 <= x1 or y2 <= y1:
            continue
        box = best_box(model, image[y1:y2, x1:x2], confidence, imgsz=imgsz)
        if box is not None:
            px1, py1, px2, py2 = box.xyxy[0].tolist()
            if region != (0, 0, width, height) and min(
                px1, py1, x2 - x1 - px2, y2 - y1 - py2,
            ) < 2:
                continue  # Re-search wider instead of accepting a plate clipped by the search ROI.
            return (px1 + x1, py1 + y1, px2 + x1, py2 + y1), float(box.conf.item())
    return None


def find_whole_plate(model, wider, clipped, *, imgsz, confidence):
    """Search a wider crop around the vehicle for the plate the vehicle box cut through.

    wider is (wide_image, (ox, oy)): the vehicle crop's origin inside wide_image.
    clipped is the cut plate box in vehicle-crop pixels. Only a plate that contains
    the cut box's center is accepted, so another vehicle's plate in the wider crop
    is not taken. Returns ((x1, y1, x2, y2) in wide_image pixels, confidence) or None.
    """
    wide, (ox, oy) = wider
    if not wide.size:
        return None
    cx, cy = (clipped[0] + clipped[2]) / 2 + ox, (clipped[1] + clipped[3]) / 2 + oy
    boxes = model.predict(wide, conf=confidence, imgsz=imgsz, verbose=False)[0].boxes
    best = None
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        if x1 <= cx <= x2 and y1 <= cy <= y2 and (best is None or float(box.conf.item()) > best[1]):
            best = ((x1, y1, x2, y2), float(box.conf.item()))
    return best


def apply_plate_read(vehicle, diagnostic, ocr):
    vehicle.plate_ocr_score = float(ocr["score"])
    format_status = ocr.get("format_status", "unverified")
    diagnostic.update(text=ocr["text"], score=ocr["score"],
                      plate_format_status=format_status,
                      status="Đọc được biển" if ocr["accepted"] else "Có biển nhưng OCR chưa đạt ngưỡng")
    if ocr["accepted"]:
        vehicle.add_plate(ocr["text"], ocr["score"], format_status)
    else:
        vehicle.reject("ocr_rejected", f"{ocr['text']} ({float(ocr['score']):.2f})")
    sample = diagnostic.get("_plate_sample")
    if sample is not None:
        sample["recognized_plate"] = ocr["text"] if ocr["accepted"] else ""
        sample["ocr_text"] = ocr["text"]
        sample["ocr_score"] = float(ocr["score"])
        sample["plate_format_status"] = format_status
        sample["quality_score"] = round(sample.get("visual_quality_score", sample["quality_score"])
                                        * float(ocr["score"]), 6)
        sample["_score"] = sample["quality_score"]
        vehicle.add_sample("plate", sample)


def add_vehicle_sample(vehicle, image, confidence, area, frame_area, frame_idx):
    score = image_quality_score(image, confidence, area, frame_area)
    if not vehicle.keeps_sample("detected", score):
        return None
    sample = encode_crop(image)
    if sample is not None:
        sample.update(_frame_idx=frame_idx, _score=round(score, 6), frame_idx=frame_idx,
                      quality_score=round(score, 6), detection_score=round(confidence, 6))
        vehicle.add_sample("detected", sample)
    return sample


def recognize_vehicle(
    vehicle, image, logo_model, plate_model, recognizer,
    frame_idx=0, vehicle_conf=0.0, bbox_area=0.0, frame_area=1.0,
    min_plate_width=0, min_plate_sharpness=30.0,
    plate_imgsz=320, plate_lower_fraction=1.0, plate_reuse_padding=0.3,
    plate_full_scan_interval=5, ocr_top_k=4, pending_ocr=None,
    quality_options=None,
    skip_plate=False,
    plate_confidence=0.5,
    logo_confidence=0.4,
    wider=None,
):
    diagnostic = {"status": "Không có ảnh xe", "image": None, "text": "", "score": 0.0}
    previous = vehicle.plate_box
    if not skip_plate:
        vehicle.plate_box = None
        vehicle.plate_detection_score = 0.0
        vehicle.plate_ocr_score = 0.0
    if not image.size:
        return diagnostic
    detected = add_vehicle_sample(vehicle, image, vehicle_conf, bbox_area, frame_area, frame_idx)
    diagnostic.update(status="Chưa bật model biển/OCR", image=image)
    if logo_model is not None and not vehicle.classification_status.get("brand", {}).get("confirmed"):
        logo = best_box(logo_model, image, logo_confidence)
        if logo is not None:
            vehicle.add_brand(logo_model.names[int(logo.cls.item())], float(logo.conf.item()),
                              detected["quality_score"] if detected else 0.0)
    if skip_plate:
        diagnostic.update(status="Biển đã chốt, đang hoàn thiện hãng", text=vehicle.confirmed_plate)
        return diagnostic
    if plate_model is None:
        vehicle.reject("plate_model_disabled")
        return diagnostic
    vehicle.plate_searches += 1
    plate = locate_plate(
        plate_model, image, previous, imgsz=plate_imgsz, confidence=plate_confidence,
        lower_fraction=plate_lower_fraction,
        padding=plate_reuse_padding, full_scan=vehicle.plate_searches % plate_full_scan_interval == 0,
    )
    if plate is None:
        vehicle.reject("no_plate_detected")
        diagnostic["status"] = "Không phát hiện biển trong ảnh xe"
        return diagnostic
    height, width = image.shape[:2]
    (px1, py1, px2, py2), plate_conf = plate
    plate_image = crop(image, (px1, py1, px2, py2))
    if plate_image.size:
        assessment = plate_quality(
            plate_image, plate_conf, (px1, py1, px2, py2), image.shape, **(quality_options or {}),
        )
        if assessment["quality_factors"]["edge_score"] == 0 and wider is not None:
            # The vehicle box cut through the plate: look again in a wider crop of the frame.
            whole = find_whole_plate(plate_model, wider, (px1, py1, px2, py2),
                                     imgsz=plate_imgsz, confidence=plate_confidence)
            if whole is not None:
                wide, (ox, oy) = wider
                (wx1, wy1, wx2, wy2), plate_conf = whole
                plate_image = crop(wide, (wx1, wy1, wx2, wy2))
                px1, py1, px2, py2 = wx1 - ox, wy1 - oy, wx2 - ox, wy2 - oy
                assessment = plate_quality(
                    plate_image, plate_conf, (wx1, wy1, wx2, wy2), wide.shape, **(quality_options or {}),
                )
                diagnostic["plate_widened"] = True
        if not plate_image.size:
            vehicle.reject("empty_plate_crop")
            diagnostic["status"] = "Vùng biển rỗng"
            return diagnostic
        if not assessment["aspect_ok"]:
            vehicle.reject("plate_bad_aspect")
            diagnostic.update(status="Tỷ lệ khung không phù hợp với biển số")
            return diagnostic
        vehicle.plate_box = (
            max(0.0, min(1.0, px1 / width)), max(0.0, min(1.0, py1 / height)),
            max(0.0, min(1.0, px2 / width)), max(0.0, min(1.0, py2 / height)),
        )
        vehicle.plate_detection_score = plate_conf
        plate_sample = None
        score = assessment["quality_score"]
        if vehicle.keeps_sample("plate", score):
            plate_sample = encode_crop(plate_image)
        if plate_sample is not None:
            plate_sample["_frame_idx"] = frame_idx
            plate_sample["_score"] = round(score, 6)
            plate_sample["frame_idx"] = frame_idx
            plate_sample["quality_score"] = round(score, 6)
            plate_sample["detection_score"] = round(plate_conf, 6)
            plate_sample.update(assessment)
            diagnostic["_plate_sample"] = plate_sample
        if recognizer is None:
            if plate_sample:
                vehicle.add_sample("plate", plate_sample)
            vehicle.reject("ocr_disabled")
            diagnostic.update(image=plate_image, status="Có biển nhưng chưa bật OCR")
            return diagnostic
        if assessment["quality_factors"]["edge_score"] == 0:
            # The plate still touches an edge (no wider crop, or the frame edge): the
            # vehicle box cut through it. A two-line plate then shows only its lower line
            # (29H 945.52 read as "94552" at 99.6%), and that vote nearly tied the full
            # read and kept the plate unconfirmed. Keep the image as evidence, no OCR.
            if plate_sample:
                vehicle.add_sample("plate", plate_sample)
            vehicle.reject("plate_clipped", f"{px2 - px1:.0f}x{py2 - py1:.0f}px chạm mép ảnh xe")
            diagnostic.update(image=plate_image, status="Biển bị cắt ở mép ảnh xe, chờ khung khác")
            return diagnostic
        sharpness = assessment["quality_factors"]["sharpness"]
        too_small = plate_image.shape[1] < min_plate_width
        too_blurry = sharpness < min_plate_sharpness
        if too_small:
            vehicle.reject("plate_too_small", f"{plate_image.shape[1]}px < {min_plate_width}px")
        if too_blurry:
            vehicle.reject("plate_too_blurry", f"{sharpness:.1f} < {min_plate_sharpness}")
        if too_small or too_blurry:
            if plate_sample:
                vehicle.add_sample("plate", plate_sample)
            diagnostic.update(image=plate_image, status="Biển quá nhỏ hoặc mờ, chờ mẫu tốt hơn")
            return diagnostic
        quality = assessment["quality_score"]
        if len(vehicle.ocr_qualities) >= ocr_top_k and quality <= min(vehicle.ocr_qualities):
            if plate_sample:
                vehicle.add_sample("plate", plate_sample)
            vehicle.reject("ocr_budget_skipped", f"{quality:.3f} <= {min(vehicle.ocr_qualities):.3f}")
            diagnostic.update(image=plate_image, status="Chờ ảnh biển tốt hơn các mẫu đã OCR")
            return diagnostic
        vehicle.ocr_qualities.append(quality)
        vehicle.ocr_qualities = sorted(vehicle.ocr_qualities, reverse=True)[:ocr_top_k]
        diagnostic.update(image=plate_image, status="Chờ OCR batch")
        if pending_ocr is not None:
            pending_ocr.append((vehicle, plate_image, diagnostic))
        else:
            apply_plate_read(vehicle, diagnostic, inspect_plate(recognizer, plate_image))
    else:
        vehicle.reject("empty_plate_crop")
        diagnostic["status"] = "Vùng biển rỗng"
    return diagnostic


def optional_yolo(path):
    path = path.strip()
    if not path:
        return None
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return YOLO(path)
