"""Frame overlays: recognition chips, ANPR preview and shared drawing helpers.

Pure drawing on numpy images; no model is loaded or run here.
"""
import unicodedata

import cv2
import numpy as np

from ..core.roi import center_in_roi, draw_roi


def ascii_text(text):
    """Hershey fonts only draw ASCII, so drop accents before putText."""
    text = str(text).replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    return text.encode("ascii", "ignore").decode() or "?"


def _accent(track_id):
    return [
        (255, 190, 60), (90, 220, 90), (70, 170, 255), (255, 120, 240),
        (80, 225, 250), (255, 190, 120), (150, 250, 190), (215, 165, 255),
    ][track_id % 8]


def panel(image, left, top, right, bottom, alpha=0.62):
    left, top = max(0, left), max(0, top)
    region = image[top:max(0, bottom), left:max(0, right)]
    if region.size:
        shade = np.empty_like(region)
        shade[:] = (18, 18, 18)
        cv2.addWeighted(shade, alpha, region, 1.0 - alpha, 0, region)


def crisp_box(image, box, color, thickness):
    """Thin outline with brighter corner ticks so edges stay readable when scaled."""
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    tick = max(6, min(x2 - x1, y2 - y1) // 6)
    weight = thickness + 1
    for start, end in (((x1, y1), (x1 + tick, y1)), ((x1, y1), (x1, y1 + tick)),
                       ((x2, y1), (x2 - tick, y1)), ((x2, y1), (x2, y1 + tick)),
                       ((x1, y2), (x1 + tick, y2)), ((x1, y2), (x1, y2 - tick)),
                       ((x2, y2), (x2 - tick, y2)), ((x2, y2), (x2, y2 - tick))):
        cv2.line(image, start, end, color, weight, cv2.LINE_AA)


def _text_style(width, height):
    scale = float(np.clip(min(width / 1500.0, height / 750.0), 0.5, 1.05))
    return scale, (2 if scale >= 0.85 else 1), max(3, round(6 * scale)), max(4, round(6 * scale))


def draw_anpr_preview(frame, result, tracks, roi=None, *, inference_fps=0.0):
    """Compact plate-level overlays on the current video frame."""
    image = draw_roi(frame.copy(), roi)
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX
    scale, weight, _, pad = _text_style(width, height)

    def caption(text, x, y, color):
        (tw, th), baseline = cv2.getTextSize(text, font, scale, weight)
        x = max(0, min(int(x), width - tw - 2 * pad))
        y = max(th + pad, min(int(y), height - baseline - pad))
        left, top = x, y - th - pad
        right, bottom = x + tw + 2 * pad, y + baseline + pad - 2
        panel(image, left, top, right, bottom, 0.68)
        cv2.rectangle(image, (left, top), (right - 1, bottom - 1), color, 1, cv2.LINE_AA)
        cv2.putText(image, text, (x + pad, y), font, scale, (240, 240, 240), weight, cv2.LINE_AA)

    caption(f"Vehicle AI | ANPR | AI FPS: {inference_fps:.1f} | {width}x{height}",
            6, 20, (36, 88, 26))
    if result is None or result.boxes is None or result.boxes.id is None:
        return image
    for box, track_id in zip(result.boxes, result.boxes.id.int().tolist()):
        vehicle = tracks.get(track_id)
        if vehicle is None or vehicle.plate_box is None:
            continue
        coords = box.xyxy[0].tolist()
        if not center_in_roi(coords, frame.shape, roi):
            continue
        x1, y1, x2, y2 = coords
        # recognize_vehicle crops to frame boundaries before locating the plate.
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(width, int(x2)), min(height, int(y2))
        px1, py1, px2, py2 = vehicle.plate_box
        left, top = int(x1 + px1 * (x2 - x1)), int(y1 + py1 * (y2 - y1))
        right, bottom = int(x1 + px2 * (x2 - x1)), int(y1 + py2 * (y2 - y1))
        if right <= left or bottom <= top:
            continue
        text = vehicle.display_plate() or "Dang doc"
        color = (40, 130, 35) if vehicle.confirmed_plate else (30, 100, 155)
        if vehicle.plates and not vehicle.confirmed_plate:
            text += " [LOW]"
        crisp_box(image, (left, top, right, bottom), color, weight)
        caption(f"{text} D{vehicle.plate_detection_score * 100:.0f}"
                f"/R{vehicle.plate_ocr_score * 100:.0f} #{track_id}",
                left, top - 7, color)
    return image


def draw_recognition(result, tracks, roi=None, *, frame=None):
    image = draw_roi((result.orig_img if frame is None else frame).copy(), roi)
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return image
    mask = [center_in_roi(box.xyxy[0].tolist(), result.orig_img.shape, roi)
            for box in boxes]
    result = result[mask]
    boxes = result.boxes
    height, width = image.shape[:2]
    scale, weight, gap, pad = _text_style(width, height)
    plate_font, info_font = cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SIMPLEX
    accent_width = max(2, round(3 * scale))
    entries = []
    for box, track_id in sorted(zip(boxes, boxes.id.int().tolist()), key=lambda item: item[1]):
        color = _accent(track_id)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        crisp_box(image, (x1, y1, x2, y2), color, weight)
        vehicle = tracks.get(track_id)
        plate = vehicle.display_plate() if vehicle else ""
        plate_text = ascii_text(plate or "OCR --")
        class_name = ascii_text(result.names[int(box.cls.item())])
        brand = ascii_text(vehicle.brand) if vehicle and vehicle.brand else ""
        info_text = " | ".join(part for part in (brand, class_name, f"#{track_id}") if part)
        # Fit the chip inside narrow frames instead of clipping the text.
        widest = max(cv2.getTextSize(plate_text, plate_font, 1.0, weight)[0][0],
                     cv2.getTextSize(info_text, info_font, 1.0, 1)[0][0])
        fit = min(1.0, max(0.25, (width - 2 * pad - accent_width) / max(1, widest)))
        entry_scale, entry_info_scale = scale * fit, scale * fit * 0.82
        (plate_w, plate_h), _ = cv2.getTextSize(plate_text, plate_font, entry_scale, weight)
        (info_w, info_h), info_base = cv2.getTextSize(
            info_text, info_font, entry_info_scale, 1)
        entries.append({
            "color": color, "box": (x1, y1, x2, y2), "plate": plate_text,
            "info": info_text, "plate_h": plate_h, "info_h": info_h,
            "info_base": info_base, "confirmed": bool(vehicle and vehicle.confirmed_plate),
            "scale": entry_scale, "info_scale": entry_info_scale,
            "w": max(plate_w, info_w) + 2 * pad + accent_width,
            "h": plate_h + info_h + info_base + 3 * gap,
        })

    # Chips reserve their full area, so information never overlaps in dense scenes.
    placed, drawings = [], []
    for entry in entries:
        x1, y1, x2, y2 = entry["box"]
        w, h = min(entry["w"], width), min(entry["h"], height)
        x = max(0, min(x1, width - w))
        candidates = [y1 - h - gap, y2 + gap, y1 + gap]
        candidates.extend(sorted(range(0, max(1, height - h + 1), max(8, h // 2)),
                                 key=lambda y: (abs(y - y1), y)))
        chosen = None
        for y in candidates:
            if not 0 <= y <= height - h:
                continue
            rect = (x, int(y), x + w, int(y) + h)
            if all(rect[2] + gap <= a or c + gap <= rect[0] or
                   rect[3] + gap <= b or d + gap <= rect[1] for a, b, c, d in placed):
                chosen = rect
                break
        if chosen is None:
            y = max(0, min(y1, height - h))
            chosen = (x, y, x + w, y + h)
        placed.append(chosen)
        drawings.append((entry, chosen))

    for entry, (left, top, right, bottom) in drawings:
        _, y1, _, y2 = entry["box"]
        if bottom <= y1 or top >= y2:
            cv2.line(image, (max(0, min(entry["box"][0], width - 1)),
                             max(0, min(y1, height - 1))),
                     (left, top + entry["h"] // 2), entry["color"], 1, cv2.LINE_AA)
    for entry, (left, top, right, bottom) in drawings:
        panel(image, left, top, right, bottom, 0.66)
        cv2.rectangle(image, (left, top), (right - 1, bottom - 1), (70, 70, 70), 1, cv2.LINE_AA)
        cv2.rectangle(image, (left, top), (left + accent_width - 1, bottom - 1),
                      entry["color"], -1)
        text_x = left + accent_width + pad
        plate_y = top + gap + entry["plate_h"]
        plate_color = ((120, 255, 130) if entry["confirmed"] else
                       (120, 220, 255) if entry["plate"] != "OCR --" else (190, 190, 190))
        cv2.putText(image, entry["plate"], (text_x, plate_y), plate_font,
                    entry["scale"], plate_color, weight, cv2.LINE_AA)
        info_y = plate_y + entry["info_h"] + entry["info_base"] + gap
        cv2.putText(image, entry["info"], (text_x, info_y), info_font,
                    entry["info_scale"], (228, 228, 228), 1, cv2.LINE_AA)
    return image
