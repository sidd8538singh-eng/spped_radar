"""
Reads the radar-gun speed shown on the gun's 7-segment LCD in the delivery video.

The video normally ends (or starts) with the radar gun held up to the camera. This module scans the
video, finds the LCD in the frames where it is visible, decodes the large digits and returns the reading
that most frames agree on. No OCR library is needed (only OpenCV + NumPy).
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("CricketBallSpeed.RadarReader")

SAMPLE_STEP_FRAMES = 3          # look at every Nth frame
MIN_AGREEING_FRAMES = 3         # a speed must be read identically in this many frames ...
MIN_AGREEMENT_FRACTION = 0.6    # ... and in this fraction of all frames where a reading was made
MIN_SPEED_KMH, MAX_SPEED_KMH = 20, 200

# segment order: a(top) b(top-right) c(bottom-right) d(bottom) e(bottom-left) f(top-left) g(middle)
_DIGITS = {
    (1, 1, 1, 1, 1, 1, 0): 0, (0, 1, 1, 0, 0, 0, 0): 1, (1, 1, 0, 1, 1, 0, 1): 2,
    (1, 1, 1, 1, 0, 0, 1): 3, (0, 1, 1, 0, 0, 1, 1): 4, (1, 0, 1, 1, 0, 1, 1): 5,
    (1, 0, 1, 1, 1, 1, 1): 6, (1, 1, 1, 0, 0, 0, 0): 7, (1, 1, 1, 1, 1, 1, 1): 8,
    (1, 1, 1, 1, 0, 1, 1): 9,
}
_DETECT_WIDTH = 540
_LCD_HEIGHT = 150


def find_lcd(frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box (x, y, w, h) in frame pixels of a bright rectangular LCD enclosed by a dark body."""
    fh, fw = frame.shape[:2]
    k = _DETECT_WIDTH / float(fw)
    small = cv2.resize(frame, (_DETECT_WIDTH, max(1, int(round(fh * k)))), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    dark = (gray < 100).astype(np.uint8) * 255
    dark = cv2.copyMakeBorder(dark, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)   # LCD touching the edge
    contours, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    sh, sw = small.shape[:2]
    best, best_area = None, 0.0
    for i, c in enumerate(contours):
        if hier[0][i][3] < 0:                       # only holes inside the dark body
            continue
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if area < 0.02 * sw * sh or h <= 0 or not 1.15 <= w / h <= 2.8:
            continue
        if area / float(w * h) < 0.72:
            continue
        x, y = x - 6, y - 6
        x0, y0, x1, y1 = max(0, x), max(0, y), min(sw, x + w), min(sh, y + h)
        if x1 - x0 < 8 or y1 - y0 < 8 or np.median(gray[y0:y1, x0:x1]) < 120:
            continue
        if area > best_area:
            best, best_area = (x0, y0, x1 - x0, y1 - y0), area
    if best is None:
        return None
    x, y, w, h = best
    return int(x / k), int(y / k), int(w / k), int(h / k)


def _shear(mask: np.ndarray, s: float) -> np.ndarray:
    h, w = mask.shape
    m = np.float32([[1, -s, s * h / 2.0], [0, 1, 0]])
    return cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST)


def _digit_mask(gray: np.ndarray) -> Optional[np.ndarray]:
    """Dark (lit) segments of the LCD as 255; ghost segments and the background stay 0.
    Each pixel is compared with the local LCD background, so uneven lighting / viewing angle
    (which makes the top and bottom bars of a digit paler) does not hide segments."""
    h, w = gray.shape
    k = int(h * 0.35) | 1
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 4.0)
    ratio = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32) / np.maximum(bg, 1).astype(np.float32)
    my, mx = max(1, int(h * 0.015)), max(1, int(w * 0.015))
    roi = ratio[my:h - my, mx:w - mx]
    if np.percentile(roi, 3) > 0.78:             # nothing clearly darker than the background: no lit digits
        return None
    inner = (roi < 0.8).astype(np.uint8) * 255
    # LCD edge shading forms long strips along the border of the crop; a digit never does
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inner, connectivity=8)
    ih, iw = inner.shape
    for i in range(1, n):
        cx, cy, cw, ch = stats[i][:4]
        touches = cx <= 0 or cy <= 0 or cx + cw >= iw or cy + ch >= ih
        if touches and (cw > 0.35 * iw or ch > 0.9 * ih):      # a long strip along the LCD edge, not a digit
            inner[labels == i] = 0
    mask = np.zeros_like(gray)
    mask[my:h - my, mx:w - mx] = inner
    return mask


def _big_components(mask: np.ndarray, lcd_h: int) -> List[Tuple[int, int, int, int]]:
    k = max(3, int(lcd_h * 0.05)) | 1
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    boxes = [tuple(int(v) for v in stats[i][:4]) for i in range(1, n) if stats[i][3] >= 0.3 * lcd_h]
    return sorted(boxes, key=lambda b: b[0])


def read_lcd(frame: np.ndarray, box: Tuple[int, int, int, int]) -> Optional[int]:
    """Decode the speed from the LCD region, or None when it is not clearly readable."""
    x, y, w, h = box
    gray = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    f = _LCD_HEIGHT / float(h)                       # work at a fixed size: fast and independent of resolution
    gray = cv2.resize(gray, (max(1, int(round(w * f))), _LCD_HEIGHT), interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    mask = _digit_mask(gray)
    if mask is None:
        return None
    boxes = _big_components(mask, h)
    if not 1 <= len(boxes) <= 3:
        return None

    # undo the italic slant using only the big (digit) components
    digit_only = np.zeros_like(mask)
    for bx, by, bw, bh in boxes:
        digit_only[by:by + bh, bx:bx + bw] = mask[by:by + bh, bx:bx + bw]
    shears = np.linspace(-0.45, 0.45, 37)
    best_s = max(shears, key=lambda s: float(np.sum(_shear(digit_only, s).sum(axis=0).astype(np.float64) ** 2)))
    mask, digit_only = _shear(mask, best_s), _shear(digit_only, best_s)

    boxes = _big_components(digit_only, h)
    if not 1 <= len(boxes) <= 3:
        return None
    top = min(b[1] for b in boxes)
    bottom = max(b[1] + b[3] for b in boxes)
    H = bottom - top
    if H < 0.3 * h:
        return None
    wide = [b[2] for b in boxes if b[2] >= 0.3 * H]
    W = max(wide) if wide else 0.4 * H

    value = 0
    for bx, by, bw, bh in boxes:
        x1 = bx + bw
        if bw < 0.3 * H:                              # a "1": only the right-hand segments
            digit = 1
        else:
            x0 = x1 - W
            def frac(fx0, fx1, fy0, fy1):
                xa, xb = int(round(x0 + fx0 * W)), int(round(x0 + fx1 * W))
                ya, yb = int(round(top + fy0 * H)), int(round(top + fy1 * H))
                region = mask[max(0, ya):yb, max(0, xa):xb]
                return float(np.count_nonzero(region)) / max(1, region.size)
            segs = (
                frac(0.25, 0.75, 0.00, 0.14), frac(0.78, 1.00, 0.12, 0.44), frac(0.78, 1.00, 0.56, 0.88),
                frac(0.25, 0.75, 0.86, 1.00), frac(0.00, 0.22, 0.56, 0.88), frac(0.00, 0.22, 0.12, 0.44),
                frac(0.25, 0.75, 0.43, 0.57),
            )
            digit = _DIGITS.get(tuple(int(s > 0.3) for s in segs))
            if digit is None:
                return None
        value = value * 10 + digit
    return value


def read_radar_speed(video_path: str, step: int = SAMPLE_STEP_FRAMES) -> Optional[Dict[str, Any]]:
    """Scan the video for the radar gun display. Returns {"speed_kmh", "frames_agreeing", "frames_read"}
    or None when no reading is stable enough to trust."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    readings: List[int] = []
    idx = 0
    try:
        while True:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    box = find_lcd(frame)
                    if box is not None:
                        value = read_lcd(frame, box)
                        if value is not None and MIN_SPEED_KMH <= value <= MAX_SPEED_KMH:
                            readings.append(value)
            idx += 1
    finally:
        cap.release()
    if not readings:
        return None
    value, count = Counter(readings).most_common(1)[0]
    if count < MIN_AGREEING_FRAMES or count < MIN_AGREEMENT_FRACTION * len(readings):
        logger.info("Radar display readings not stable enough: %s", Counter(readings).most_common(4))
        return None
    return {"speed_kmh": float(value), "frames_agreeing": count, "frames_read": len(readings)}
